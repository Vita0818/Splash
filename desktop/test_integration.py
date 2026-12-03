"""Synthetic weights + fake engine; no Metal, downloads, or production weights."""
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from catalog import scan
from gateway import Desk, launch_args
from smoke import acceptance

FAKE = r'''
import argparse, json, os, pathlib, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument('serve')
p.add_argument('--offline', action='store_true')
p.add_argument('--host')
p.add_argument('--port', type=int)
p.add_argument('--model')
p.add_argument('--model-dir')
p.add_argument('--draft-model')
p.add_argument('--language-only', action='store_true')
p.add_argument('--no-webui', action='store_true')
p.add_argument('--max-context')
p.add_argument('--max-memory')
p.add_argument('--max-concurrent-requests')
a = p.parse_args()
assert a.offline and a.language_only and a.no_webui and a.host == '127.0.0.1'
assert (a.max_context, a.max_memory, a.max_concurrent_requests) == ('64K', '14500m', '1')
assert a.model.count('/') == 1
record = pathlib.Path(os.environ['SPLASH_DESKTOP_DATA']) / 'runtime' / f'serve-{a.port}.json'
record.parent.mkdir(parents=True)

def phase(name):
    tmp = record.with_suffix('.tmp')
    tmp.write_text(json.dumps({'pid': os.getpid(), 'phase': name}))
    tmp.replace(record)

class Handler(BaseHTTPRequestHandler):
    samples = 0

    def response(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get('Authorization') != 'Bearer ' + os.environ['SPLASH_API_KEY']:
            return self.send_error(401)
        if self.path == '/v1/models':
            return self.response({'data': [{'id': a.model}]})
        if self.path != '/status':
            return self.send_error(404)
        Handler.samples += 1
        footprint = 1500 if Handler.samples == 1 else 1000
        return self.response({
            'memory_actual': {'current_bytes': 9000, 'peak_bytes': 11000},
            'memory_governor': {'host_telemetry': {'phys_footprint_bytes': footprint}},
            'maximum_context_tokens': 65536,
            'metrics': {'decode_tokens_per_second': 17.5, 'decode_output_tokens': 6,
                        'prefill_input_tokens': 14, 'prefill_tokens_per_second': 35.0,
                        'ttft_ms': {'p50': 200, 'samples': 1}},
            'requests': {'submitted': 0, 'completed': 0, 'failed': 0},
            'active_requests': [],
            'transport': {'pending': 0},
            'disk': {'weights_read_bytes': 550, 'used_bytes': 200, 'limit_bytes': 1200},
        })

phase('loading')
time.sleep(.5)
server = ThreadingHTTPServer((a.host, a.port), Handler)
phase('ready')
server.serve_forever()
'''


def create_checkpoint(dir, cfg):
    dir.mkdir(parents=True)
    (dir / 'config.json').write_text(json.dumps(cfg))
    h = json.dumps({'tiny':{'dtype':'BF16','shape':[1],'data_offsets':[0,2]}}).encode()
    (dir / 'model.safetensors').write_bytes(len(h).to_bytes(8,'little') + h + b'\0\0')


def fixture(root):
    model, draft = root / 'Test Weights', root / 'Companion Draft'
    dim = dict(hidden_size=2048, vocab_size=150144)
    create_checkpoint(model, dict(dim, model_type='flint',num_hidden_layers=49,quantization={'bits':4,'group_size':64}))
    for t in ['tokenizer.json','tokenizer_config.json']:
        (model/t).write_text('{}')
    cfg = dict(dim, architectures=['DFlash2DraftModel'], num_target_layers=49,
               dflash_config=dict(mask_token_id=150020,target_layer_ids=[3,12],conv_group_size=16,
                   conv_kernel_size=2,selector_rank=256,selector_top_k=16,block_size=8),
               rope_parameters={'rope_type':'default'}, num_attention_heads=32,num_key_value_heads=8,
               head_dim=128,sliding_window=2048,rms_norm_eps=1e-6,hidden_act='silu',
               is_causal=False,attention_bias=False,tie_word_embeddings=False)
    create_checkpoint(draft, cfg)


class TestIntegration(unittest.TestCase):
    def test_gguf_uses_parent_vision_projector_by_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'Q2_0' / 'flash.gguf'
            projector = root / 'mmproj-BF16.gguf'
            wrong_width = model.parent / 'mmproj-wrong-family.gguf'
            unsupported_precision = model.parent / 'mmproj-Q8_0.gguf'
            for path in (model, projector, wrong_width, unsupported_precision):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            signature = {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 48,
                         'qwen4exp.embedding_length': 2560, 'tokenizer.ggml.tokens': 248320,
                         'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen35'}
            image = {'general.architecture': 'clip', 'clip.projector_type': 'qwen3vl_merger',
                     'clip.vision.projection_dim': 2560}
            headers = {
                model: (signature, [('weights', 2, (32,), 0)], True),
                projector: (image, [('weights', 30, (1,), 0)], True),
                wrong_width: ({**image, 'clip.vision.projection_dim': 2048}, [('weights', 30, (1,), 0)], True),
                unsupported_precision: (image, [('weights', 8, (32,), 0)], True),
            }
            engine = root / 'ternion'
            with patch('catalog._gguf', side_effect=headers.__getitem__):
                row, = scan(root, None)['models']
                self.assertEqual(row['mmproj'], str(projector))
                args = launch_args(engine, {**row, 'draft': str(root / 'draft')}, {'host': '127.0.0.1'}, 62804)
                self.assertEqual(args[args.index('--mmproj') + 1], str(projector))
                self.assertNotIn('--language-only', args)

                projector.unlink()
                row, = scan(root, None)['models']
                self.assertIsNone(row['mmproj'])
                self.assertIn('text-only', row['note'])

    def test_catalog_launch_monitor_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            folder = tmp / 'Models With Spaces'
            fixture(folder)
            engine = tmp / 'fake-ternion'
            engine.write_text(f'#!{sys.executable}\n' + FAKE)
            engine.chmod(0o700)
            rows = scan(folder, engine.parent)['models']
            self.assertEqual(len(rows),1)
            self.assertTrue(rows[0]['ready'])
            self.assertEqual(rows[0]['family'],'Flint')
            with socket.socket() as holder:
                holder.bind(('127.0.0.1', 0))
                holder.listen()
                port = holder.getsockname()[1]
                desk = Desk(engine, tmp / 'Blocked')
                desk.import_folder(str(folder))
                with self.assertRaisesRegex(ValueError, 'already in use'):
                    desk.start(rows[0]['id'], {'port': port}, '')

            settings = dict(host='127.0.0.1', port=port, context='64K', metal='14500m', concurrency='1')
            args = launch_args(engine, rows[0], settings, port)
            self.assertEqual(args[args.index('--model')+1], rows[0]['id'])
            self.assertIn('--language-only',args)
            samples = acceptance(folder, engine, tmp / 'Data', timeout=15, settings=settings)
            self.assertEqual([row['peak'] for row in samples], [1500, 1500])
            self.assertEqual(samples[-1]['current'], 1000)
            self.assertEqual(samples[-1]['speed'], 17.5)
            self.assertEqual(samples[-1]['context'], 65536)
            self.assertEqual(samples[-1]['metal_peak'], 11000)
            self.assertEqual(samples[-1]['ttft_ms'], 200)
            self.assertEqual(samples[-1]['weights_read'], 550)
            shutil.rmtree(folder / 'Companion Draft')
            self.assertFalse(scan(folder, engine.parent)['models'][0]['ready'])
            other = tmp / 'Other'; other.mkdir()
            self.assertEqual(scan(other, engine.parent)['models'],[])


if __name__ == '__main__':
    unittest.main()
