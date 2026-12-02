"""Exercise the app's startup, monitoring and shutdown with a local model."""
import argparse
import errno
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gateway import DEFAULT, Desk, Handler, ThreadingHTTPServer


def acceptance(folder, engine, data, pick='', timeout=150, settings=None):
    desk = Desk(engine, data)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.desk, server.token = desk, 'acceptance-session'
    server.authority = f'127.0.0.1:{server.server_port}'

    def request(route, payload=None):
        url = f'http://{server.authority}/api/{route}'
        headers = {'X-Ternion-Session': server.token, 'Content-Type': 'application/json'}
        body = json.dumps(payload).encode() if payload is not None else None
        with urlopen(Request(url, data=body, headers=headers), timeout=15) as response:
            return json.load(response)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lib = request('folder', {'path': str(folder.absolute())})
        rows = [row for row in lib['models'] if row['ready'] and pick.casefold() in row['name'].casefold()]
        if not rows:
            raise RuntimeError(json.dumps(lib, ensure_ascii=False, indent=2)[:12000])
        row = rows[0]
        print('Weight:', Path(row['path']).resolve(), flush=True)
        configured = request('settings', settings or {'port': 0})
        assert configured == request('settings') == Desk(engine, data).settings
        assert 'api_key' not in configured
        start = time.monotonic()
        launched = request('run', {'id': row['id'], 'settings': configured})
        port = launched['port']
        assert not configured['port'] or port == configured['port']
        print('API base URL:', launched['base_url'], flush=True)
        previous = None
        samples = []
        while time.monotonic() - start < timeout:
            state = request('status')
            phase = state['phase']
            if phase == 'failed':
                raise RuntimeError(state['error'])
            if phase != previous:
                elapsed = round(time.monotonic() - start, 2)
                print('Engine:', phase, 'elapsed_s:', elapsed, flush=True)
                previous = phase
            current, peak = state.get('current'), state.get('peak')
            if phase == 'ready' and current and peak and peak >= current:
                samples.append(state)
                print(json.dumps({
                    'physical_memory_bytes': current, 'sampled_peak_bytes': peak,
                    'metal_bytes': state.get('metal_current'), 'metal_peak_bytes': state.get('metal_peak'),
                    'context': state.get('context'), 'completed': state.get('completed'),
                    'weights_read_bytes': state.get('weights_read'), 'expert_slots': state.get('expert_slots'),
                    'decode_tok_per_s': state.get('speed'),
                }), flush=True)
                if len(samples) == 2:
                    break
            time.sleep(0.6)
        else:
            raise TimeoutError('The engine did not return two ready monitoring samples.')

        raw = desk.engine_status(desk.run)
        assert raw.get('requests', {}).get('submitted') == 0, 'Expected a startup-only run'
        connection = request('connection')
        assert connection['base_url'] == launched['base_url']
        models_url = connection['base_url'] + '/models'
        try:
            with urlopen(models_url, timeout=5):
                raise AssertionError('Models endpoint accepted a request without the local key')
        except HTTPError as exc:
            assert exc.code == 401, exc
        authorization = {'Authorization': 'Bearer ' + connection['api_key']}
        with urlopen(Request(models_url, headers=authorization), timeout=5) as response:
            assert json.load(response)['data'][0]['id'] == row['id']
        print('Model endpoint verified using its configured port and API key.', flush=True)
        assert request('stop', {}) == {'phase': 'idle'}
        with socket.socket() as connection:
            connection.settimeout(1)
            assert connection.connect_ex(('127.0.0.1', port)) == errno.ECONNREFUSED
        print('Stop verified. No generation requests submitted.', flush=True)
        return samples
    finally:
        desk.stop()
        server.shutdown()
        thread.join()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--engine', type=Path, default=DEFAULT)
    parser.add_argument('--model', default='')
    parser.add_argument('--timeout', type=int, default=150)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--context', default='')
    parser.add_argument('--metal', default='')
    parser.add_argument('--concurrency', default='')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ternion-desk-smoke-') as temporary:
        options = dict(port=args.port, context=args.context, metal=args.metal, concurrency=args.concurrency)
        acceptance(args.folder, args.engine, Path(temporary), args.model, args.timeout, options)
