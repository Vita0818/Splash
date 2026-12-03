"""Loopback bridge for the native window and the Ternion portable launcher."""
import argparse
import errno
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import threading
import time

from catalog import scan

HERE = Path(__file__).resolve().parent
DATA = Path.home() / 'Library/Application Support/Ternion Desk'
DEFAULT = Path.home() / 'Documents/Codex/2026-11-21/b/work/ternion-unified/build/portable/ternion'
PHASES = {'starting', 'loading', 'warming', 'ready', 'recovering', 'failed'}
# The last five decimal digits in the SHA-256 hex digest of b'Ternion'.
DEFAULT_SETTINGS = {'host': '127.0.0.1', 'port': 62804}
SIZE = r'(?:\d+|\d+(?:\.\d+)?[KMG](?:i?B)?)'
OPTIONS = {
    'context': ('--max-context', 'Context length', r'[1-9]\d*[KM]?'),
    'metal': ('--max-memory', 'Metal memory limit', SIZE),
    'concurrency': ('--max-concurrent-requests', 'Parallel requests', r'[1-8]'),
    'experts': ('--expert-memory', 'Expert cache', SIZE + r'|off'),
    'cache': ('--max-cache-disk', 'SSD cache limit', SIZE),
    'kv': ('--kv-format', 'KV format', r'int8|bf16'),
    'idle': ('--idle-release', 'Idle release', r'(?:\d+(?:\.\d+)?[smh]|\d+|off)'),
}


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return default


def service_settings(raw):
    if not isinstance(raw, dict):
        raise ValueError('Service settings must be an object.')
    host = str(raw.get('host', DEFAULT_SETTINGS['host'])).strip()
    try:
        host = str(IPv4Address('127.0.0.1' if host == 'localhost' else host))
    except ValueError as exc:
        raise ValueError('Enter a local IPv4 listen address, such as 127.0.0.1.') from exc
    port = str(raw.get('port', DEFAULT_SETTINGS['port'])).strip()
    if not re.fullmatch(r'\d{1,5}', port, re.ASCII) or int(port) > 65535:
        raise ValueError('Enter a port from 1 to 65535, or 0 to select one automatically.')
    result = {'host': host, 'port': int(port)}
    for name, (_, label, pattern) in OPTIONS.items():
        value = str(raw.get(name, '')).strip().lower()
        if value in ('', 'auto'):
            continue
        if not re.fullmatch(pattern, value, re.IGNORECASE | re.ASCII):
            raise ValueError(f'Enter a valid value for {label}.')
        result[name] = value.upper() if name == 'context' else value
    return result


def connection_address(host):
    return '127.0.0.1' if host == '0.0.0.0' else host


def launch_args(entry, row, settings, port):
    arguments = [str(entry), 'serve', '--offline', '--host', settings['host'], '--port', str(port),
            '--model', row['id'], '--model-dir', row['path'], '--draft-model', row['draft'],
            '--no-webui']
    if projector := row.get('mmproj'):
        arguments.extend(('--mmproj', projector))
    elif row['kind'] == 'gguf' or row['family'] == 'Flint':
        arguments.append('--language-only')
    for name, (flag, _, _) in OPTIONS.items():
        if name in settings:
            arguments.extend((flag, settings[name]))
    return arguments


class Desk:
    def __init__(self, entry, data):
        self.entry, self.data = entry, data
        self.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = read_json(data / 'folder.json', {}).get('root')
        try:
            self.settings = service_settings(read_json(data / 'settings.json', {}))
        except ValueError:
            self.settings = DEFAULT_SETTINGS.copy()
        self.models, self.notes = [], []
        self.lock = threading.RLock()
        self.run = None
        self.closing = False

    def import_folder(self, root):
        result = scan(root, self.entry.parent) if root else {'models': [], 'notes': []}
        # If a running checkpoint is no longer part of this library, unload it.
        if self.closing:
            raise ValueError('Ternion Desk is closing.')
        if self.run and (root != self.root or not any(r['id'] == self.run['row']['id'] and r['ready'] for r in result['models'])):
            self.stop()
        self.root = root
        self.models, self.notes = result['models'], result['notes']
        self.save_json('folder.json', {'root': root})
        return self.library()

    def save_json(self, name, data):
        path = self.data / ('.settings-' + secrets.token_hex(6))
        path.write_text(json.dumps(data))
        path.replace(self.data / name)

    def library(self):
        return {'root': self.root, 'models': self.models, 'notes': self.notes}

    def save_settings(self, raw):
        settings = service_settings(raw)
        self.save_json('settings.json', settings)
        self.settings = settings
        return settings

    def start(self, model_id, raw_settings, api_key):
        row = next((r for r in self.models if r['id'] == model_id), None)
        if row is None or not row['ready']:
            raise ValueError('Select a runnable model from the current folder.')
        if not os.access(self.entry, os.X_OK):
            raise ValueError(f'Ternion launcher is missing or not executable: {self.entry}')
        if self.run and self.run['proc'].poll() is None:
            raise ValueError('Stop the running model before starting another.')
        settings = service_settings(raw_settings)
        if not isinstance(api_key, str) or (api_key and not re.fullmatch(r'[!-~]{1,512}', api_key)):
            raise ValueError('Use printable characters without spaces for the local API key.')
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((settings['host'], settings['port']))
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    raise ValueError(f"Port {settings['port']} is already in use.") from exc
                if exc.errno == errno.EADDRNOTAVAIL:
                    raise ValueError(f"This Mac does not have listen address {settings['host']}.") from exc
                raise
            port = sock.getsockname()[1]
        self.stop()
        self.save_settings(settings)
        key = api_key or secrets.token_urlsafe(32)
        host = connection_address(settings['host'])
        base_url = f'http://{host}:{port}/v1'
        env = dict(os.environ, SPLASH_API_KEY=key, SPLASH_DESKTOP_DATA=str(self.data / 'Engine'),
                   PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1')
        # The gateway runs from trusted code, not from a selected weights folder.
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        log = self.data / 'Engine.log'
        with log.open('wb') as out:
            proc = subprocess.Popen(launch_args(self.entry, row, settings, port), env=env,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    cwd=self.entry.parent, start_new_session=True)
        self.run = dict(row=row, proc=proc, host=host, port=port, base_url=base_url,
                        listen=settings['host'], key=key, log=log, peak=0,
                        record=self.data / 'Engine/runtime' / f'serve-{port}.json')
        return {'phase': 'starting', 'id': row['id'], 'name': row['name'],
                'base_url': base_url, 'port': port, 'listen': settings['host']}

    def connection(self):
        run = self.run
        if not run or run['proc'].poll() is not None:
            raise ValueError('Start the model to get its API connection details.')
        return {'base_url': run['base_url'], 'api_key': run['key']}

    def stop(self):
        run = self.run
        self.run = None
        if not run:
            return
        proc = run['proc']
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except ProcessLookupError:
            proc.poll()
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=2)

    @staticmethod
    def engine_status(run):
        conn = http.client.HTTPConnection(run['host'], run['port'], timeout=2)
        try:
            conn.request('GET', '/status', headers={'Authorization': 'Bearer ' + run['key']})
            response = conn.getresponse()
            return json.loads(response.read(2 * 1024 * 1024)) if response.status == 200 else {}
        except (OSError, http.client.HTTPException, ValueError):
            return {}
        finally:
            conn.close()

    def status(self):
        run = self.run
        if not run:
            return {'phase': 'idle'}
        proc = run['proc']
        record = read_json(run['record'], {})
        if record.get('pid') != proc.pid:
            record = {}
        phase = record.get('phase', 'starting')
        if phase not in PHASES:
            phase = 'starting'
        row = run['row']
        out = {'phase': phase, 'id': row['id'], 'name': row['name'],
               'base_url': run['base_url'], 'port': run['port'], 'listen': run['listen']}
        if proc.poll() is not None or phase == 'failed':
            try:
                with run['log'].open('rb') as stream:
                    stream.seek(max(0, run['log'].stat().st_size - 3600))
                    tail = stream.read().decode('utf-8', 'replace').strip()
            except OSError:
                tail = ''
            failure = record.get('failure') or {}
            detail = tail.splitlines()[-1] if tail else f'Engine exited ({proc.returncode}).'
            return dict(out, phase='failed', error=failure.get('message') or detail)
        if phase in {'loading', 'warming', 'ready', 'recovering'}:
            status = self.engine_status(run)
            if not status and phase == 'ready':
                out['phase'] = 'warming'
            if (status.get('transport') or {}).get('recovering'):
                out['phase'] = 'recovering'
            governor = status.get('memory_governor') or {}
            telemetry = governor.get('host_telemetry') or {}
            current = telemetry.get('phys_footprint_bytes')
            with self.lock:
                if isinstance(current, int) and current > 0:
                    run['peak'] = max(run['peak'], current)
                out.update(current=current, peak=run['peak'] or None)
            if status:
                out.update(monitoring(status))
        return out


def monitoring(status):
    metals = status.get('memory_actual') or {}
    metrics = status.get('metrics') or {}
    transport = status.get('transport') or {}
    requests = status.get('requests') or {}
    disk = status.get('disk') or {}
    experts = status.get('streamed_experts') or {}
    active = status.get('active_requests')
    ttft = metrics.get('ttft_ms') or {}
    recent = active[0] if active else {}
    return {
        'metal_current': metals.get('current_bytes'),
        'metal_peak': metals.get('peak_bytes'),
        'context': status.get('maximum_context_tokens'),
        'speed': metrics.get('decode_tokens_per_second') if metrics.get('decode_output_tokens') else None,
        'prefill_speed': metrics.get('prefill_tokens_per_second') if metrics.get('prefill_input_tokens') else None,
        'prefill_tokens': metrics.get('prefill_input_tokens'),
        'decode_tokens': metrics.get('decode_output_tokens'),
        'ttft_ms': ttft.get('p50') if ttft.get('samples') else None,
        'active': len(active) if isinstance(active, list) else None,
        'pending': transport.get('pending'),
        'completed': requests.get('completed'),
        'failed': requests.get('failed'),
        'activity': {key: recent.get(key) for key in
                     ('phase', 'prompt_tokens', 'prompt_processed', 'generated_tokens')} if recent else None,
        'weights_read': disk.get('weights_read_bytes'),
        'disk_cache': disk.get('used_bytes'),
        'disk_limit': disk.get('limit_bytes'),
        'expert_bytes': experts.get('arena_bytes'),
        'expert_cap': experts.get('cap_bytes'),
        'expert_slots': experts.get('slots'),
        'pressure': status.get('memory_pressure'),
        'thermal': status.get('thermal_state'),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        policy = ("default-src 'none'; style-src 'nonce-ternion'; script-src 'nonce-ternion'; "
                  "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header('Content-Security-Policy', policy)
        self.end_headers()
        self.wfile.write(content)

    def json(self, value, status=200):
        self.reply(status, json.dumps(value).encode(), 'application/json; charset=utf-8')

    def allowed(self):
        return (self.headers.get('Host') == self.server.authority and
                hmac.compare_digest(self.headers.get('X-Ternion-Session', '').encode(), self.server.token.encode()))

    def do_GET(self):
        if self.headers.get('Host') != self.server.authority:
            return self.json({'error': 'Invalid host.'}, 403)
        desk_path = '/desk/' + self.server.token
        if self.path == desk_path:
            return self.reply(200, (HERE / 'desk.html').read_bytes(), 'text/html; charset=utf-8')
        if self.path == desk_path + '/icon.svg':
            return self.reply(200, (HERE / 'TernionDesk.svg').read_bytes(), 'image/svg+xml')
        if not self.allowed():
            return self.json({'error': 'Invalid session.'}, 403)
        desk = self.server.desk
        if self.path == '/api/library':
            return self.json(desk.library())
        if self.path == '/api/settings':
            return self.json(desk.settings)
        if self.path == '/api/connection':
            try:
                return self.json(desk.connection())
            except ValueError as exc:
                return self.json({'error': str(exc)}, 409)
        if self.path == '/api/status':
            return self.json(desk.status())
        self.json({'error': 'Not found.'}, 404)

    def do_POST(self):
        if not self.allowed():
            return self.json({'error': 'Invalid session.'}, 403)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 64 * 1024:
                return self.json({'error': 'The request is empty or too large.'}, 413)
            raw = self.rfile.read(n)
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError('Invalid request.')
            desk = self.server.desk
            with desk.lock:
                if desk.closing:
                    raise ValueError('Ternion Desk is closing.')
                if self.path == '/api/folder':
                    folder = req.get('path')
                    if not isinstance(folder, str) or not Path(folder).is_absolute():
                        raise ValueError('Choose a model folder.')
                    return self.json(desk.import_folder(folder))
                if self.path == '/api/run':
                    return self.json(desk.start(req.get('id'), req.get('settings', desk.settings),
                                                req.get('api_key', '')))
                if self.path == '/api/settings':
                    return self.json(desk.save_settings(req))
                if self.path == '/api/stop':
                    desk.stop()
                    return self.json({'phase': 'idle'})
            self.json({'error': 'Not found.'}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.json({'error': str(exc)}, 400)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('handshake', type=Path)
    parser.add_argument('--engine', type=Path, default=DEFAULT)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--parent', type=int)
    args = parser.parse_args()
    desk = Desk(args.engine, args.data)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.desk, server.token = desk, secrets.token_urlsafe(32)
    server.authority = f'127.0.0.1:{server.server_port}'
    def shutdown(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    if args.parent:
        def watchdog():
            while os.getppid() == args.parent:
                time.sleep(1)
            shutdown()
        threading.Thread(target=watchdog, daemon=True).start()
    temp = args.handshake.with_suffix('.tmp')
    temp.write_text('http://' + server.authority + '/desk/' + server.token)
    temp.replace(args.handshake)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        with desk.lock:
            desk.closing = True
            desk.stop()
        server.server_close()


if __name__ == '__main__':
    main()
