#!/usr/bin/env python3
"""Launch and supervise the community 1.4 server for the desktop app.

The current desktop UI speaks to its child through a small serve record; the
1.4 server predates that record. This adapter keeps the 1.4 wire protocol,
waits for its actual HTTP readiness, and owns only the processes it starts.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server import serve_options

DEFAULT_PHYSICAL_LIMIT = 16_000_000_000
DATA = Path(os.environ.get("SPLASH_DESKTOP_DATA", Path.home() / "Library" / "Application Support" / "Splash 24GB"))
POLL_INTERVAL = 0.1


class Stopped(Exception):
    """The user or desktop app requested shutdown."""


def nonnegative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative number of bytes")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve",))
    parser.add_argument("--model", required=True, type=serve_options.parse_model_id)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--draft-model")
    parser.add_argument("--language-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--port", type=int, default=serve_options.DEFAULT_PORT)
    parser.add_argument("--exact-routing", action="store_true")
    parser.add_argument("--physical-limit", type=nonnegative_int, default=DEFAULT_PHYSICAL_LIMIT)
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.mmproj and (not args.model_dir or args.language_only):
        parser.error("--mmproj requires local model files and cannot be used with --language-only")
    serve_options.check_serve_arguments(parser, args)
    return args


def fork_environment(base, args, supervisor_pid):
    """The measured fast path; exact routing is available as an explicit choice."""
    environment = dict(base)
    environment.update({
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SPLASH_DESK_FIRST": "1",
        "SPLASH_DESK_OVERLAP": "1",
        "SPLASH_LAZY_VISION": "1",
        "SPLASH_DESKTOP_SUPERVISOR_PID": str(supervisor_pid),
        **serve_options.serve_environment(args),
    })
    if args.offline:
        environment["HF_HUB_OFFLINE"] = "1"
    if args.exact_routing:
        environment.pop("SPLASH_ROUTE_BIAS", None)
        environment.pop("SPLASH_ROUTE_PROTECT", None)
    else:
        environment["SPLASH_ROUTE_BIAS"] = "2"
        environment["SPLASH_ROUTE_PROTECT"] = "4"
    return environment


def server_command(args, prepared: Path, binary: Path, python: Path):
    return [
        str(python), "-u", "-P", "-m", "server.server", str(prepared),
        "--model", args.model, "--binary", str(binary), "--port", str(args.port),
        *serve_options.serve_argv(args),
    ]


def write_record(path: Path, phase: str, *, failure=None):
    payload = {"pid": os.getpid(), "phase": phase}
    if failure is not None:
        payload["failure"] = failure
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".serve-record-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream)
            stream.flush()
        os.replace(temp, path)
    finally:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass


def get_json(port: int, path: str, api_key: str | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.7)
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        connection.request("GET", path, headers=headers)
        with connection.getresponse() as response:
            if response.status != 200:
                return None
            return json.load(response)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        connection.close()


def ready_model(port: int, model: str, api_key: str | None, server_pid: int):
    if not get_json(port, "/ready"):
        return None
    status = get_json(port, "/status", api_key)
    if not isinstance(status, dict) or (status.get("instance") or {}).get("pid") != server_pid:
        return None
    payload = get_json(port, "/v1/models", api_key)
    if not isinstance(payload, dict):
        return None
    return next((row for row in payload.get("data", []) if row.get("id") == model), None)


class MacFootprint:
    """Sample only native engines descended from this supervisor's server."""

    def __init__(self, binary: Path):
        self.binary = os.path.realpath(binary)
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.lib.proc_listchildpids.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        self.lib.proc_pidpath.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        self.lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)

    def _children(self, parent: int):
        size = 64
        while size <= 4096:
            values = (ctypes.c_int * size)()
            count = self.lib.proc_listchildpids(parent, values, ctypes.sizeof(values))
            if count < 0:
                if ctypes.get_errno() == errno.ESRCH:
                    return []
                raise OSError(ctypes.get_errno(), "cannot list model child processes")
            if count < size:
                return [p for p in values[:count] if p > 0]
            size *= 2
        raise RuntimeError("too many model child processes to sample safely")

    def sample(self, server_pid: int):
        todo = [server_pid]
        seen = set()
        engines = []
        while todo:
            pid = todo.pop()
            if pid in seen:
                continue
            seen.add(pid)
            todo.extend(self._children(pid))
            if pid == server_pid:
                continue
            path = ctypes.create_string_buffer(4096)
            if self.lib.proc_pidpath(pid, path, len(path)) <= 0:
                continue  # A short-lived helper may have exited during the sample.
            if os.path.realpath(os.fsdecode(path.value)) == self.binary:
                usage = (ctypes.c_uint64 * 12)()
                if self.lib.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
                    raise OSError(ctypes.get_errno(), "cannot sample model physical footprint")
                engines.append((pid, int(usage[9])))
        return engines


def prepare_model(args, models: Path):
    if args.model_dir:
        from install.local import prepare_local_model
        return prepare_local_model(
            args.model_dir, draft=args.draft_model, mmproj=args.mmproj,
            language_only=args.language_only, models_dir=models,
        )
    from install.models import Selection
    selection = Selection.of(models, args.model, language_only=args.language_only,
                             draft_model=args.draft_model)
    if not selection.link.is_dir():
        raise RuntimeError("The selected model is not installed. Add its local files or download it first.")
    return selection.link


def stop_child(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        # The legacy server may spend up to 15 seconds stopping its own engine.
        # Give that cleanup room before the desktop app's 30-second group limit.
        child.wait(timeout=25)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)


def supervise(args, *, data: Path = DATA):
    runtime = data / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    lock_path = runtime / f"serve-{args.port}.lock"
    record_path = runtime / f"serve-{args.port}.json"
    parent = int(os.environ.get("SPLASH_APP_PID", "0") or "0")
    child = None
    peak = 0

    def request_stop(_signum, _frame):
        raise Stopped()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Port {args.port} is already in use by this desktop runtime.", file=sys.stderr, flush=True)
            return 1
        lock.seek(0)
        lock.truncate()
        json.dump({"pid": os.getpid(), "model": args.model, "port": args.port}, lock)
        lock.flush()
        write_record(record_path, "starting")
        try:
            if parent and os.getppid() != parent:
                raise RuntimeError("The desktop app is no longer running.")
            from install.launcher import _check_port
            _check_port(args.host, args.port)
            models = data / "models"
            prepared = prepare_model(args, models)
            if parent and os.getppid() != parent:
                raise Stopped()
            from install import paths
            binary = paths.BINARY
            if not binary.is_file():
                raise RuntimeError(f"The community engine is missing: {binary}")
            probe = MacFootprint(binary) if args.physical_limit else None
            write_record(record_path, "loading")
            environment = fork_environment(os.environ, args, os.getpid())
            command = server_command(args, prepared, binary, Path(sys.executable))
            print("Starting the Splash 1.4 community engine; " +
                  ("exact routing" if args.exact_routing else "cache-aware routing (outputs may differ)"), flush=True)
            child = subprocess.Popen(command, cwd=ROOT, env=environment)
            ready = False
            missing_engine_since = None
            unavailable_since = None
            next_ready_check = 0.0
            while child.poll() is None:
                if parent and os.getppid() != parent:
                    raise Stopped()
                now = time.monotonic()
                if probe is not None:
                    engines = probe.sample(child.pid)
                    if engines:
                        missing_engine_since = None
                        current = sum(footprint for _, footprint in engines)
                        peak = max(peak, current)
                        if current > args.physical_limit:
                            raise RuntimeError(
                                f"Model processes reached {current / 1e9:.2f} GB, above the "
                                f"{args.physical_limit / 1e9:.2f} GB physical memory guard; stopped."
                            )
                    elif ready:
                        missing_engine_since = missing_engine_since or now
                        if now - missing_engine_since > 5:
                            raise RuntimeError("The model process could not be monitored; stopped safely.")
                if now >= next_ready_check:
                    next_ready_check = now + 0.5
                    if ready:
                        if get_json(args.port, "/ready") is not None:
                            unavailable_since = None
                        else:
                            unavailable_since = unavailable_since or now
                            if now - unavailable_since > 3:
                                ready = False
                                unavailable_since = None
                                write_record(record_path, "recovering")
                        time.sleep(POLL_INTERVAL)
                        continue
                    model = ready_model(args.port, args.model, args.api_key, child.pid)
                    if model is not None:
                        actual = model.get("context_length")
                        if args.max_context is not None and actual != args.max_context:
                            raise RuntimeError(f"Server reported {actual} context tokens, expected {args.max_context}.")
                        if args.mmproj and not args.language_only and "image" not in model.get("input_modalities", []):
                            raise RuntimeError("The server did not report the requested image input.")
                        if probe is not None and not engines:
                            raise RuntimeError("The model process is ready but its memory cannot be monitored.")
                        ready = True
                        write_record(record_path, "ready")
                time.sleep(POLL_INTERVAL)
            raise RuntimeError(f"The model server exited unexpectedly (status {child.returncode}).")
        except Stopped:
            print("Stopping the desktop model server.", flush=True)
            write_record(record_path, "stopped")
            return 0
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Desktop start failed: {error}", file=sys.stderr, flush=True)
            write_record(record_path, "failed", failure={"kind": "internal", "message": str(error)})
            return 1
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            stop_child(child)
            if peak:
                print(f"Observed model physical footprint peak: {peak / 1e9:.3f} GB", flush=True)
            fcntl.flock(lock, fcntl.LOCK_UN)


def main(argv=None):
    return supervise(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
