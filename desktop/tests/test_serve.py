import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from desktop import serve


class DesktopArgumentsTests(unittest.TestCase):
    def args(self, *extra):
        return serve.parse_args([
            "serve", "--model", "local/test", "--model-dir", "/tmp/model.gguf",
            "--port", "8123", "--offline", "--max-context", "262144",
            "--max-memory", "15500M", "--max-cache-disk", "16G", *extra,
        ])

    def test_measured_preset_and_exact_routing_are_separate_from_server_flags(self):
        args = self.args("--exact-routing", "--physical-limit", "12000000000")
        env = serve.fork_environment({"SPLASH_ROUTE_BIAS": "7", "SPLASH_ROUTE_PROTECT": "9"}, args, 123)
        self.assertNotIn("SPLASH_ROUTE_BIAS", env)
        self.assertNotIn("SPLASH_ROUTE_PROTECT", env)
        self.assertEqual(env["SPLASH_DESK_FIRST"], "1")
        self.assertEqual(env["SPLASH_DESKTOP_SUPERVISOR_PID"], "123")
        command = serve.server_command(args, Path("/tmp/assembly"), Path("/tmp/engine"), Path("/tmp/python"))
        self.assertIn("--max-context=262144", command)
        self.assertIn("--max-memory=16252928000", command)
        self.assertNotIn("--exact-routing", command)
        self.assertFalse(any("physical-limit" in part for part in command))

    def test_default_routing_matches_measured_fork(self):
        args = self.args()
        env = serve.fork_environment({}, args, 123)
        self.assertEqual((env["SPLASH_ROUTE_BIAS"], env["SPLASH_ROUTE_PROTECT"]), ("2", "4"))
        self.assertEqual(args.physical_limit, 16_000_000_000)

    def test_invalid_port_and_image_configuration_are_refused(self):
        with self.assertRaises(SystemExit):
            self.args("--port", "65536")
        with self.assertRaises(SystemExit):
            self.args("--language-only", "--mmproj", "/tmp/picture.gguf")


class DesktopLifecycleTests(unittest.TestCase):
    def test_readiness_checks_model_and_server_ownership(self):
        ready = {"status": "ready"}
        status = {"instance": {"pid": 123}}
        models = {"data": [{"id": "local/test", "context_length": 262144}]}
        with patch.object(serve, "get_json", side_effect=[ready, status, models]):
            self.assertEqual(serve.ready_model(8123, "local/test", None, 123)["context_length"], 262144)
        with patch.object(serve, "get_json", side_effect=[ready, status]):
            self.assertIsNone(serve.ready_model(8123, "local/test", None, 456))
        with patch.object(serve, "get_json", side_effect=[ready, status, models]):
            self.assertIsNone(serve.ready_model(8123, "local/other", None, 123))

    def test_record_contains_the_supervisor_pid_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "serve.json"
            serve.write_record(path, "failed", failure={"kind": "internal", "message": "example"})
            data = json.loads(path.read_text())
            self.assertEqual(data["pid"], os.getpid())
            self.assertEqual(data["phase"], "failed")
            self.assertEqual(data["failure"]["message"], "example")
            self.assertEqual(list(path.parent.iterdir()), [path])

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS libproc")
    def test_footprint_probe_selects_only_its_own_matching_descendant(self):
        own = subprocess.Popen(["/bin/sleep", "10"])
        unrelated = subprocess.Popen(["/bin/sleep", "10"])
        try:
            probe = serve.MacFootprint(Path("/bin/sleep"))
            results = dict(probe.sample(os.getpid()))
            self.assertIn(own.pid, results)
            self.assertIn(unrelated.pid, results)
            self.assertGreater(results[own.pid], 0)
            # Scoping to one child never includes its sibling.
            self.assertEqual(probe.sample(own.pid), [])
        finally:
            own.terminate(); unrelated.terminate()
            own.wait(); unrelated.wait()

    def test_lifeline_stops_orphaned_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "stopped"
            code = (
                "import os,signal,sys,time; from desktop.lifeline import start; "
                "p=sys.argv[1]; "
                "signal.signal(signal.SIGTERM,lambda *_:(open(p,'w').write('stopped'),sys.exit(0))); "
                "start(os.getppid(),0.05); print('ready',flush=True); time.sleep(30)"
            )
            parent_code = (
                "import subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); "
                "time.sleep(30)"
            )
            parent = subprocess.Popen([sys.executable, "-c", parent_code, code, str(marker)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(parent.stdout.readline().strip(), "ready")
                parent.terminate()
                parent.wait(timeout=5)
                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(marker.exists(), "orphaned server did not stop")
            finally:
                if parent.poll() is None:
                    parent.kill(); parent.wait(timeout=5)
                parent.stdout.close()
                parent.stderr.close()


if __name__ == "__main__":
    unittest.main()
