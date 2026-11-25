"""Stop a desktop-owned server if its supervisor disappears."""

from __future__ import annotations

import os
import signal
import threading
import time


def start(supervisor_pid: int, interval: float = 0.5):
    """Watch the actual parent, which changes on exit and cannot be confused by PID reuse."""
    if supervisor_pid <= 1:
        raise ValueError("a valid supervisor process is required")

    def watch():
        while os.getppid() == supervisor_pid:
            time.sleep(interval)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="splash-desktop-lifeline", daemon=True).start()
