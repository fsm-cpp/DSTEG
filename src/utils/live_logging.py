import atexit
import os
import sys
import threading
from datetime import datetime
from pathlib import Path


class _TeeStream:
    def __init__(self, console, files, lock):
        self.console = console
        self.files = files
        self.lock = lock

    @property
    def encoding(self):
        return getattr(self.console, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.console, "errors", "replace")

    def write(self, text):
        if not text:
            return 0
        with self.lock:
            self.console.write(text)
            for file_obj in self.files:
                file_obj.write(text)
            self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        for file_obj in self.files:
            file_obj.flush()

    def isatty(self):
        return bool(getattr(self.console, "isatty", lambda: False)())

    def fileno(self):
        return self.console.fileno()

    def writable(self):
        return True


class LiveLogSession:
    def __init__(self, output_dir, repo_root, label):
        self.output_dir = Path(output_dir).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.label = str(label).strip() or "experiment"
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.files = []
        self.paths = []
        self.lock = threading.RLock()
        self.closed = False

    def start(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        global_log_dir = self.repo_root / "logs"
        global_log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        process_tag = f"{timestamp}_{os.getpid()}"
        self.paths = [
            self.output_dir / "run.log",
            global_log_dir / f"{process_tag}_log.txt",
        ]
        self.files = [
            path.open("w", encoding="utf-8", buffering=1)
            for path in self.paths
        ]
        sys.stdout = _TeeStream(self.original_stdout, self.files, self.lock)
        sys.stderr = _TeeStream(self.original_stderr, self.files, self.lock)
        atexit.register(self.close)
        print(
            f"[Live Log] label={self.label} "
            f"run_log={self.paths[0]} global_log={self.paths[1]}",
            flush=True,
        )
        return self

    def close(self):
        if self.closed:
            return
        self.closed = True
        with self.lock:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                sys.stdout = self.original_stdout
                sys.stderr = self.original_stderr
                for file_obj in self.files:
                    file_obj.flush()
                    file_obj.close()


def install_live_experiment_logging(output_dir, repo_root, label):
    return LiveLogSession(output_dir, repo_root, label).start()
