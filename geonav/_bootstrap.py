"""Put the existing map scripts on the import path without importing Habitat."""

import errno
import io
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = Path("/root/data1/StreamVLN/results/geonav_r2r_100")
_WRITE_LOCK = threading.RLock()
_TERM_QUEUE = queue.Queue(maxsize=256)
_TERM_LOCK = threading.Lock()
_TERM_STARTED = False
_DEAD_TERMINALS = set()
_AGAIN = {errno.EAGAIN}
if hasattr(errno, "EWOULDBLOCK"):
    _AGAIN.add(errno.EWOULDBLOCK)


class _Tee(io.TextIOBase):
    """Write the full text to the log, and a non-blocking copy to the terminal."""

    def __init__(self, log_stream, terminal_fd):
        super().__init__()
        self._log = log_stream
        self._terminal = terminal_fd
        self._alive = terminal_fd is not None
        self._pending = ""

    def write(self, text):
        if not isinstance(text, str):
            text = str(text)
        ignore_hangup()
        with _WRITE_LOCK:
            self._pending += text
            ready, self._pending = _complete_lines(self._pending, final=False)
            self._write_ready(ready)
        return len(text)

    def flush(self):
        with _WRITE_LOCK:
            ready, self._pending = _complete_lines(self._pending, final=True)
            self._write_ready(ready)
            self._log.flush()

    def _write_ready(self, lines):
        if not lines:
            return
        stamped = "".join(f"[{time.strftime('%H:%M:%S')}] {line}\n" for line in lines)
        self._log.write(stamped)
        self._log.flush()
        _emit_terminal(self._terminal, stamped.encode("utf-8", errors="replace"))

    def fileno(self):
        return self._log.fileno()

    def isatty(self):
        if not self._alive:
            return False
        try:
            return os.isatty(self._terminal)
        except OSError:
            return False

    def readable(self):
        return False

    def writable(self):
        return True

    @property
    def encoding(self):
        return "utf-8"

    @property
    def errors(self):
        return "replace"


def _complete_lines(pending, final):
    """Split buffered text into finished lines. A last partial line waits unless flushing."""
    if not pending:
        return [], ""
    if "\n" not in pending:
        return ([pending], "") if final else ([], pending)
    parts = pending.split("\n")
    tail = parts.pop()
    if final and tail:
        parts.append(tail)
        tail = ""
    return parts, tail


def _save_terminal(stream, fallback):
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        fd = fallback
    try:
        return os.dup(fd)
    except OSError:
        return None


def ignore_hangup():
    """Keep a closed web terminal from killing the process on the next write."""
    for name in ("SIGHUP", "SIGPIPE"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, signal.SIG_IGN)
        except (OSError, ValueError, AttributeError):
            pass


def _block_sigpipe():
    ignore_hangup()
    if not hasattr(signal, "SIGPIPE") or not hasattr(signal, "pthread_sigmask"):
        return
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGPIPE])
    except (OSError, ValueError):
        pass


def _terminal_worker():
    """Only this thread touches the web terminal, so a full pipe cannot stall the run."""
    _block_sigpipe()
    while True:
        item = _TERM_QUEUE.get()
        if item is None:
            return
        fd, payload = item
        if fd in _DEAD_TERMINALS:
            continue
        view = memoryview(payload)
        while len(view):
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno not in _AGAIN:
                    _DEAD_TERMINALS.add(fd)
                break
            if written <= 0:
                _DEAD_TERMINALS.add(fd)
                break
            view = view[written:]


def _ensure_terminal_worker():
    global _TERM_STARTED
    with _TERM_LOCK:
        if _TERM_STARTED:
            return
        threading.Thread(target=_terminal_worker, name="terminal-log", daemon=True).start()
        _TERM_STARTED = True


def _emit_terminal(fd, data):
    if fd is None or not data or fd in _DEAD_TERMINALS:
        return
    try:
        _TERM_QUEUE.put_nowait((fd, bytes(data)))
    except queue.Full:
        return


def _leave_web_session():
    """Leave the page's process group. Closing the tab then signals the shell, not us."""
    if not hasattr(os, "setsid"):
        return
    try:
        os.setsid()
    except OSError:
        pass


def redirect_stdio(path):
    """Copy stdout and stderr to a file, and a droppable copy to the terminal.

    The navigation thread only appends to the file. A full or closed web
    terminal cannot block it. Hangup and a broken pipe do not kill the process.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ignore_hangup()
    _leave_web_session()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    term_out = _save_terminal(sys.stdout, 1)
    term_err = _save_terminal(sys.stderr, 2)
    log_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        targets = {1, 2}
        for stream in (sys.stdout, sys.stderr):
            try:
                targets.add(stream.fileno())
            except (AttributeError, OSError, ValueError):
                pass
        saved = {fd for fd in (term_out, term_err) if fd is not None}
        for target in targets - saved:
            try:
                os.dup2(log_fd, target)
            except OSError:
                pass
    finally:
        if log_fd > 2:
            os.close(log_fd)
    for fd in (term_out, term_err):
        if fd is None:
            continue
        try:
            os.set_blocking(fd, False)
        except (AttributeError, OSError):
            pass
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(line_buffering=True)
        except (OSError, ValueError):
            pass
    _ensure_terminal_worker()
    sys.stdout = _Tee(sys.stdout, term_out)
    sys.stderr = _Tee(sys.stderr, term_err)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"日志写到 {path}  pid={os.getpid()}", flush=True)


def install():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)


def install_habitat():
    install()
    package = str((ROOT / "streamvln").resolve())
    sys.path[:] = [item for item in sys.path if str(Path(item).resolve()) != package]
    sys.path.insert(0, package)
    _drop_foreign_habitat_extensions(package)


def _drop_foreign_habitat_extensions(package_root):
    """Open-Nav also ships a habitat_extensions package. Drop it if it was imported first."""
    expected = str(Path(package_root) / "habitat_extensions")
    current = sys.modules.get("habitat_extensions")
    if current is None:
        return
    paths = [str(Path(item).resolve()) for item in (getattr(current, "__path__", None) or [])]
    if any(item == expected for item in paths):
        return
    for name in list(sys.modules):
        if name == "habitat_extensions" or name.startswith("habitat_extensions."):
            del sys.modules[name]
