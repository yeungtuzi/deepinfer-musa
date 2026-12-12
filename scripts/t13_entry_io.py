"""Per-rank log stream and fault tracing for the T13 launchers.

Both T13 launchers pass a rank body to :func:`run_rank`. The body writes with `print()` and with
`deepinfer.logger`, which binds `sys.stdout` at *first import* (`logger.py:79`) and captures that
reference in its handler (`flush = sys.stdout.flush`). Redirecting with `contextlib.redirect_stdout`
therefore moved engine logs to the rank file but left the launcher-owned "spawn_main" process alive
in a pipe nobody read: a rank that died before reaching the redirection (native abort, OOM killer)
took its python traceback with it, and `faulthandler`, which writes to the *real* fd 2, never landed
in `notes/t13_rank<N>.log`.

So the redirection is done at the fd level (dup2), before `import deepinfer`:

- fd 1/2 -> `notes/t13d_rank<N>.log` (append, line buffered, shared by every layer),
- `PYTHONFAULTHANDLER=1` makes the interpreter dump a Python stack on SIGSEGV/SIGABRT/SIGBUS,
- `faulthandler.dump_traceback_later(interval, repeat=True)` dumps every live thread's stack on a
  timer, so a rank that is stuck (not crashed) still shows where it waits,
- the PID, the GPU it binds and `/proc/self/status` high-water marks are recorded next to the log,
  because the launcher only learns the child PID after `start()` and a dead rank can only be
  matched to its card through this record.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time
import traceback


def _fd_to(path: str) -> None:
    """Point fd 1 and 2 at `path` so every writer (print, logging, C abort, faulthandler) lands there."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    if fd > 2:
        os.close(fd)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except (AttributeError, ValueError):
            pass


def _report_vitals(tag: str) -> None:
    """One line a parser can read: pid, card, RSS/VmPeak, thread count."""
    status = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key in ("VmPeak", "VmRSS", "VmHWM", "Threads"):
                    status[key] = value.strip()
    except OSError:
        pass
    card = os.environ.get("MUSA_VISIBLE_DEVICES", "<unset>")
    print(
        f"[T13D] {tag} pid={os.getpid()} ppid={os.getppid()} card={card} "
        f"VmPeak={status.get('VmPeak', '?')} VmRSS={status.get('VmRSS', '?')} "
        f"VmHWM={status.get('VmHWM', '?')} Threads={status.get('Threads', '?')}",
        flush=True,
    )


def run_rank(rank: int, log_dir: str, body) -> None:
    """Run one rank body with fd-level logging, faulthandler, and vitals records."""
    os.makedirs(log_dir, exist_ok=True)
    prefix = os.environ.get("T13_LOG_PREFIX", "t13d")
    log_path = os.path.join(log_dir, f"{prefix}_rank{rank}.log")
    _fd_to(log_path)

    os.environ.setdefault("PYTHONFAULTHANDLER", "1")
    interval = int(os.environ.get("T13_FAULTHANDLER_SEC", "600"))
    if interval > 0:
        # repeat=True: the dump is a heartbeat, not a one-shot, so the *stuck* phase is captured too.
        faulthandler.dump_traceback_later(interval, repeat=True, file=sys.stderr)

    print(f"[T13D] rank {rank} START {time.strftime('%H:%M:%S')} log={log_path}", flush=True)
    _report_vitals("VITALS_START")
    t0 = time.time()
    code = 0
    try:
        body()
    except SystemExit as exc:  # a body that finishes with an exit code
        code = int(exc.code or 0)
        if code:
            traceback.print_exc()
    except BaseException:  # noqa: BLE001 - the rank must record why it dies, then die loudly
        code = 1
        print(f"[T13D] rank {rank} FAILED", flush=True)
        traceback.print_exc()
    finally:
        faulthandler.cancel_dump_traceback_later()
        _report_vitals("VITALS_END")
        print(f"[T13D] rank {rank} EXIT code={code} wall={time.time() - t0:.1f}s", flush=True)
    if code:
        raise SystemExit(code)
