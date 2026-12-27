"""Ask the kernel to end this process with its parent (Linux ``prctl``).

The signal follows the parent *thread*: start the process from the parent's main thread. A parent
that died before the call is not reported by it, so a caller checks ``os.getppid()`` after it.
"""

from __future__ import annotations

import ctypes
import signal

PR_SET_PDEATHSIG = 1  # prctl(2) option: the signal the kernel sends when the parent thread dies


def set_pdeathsig(signum: int = signal.SIGKILL) -> None:
    """Ask the kernel to send this process ``signum`` when its parent thread dies."""
    libc = ctypes.CDLL(None, use_errno=True)
    if (
        libc.prctl(PR_SET_PDEATHSIG, signum, 0, 0, 0) != 0
    ):  # pragma: no cover (prctl cannot fail here)
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
