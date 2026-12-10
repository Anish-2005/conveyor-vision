"""Keep the process at full speed."""
from __future__ import annotations

import contextlib
import ctypes
import os

import cv2

_THREADS = 4  # more only compete with each other on pictures this small


def keep_pace() -> None:
    """Tune this process for steady frame times.

    Windows slows down programs whose window is in the background. A monitor that
    has to keep up with a camera must opt out of that.
    """
    cv2.setNumThreads(_THREADS)
    if os.name == "nt":
        with contextlib.suppress(OSError, AttributeError):
            _opt_out_of_efficiency_mode()


def _opt_out_of_efficiency_mode() -> None:
    class PowerThrottling(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulong) for name in ("version", "control", "state")]

    above_normal, power_throttling, execution_speed = 0x8000, 4, 1
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    this = ctypes.c_void_p(kernel.GetCurrentProcess())
    wish = PowerThrottling(1, execution_speed, 0)
    kernel.SetProcessInformation(this, power_throttling, ctypes.byref(wish), ctypes.sizeof(wish))
    kernel.SetPriorityClass(this, above_normal)
