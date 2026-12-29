"""Find the performance cores of a hybrid Windows CPU and start processes on them."""

import contextlib
import ctypes
import sys

RELATION_PROCESSOR_CORE = 0


def core_records(raw):
    """Return (efficiency class, affinity mask) of each physical core.

    Parameters
    ----------
    raw : bytes
        The buffer that GetLogicalProcessorInformationEx fills for
        RelationProcessorCore.

    Returns
    -------
    list of tuple of int
        One pair per core. Windows gives faster cores a higher class.
    """
    cores, offset = [], 0
    while offset < len(raw):
        size = int.from_bytes(raw[offset + 4:offset + 8], "little")
        cores.append((raw[offset + 9], int.from_bytes(raw[offset + 32:offset + 40], "little")))
        offset += size
    return cores


def performance_mask(cores):
    """Return an affinity mask with one logical processor of each fastest core.

    Parameters
    ----------
    cores : list of tuple of int
        (efficiency class, affinity mask) of each physical core.

    Returns
    -------
    int or None
        None when every core has the same efficiency class.
    """
    classes = {efficiency for efficiency, _ in cores}
    if len(classes) < 2:
        return None
    # We keep only the lowest bit of each core so that two busy threads never share one core.
    return sum(mask & -mask for efficiency, mask in cores if efficiency == max(classes))


def _kernel32():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                              ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return kernel


def _checked(done):
    if not done:
        raise ctypes.WinError(ctypes.get_last_error())


def machine_cores():
    """Return (efficiency class, affinity mask) of each physical core of this Windows machine."""
    kernel = _kernel32()
    size = ctypes.c_ulong(0)
    # Call once without a buffer to learn the size to allocate.
    kernel.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, None, ctypes.byref(size))
    buffer = ctypes.create_string_buffer(size.value)
    _checked(kernel.GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer, ctypes.byref(size)))
    return core_records(buffer.raw[:size.value])


def affinity():
    """Return the affinity mask of the current Windows process."""
    kernel = _kernel32()
    process, system = ctypes.c_size_t(0), ctypes.c_size_t(0)
    _checked(kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(system)))
    return process.value


def set_affinity(mask):
    """Set the affinity mask of the current Windows process."""
    kernel = _kernel32()
    _checked(kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask))


@contextlib.contextmanager
def on_performance_cores(pin=True):
    """Restrict the current process to the performance cores inside the block.

    Start a child process inside the block to keep it on those cores after
    the block ends. Do nothing on a machine that is not a hybrid Windows CPU.

    Parameters
    ----------
    pin : bool
        Pass False to leave the affinity unchanged.
    """
    mask = performance_mask(machine_cores()) if pin and sys.platform == "win32" else None
    if mask is None:
        yield
        return
    before = affinity()
    set_affinity(mask)
    try:
        yield
    finally:
        set_affinity(before)
