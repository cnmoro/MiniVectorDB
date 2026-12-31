"""Out-of-core vector storage.

Vectors live in a single file on disk, one fixed-size row per slot. Reads go
through explicit positional I/O into reusable buffers rather than a memory
map, so resident memory stays bounded by ``CHUNK_BYTES`` no matter how large
the file grows.

Positional reads and writes also make the file safe to share between
processes and threads: writers touch only the row slots they were given,
readers use generation-tracked handle pools (and ref-counted POSIX FDs) so
``reopen()`` never closes a handle out from under an active reader, read-only
mounts are supported automatically, and dead ephemeral threads never leak file
descriptors.
"""
from __future__ import annotations

import ctypes
import errno
import os
import queue
import tempfile
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np
from threadpoolctl import ThreadpoolController

#: Supported on-disk precisions. Vectors are always read back as float32.
DTYPES = {
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float16),
    "int8": np.dtype(np.int8),
}

#: Vectors are unit-normalized before writing, so int8 rows scale by 127.
INT8_SCALE = 127.0

#: Total bytes held in scan buffers across all scan threads (memory ceiling).
CHUNK_BYTES = 8 << 20

#: Maximum extra bytes pre-allocated in one geometric growth step (64 MiB),
#: avoiding 50-100% disk waste on multi-gigabyte vector files.
MAX_GROWTH_BYTES = 64 << 20

#: Tile width ceiling (in rows and bytes) for widening quantized vectors into
#: an L2-hot float32 scratch buffer before calling BLAS SGEMV.
QUANT_TILE_ROWS = 512
QUANT_TILE_MAX_BYTES = 256 << 10  # <= 256 KiB per worker keeps high-dim int8 inside CHUNK_BYTES

MIN_CAPACITY = 1024

#: Above ``1 / GATHER_RATIO`` of the store, a chunk-skipping masked scan is
#: preferred over random scattered reads. Contiguous runs still use gather
#: regardless of row count (decided by run count, not row count alone).
GATHER_RATIO = 20

#: Above this many contiguous disk runs per 1 GiB of active scan bytes,
#: sequential chunk-skipping scan beats random seeks (especially on cold
#: larger-than-RAM storage).
MAX_GATHER_RUNS_PER_GIB = 2000

#: Minimum scan bytes before parallelising across worker threads.
PARALLEL_MIN_BYTES = 1 << 20


def _effective_cpu_count() -> int:
    """Return usable CPU count, respecting Linux cgroup v2 and v1 quotas.

    Inside OpenShift/Kubernetes containers ``os.cpu_count()`` reports the host
    node's full core count rather than the pod's ``limits.cpu`` quota, which
    would otherwise oversubscribe scan threads and trigger cgroup throttling.
    """
    host = os.cpu_count() or 1
    cgroup_cpus: Optional[int] = None
    # cgroup v2: "/sys/fs/cgroup/cpu.max" -> "<quota> <period>" or "max <period>"
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:
            parts = f.read().strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                cgroup_cpus = max(1, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass
    # cgroup v1 fallback
    if cgroup_cpus is None:
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as fq:
                quota = int(fq.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as fp:
                period = int(fp.read().strip())
            if quota > 0 and period > 0:
                cgroup_cpus = max(1, (quota + period - 1) // period)
        except (OSError, ValueError):
            pass
    if cgroup_cpus is not None:
        return max(1, min(host, cgroup_cpus))
    return max(1, host)


#: Default scan parallelism: half the effective logical CPUs (cgroup-aware), minimum 1.
DEFAULT_SCAN_THREADS = max(1, _effective_cpu_count() // 2)

_HAS_POSITIONAL_IO = hasattr(os, "preadv") and hasattr(os, "pwritev")
_HAS_FADVISE = hasattr(os, "posix_fadvise")


# -- fork-safe hybrid (process-wide + per-thread) BLAS single-thread guard --

_BLAS_LOCK = threading.Lock()
_BLAS_PID = os.getpid()
_BLAS_CTRL: Optional[ThreadpoolController] = None
_BLAS_ACTIVE_COUNT = 0
_BLAS_SAVED_ORIG: List[Tuple[object, Optional[int]]] = []


def _reset_blas_after_fork() -> None:
    global _BLAS_LOCK, _BLAS_PID, _BLAS_CTRL, _BLAS_ACTIVE_COUNT, _BLAS_SAVED_ORIG
    _BLAS_LOCK = threading.Lock()
    _BLAS_PID = os.getpid()
    _BLAS_CTRL = None
    _BLAS_ACTIVE_COUNT = 0
    _BLAS_SAVED_ORIG = []


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_blas_after_fork)


def _is_thread_local_blas(lib) -> bool:
    """Whether ``lib.set_num_threads`` is thread-local rather than process-wide."""
    api = getattr(lib, "internal_api", None)
    if api == "mkl":
        return True
    if os.name != "nt":
        if api == "openmp":
            return True
        if api == "openblas" and getattr(lib, "threading_layer", None) == "openmp":
            return True
    return False


@contextmanager
def _blas_single_thread() -> Iterator[None]:
    """Limit BLAS to 1 thread cleanly across pthreads OpenBLAS, MKL, OpenMP, and fork.

    Process-wide BLAS libraries (such as pthreads OpenBLAS or BLIS) are ref-counted
    under ``_BLAS_LOCK`` so the true baseline thread count is captured once on the
    ``0 -> 1`` transition and restored on ``1 -> 0`` (calling
    ``clear_controlling_thread(force=True)`` so threadpoolctl >= 3.6 never drops
    the restore or permanently pins OpenBLAS to 1 thread). Thread-local libraries
    (MKL, POSIX OpenMP) are saved and restored independently per thread.
    """
    global _BLAS_CTRL, _BLAS_PID, _BLAS_ACTIVE_COUNT, _BLAS_SAVED_ORIG
    pid = os.getpid()
    ctrl = _BLAS_CTRL
    if ctrl is None or _BLAS_PID != pid:
        with _BLAS_LOCK:
            if _BLAS_CTRL is None or _BLAS_PID != pid:
                _BLAS_CTRL = ThreadpoolController()
                _BLAS_PID = pid
                _BLAS_ACTIVE_COUNT = 0
                _BLAS_SAVED_ORIG = []
            ctrl = _BLAS_CTRL

    libs = getattr(ctrl, "lib_controllers", ())
    proc_libs = []
    tls_libs = []
    for lib in libs:
        if _is_thread_local_blas(lib):
            tls_libs.append(lib)
        else:
            proc_libs.append(lib)

    proc_entered = False
    if proc_libs:
        with _BLAS_LOCK:
            if _BLAS_ACTIVE_COUNT == 0:
                saved: List[Tuple[object, Optional[int]]] = []
                for lib in proc_libs:
                    orig = lib.get_num_threads()
                    saved.append((lib, orig))
                    clear_fn = getattr(lib, "clear_controlling_thread", None)
                    if clear_fn is not None:
                        clear_fn(force=True)
                    lib.set_num_threads(1)
                _BLAS_SAVED_ORIG = saved
            _BLAS_ACTIVE_COUNT += 1
            proc_entered = True

    tls_saved: List[Tuple[object, Optional[int]]] = []
    try:
        for lib in tls_libs:
            orig = lib.get_num_threads()
            tls_saved.append((lib, orig))
            lib.set_num_threads(1)
        yield
    finally:
        for lib, orig in reversed(tls_saved):
            if orig is not None:
                lib.set_num_threads(orig)
        if proc_entered:
            with _BLAS_LOCK:
                _BLAS_ACTIVE_COUNT = max(0, _BLAS_ACTIVE_COUNT - 1)
                if _BLAS_ACTIVE_COUNT == 0 and _BLAS_SAVED_ORIG:
                    saved = _BLAS_SAVED_ORIG
                    _BLAS_SAVED_ORIG = []
                    for lib, orig in reversed(saved):
                        clear_fn = getattr(lib, "clear_controlling_thread", None)
                        if clear_fn is not None:
                            clear_fn(force=True)
                        if orig is not None:
                            lib.set_num_threads(orig)
                        if clear_fn is not None:
                            clear_fn(force=True)


def _system_memory_bytes() -> Optional[int]:
    """Total physical RAM in bytes on POSIX and Windows."""
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
        except (ValueError, OSError):
            pass
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except Exception:
            pass
    return None


_SYSTEM_MEMORY = _system_memory_bytes()


def normalize(vectors: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """L2-normalize rows so that an inner product equals cosine similarity.

    Processes rows in bounded float64 tiles so extreme valid float32
    magnitudes (e.g. ``1e20`` or ``1e-25``) never overflow/underflow AND
    large batches do not spike 6x RAM. Copies by default so caller-owned
    arrays are never mutated in place.
    """
    if copy:
        vectors = np.array(vectors, dtype=np.float32, copy=True, order="C")
    else:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    n_rows, dim = vectors.shape
    if n_rows == 0:
        return vectors

    # Bound float64 working slice to <= 4 MiB so normalize never explodes RAM.
    tile_rows = max(1, (4 << 20) // max(1, dim * 8))
    for start in range(0, n_rows, tile_rows):
        end = min(start + tile_rows, n_rows)
        v64 = vectors[start:end].astype(np.float64, copy=True)
        norms = np.linalg.norm(v64, axis=1, keepdims=True)
        np.divide(v64, norms, out=v64, where=norms > 0)
        vectors[start:end] = v64
    return vectors


def _contiguous_runs(rows: np.ndarray) -> List[Tuple[int, int]]:
    """Split sorted row numbers into ``(start_row, length)`` runs."""
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    ends[:-1] = breaks
    ends[-1] = rows.size
    return list(zip(rows[starts].tolist(), (ends - starts).tolist()))


def _count_runs(sorted_rows: np.ndarray) -> int:
    if sorted_rows.size == 0:
        return 0
    return int(np.count_nonzero(np.diff(sorted_rows) != 1)) + 1


class _RefHandle:
    """Reference-counted file handle so POSIX ``reopen()`` never closes an active FD."""

    __slots__ = ("handle", "generation", "_lock", "_refs")

    def __init__(self, handle, generation: int) -> None:
        self.handle = handle
        self.generation = generation
        self._lock = threading.Lock()
        self._refs = 1  # owned by VectorStore until swapped out or closed

    def acquire(self) -> bool:
        with self._lock:
            if self._refs <= 0:
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        close_now = False
        with self._lock:
            if self._refs <= 0:
                return
            self._refs -= 1
            if self._refs == 0:
                close_now = True
        if close_now:
            try:
                if not self.handle.closed:
                    self.handle.close()
            except OSError:  # pragma: no cover
                pass


def _close_store_resources(handles_ref: list, pool_ref: list, rpool_ref: list) -> None:
    """Finalizer helper closing all open file handles and thread pools."""
    for pool in pool_ref:
        try:
            pool.shutdown(wait=False)
        except Exception:  # pragma: no cover
            pass
    pool_ref.clear()
    for rpool in rpool_ref:
        while True:
            try:
                _, h = rpool.get_nowait()
            except queue.Empty:
                break
            try:
                if not h.closed:
                    h.close()
            except OSError:  # pragma: no cover
                pass
    rpool_ref.clear()
    for item in handles_ref:
        try:
            if isinstance(item, _RefHandle):
                item.release()
            elif not item.closed:
                item.close()
        except OSError:  # pragma: no cover
            pass
    handles_ref.clear()


def _pread_handle(handle, offset: int, buffer: memoryview, io_lock: Optional[threading.Lock] = None) -> None:
    """Read ``len(buffer)`` bytes at ``offset``, looping over short reads."""
    total = len(buffer)
    pos = 0
    if _HAS_POSITIONAL_IO:
        fd = handle.fileno()
        while pos < total:
            n = os.preadv(fd, [buffer[pos:]], offset + pos)
            if n <= 0:
                break
            pos += n
    else:  # pragma: no cover - Windows fallback
        if io_lock is not None:
            with io_lock:
                while pos < total:
                    handle.seek(offset + pos)
                    n = handle.readinto(buffer[pos:])
                    if not n:
                        break
                    pos += n
        else:
            while pos < total:
                handle.seek(offset + pos)
                n = handle.readinto(buffer[pos:])
                if not n:
                    break
                pos += n
    if pos < total:
        buffer[pos:] = bytes(total - pos)


def _pwrite_handle(handle, offset: int, data: memoryview, io_lock: Optional[threading.Lock] = None) -> None:
    """Write all bytes of ``data`` at ``offset``, looping over short writes."""
    total = len(data)
    pos = 0
    if _HAS_POSITIONAL_IO:
        fd = handle.fileno()
        while pos < total:
            n = os.pwritev(fd, [data[pos:]], offset + pos)
            if n <= 0:
                raise OSError(f"Short pwritev at offset {offset + pos} ({pos}/{total} bytes written)")
            pos += n
    else:  # pragma: no cover - Windows fallback
        if io_lock is not None:
            with io_lock:
                while pos < total:
                    handle.seek(offset + pos)
                    n = handle.write(data[pos:])
                    if not n:
                        raise OSError(f"Short write at offset {offset + pos} ({pos}/{total} bytes written)")
                    pos += n
        else:
            while pos < total:
                handle.seek(offset + pos)
                n = handle.write(data[pos:])
                if not n:
                    raise OSError(f"Short write at offset {offset + pos} ({pos}/{total} bytes written)")
                pos += n


class VectorStore:
    """A growable, disk-resident matrix of ``dim``-sized rows."""

    def __init__(
        self,
        path: str,
        dim: int,
        dtype: str = "float32",
        scan_threads: Optional[int] = None,
        *,
        read_only: bool = False,
        scan_pool_provider: Optional[Callable[[], ThreadPoolExecutor]] = None,
        shared_pool_tls: Optional[threading.local] = None,
    ):
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPES)}")
        if int(dim) <= 0:
            raise ValueError(f"Vectors need at least one dimension, got {dim}.")
        self.path = path
        self.dim = int(dim)
        self.dtype_name = dtype
        self.dtype = DTYPES[dtype]
        self.row_bytes = self.dim * self.dtype.itemsize
        self.scan_threads = max(1, int(scan_threads)) if scan_threads is not None else DEFAULT_SCAN_THREADS
        self._io_lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._scan_count_lock = threading.Lock()
        self._pid = os.getpid()
        self._closed = False
        self._force_read_only = bool(read_only)
        self._read_only = bool(read_only)
        self._generation = 0
        self._active_scans = 0

        self._handle = self._open()
        self._ref_handle: Optional[_RefHandle] = _RefHandle(self._handle, self._generation)
        self._max_read_pool = max(8, self.scan_threads + 4)
        self._read_pool: queue.LifoQueue = queue.LifoQueue(maxsize=self._max_read_pool)

        self._scan_pool: Optional[ThreadPoolExecutor] = None
        self._scan_pool_provider = scan_pool_provider
        self._using_shared_tls = shared_pool_tls is not None
        self._pool_tls = shared_pool_tls if shared_pool_tls is not None else threading.local()

        self._tracked_handles: list = [self._ref_handle]
        self._tracked_pools: list = []
        self._tracked_rpools: list = [self._read_pool]
        self._finalizer = weakref.finalize(
            self,
            _close_store_resources,
            self._tracked_handles,
            self._tracked_pools,
            self._tracked_rpools,
        )

    def _open(self):
        if self._force_read_only:
            self._read_only = True
            return open(self.path, "rb", buffering=0)
        if not os.path.exists(self.path):
            with open(self.path, "ab"):
                pass
        try:
            fh = open(self.path, "r+b", buffering=0)
            self._read_only = False
            return fh
        except OSError as exc:
            if isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EROFS):
                self._read_only = True
                return open(self.path, "rb", buffering=0)
            raise

    def _open_readonly(self):
        return open(self.path, "rb", buffering=0)

    def _require_writable(self) -> None:
        if self._read_only:
            raise PermissionError(f"{self.path} is opened read-only and cannot be modified.")

    def _drain_read_pool(self) -> None:
        while True:
            try:
                _, h = self._read_pool.get_nowait()
            except queue.Empty:
                break
            try:
                if not h.closed:
                    h.close()
            except OSError:  # pragma: no cover
                pass

    def _reset_after_fork_locked(self) -> None:
        """Drop inherited file descriptors and pools in a forked child.

        Updates ``self._pid`` LAST so racing threads in the child cannot bypass
        double-checked locking before re-initialization succeeds, and closes
        the inherited handle directly without locking ``old_ref._lock``.
        """
        if self._closed:
            self._pid = os.getpid()
            return
        old_ref = self._ref_handle
        new_handle = self._open()
        new_gen = self._generation + 1
        new_ref = _RefHandle(new_handle, new_gen)

        # Commit new state before updating _pid.
        with self._scan_count_lock:
            self._active_scans = 0
        self._generation = new_gen
        self._handle = new_handle
        self._ref_handle = new_ref
        self._drain_read_pool()
        self._scan_pool = None
        if not self._using_shared_tls:
            self._pool_tls = threading.local()
        self._tracked_handles[:] = [new_ref]
        self._tracked_pools.clear()
        if old_ref is not None:
            try:
                if not old_ref.handle.closed:
                    old_ref.handle.close()
            except OSError:  # pragma: no cover
                pass
        self._pid = os.getpid()

    @property
    def _file(self):
        """The primary handle, reopened if inherited across a fork."""
        if os.getpid() != self._pid:
            with self._io_lock, self._pool_lock:
                if os.getpid() != self._pid:
                    self._reset_after_fork_locked()
        return self._handle

    @contextmanager
    def _checkout_read_handle(self):
        """Check out a generation-safe read handle that ``reopen()`` cannot close mid-read."""
        _ = self._file  # ensure fork check runs first
        if _HAS_POSITIONAL_IO:
            while True:
                with self._pool_lock:
                    if self._closed or self._ref_handle is None:
                        raise ValueError("I/O operation on closed VectorStore.")
                    ref = self._ref_handle
                    if ref.acquire():
                        break
            try:
                yield ref.handle
            finally:
                ref.release()
            return

        # Windows: bounded pool of dedicated read-only handles (re-checks _closed after open).
        with self._pool_lock:
            if self._closed:
                raise ValueError("I/O operation on closed VectorStore.")
            cur_gen = self._generation
        handle = None
        while True:
            try:
                gen, candidate = self._read_pool.get_nowait()
            except queue.Empty:
                break
            if gen == cur_gen and not candidate.closed:
                handle = candidate
                break
            try:
                if not candidate.closed:
                    candidate.close()
            except OSError:  # pragma: no cover
                pass
        if handle is None:
            handle = self._open_readonly()
            with self._pool_lock:
                if self._closed:
                    handle.close()
                    raise ValueError("I/O operation on closed VectorStore.")
        try:
            yield handle
        finally:
            put_back = False
            with self._pool_lock:
                if not self._closed and cur_gen == self._generation and not handle.closed:
                    try:
                        self._read_pool.put_nowait((cur_gen, handle))
                        put_back = True
                    except queue.Full:
                        pass
            if not put_back:
                try:
                    if not handle.closed:
                        handle.close()
                except OSError:  # pragma: no cover
                    pass

    def _get_scan_pool(self) -> ThreadPoolExecutor:
        """Lazily create a reusable thread pool (or use a caller-shared pool) for parallel scans."""
        _ = self._file
        if self._scan_pool_provider is not None:
            with self._pool_lock:
                if self._closed:
                    raise ValueError("VectorStore is closed.")
            return self._scan_pool_provider()
        with self._pool_lock:
            if self._closed:
                raise ValueError("VectorStore is closed.")
            if self._scan_pool is None:
                self._scan_pool = ThreadPoolExecutor(max_workers=self.scan_threads)
                self._tracked_pools.append(self._scan_pool)
            return self._scan_pool

    def reopen(self) -> None:
        """Reopen the file so a shared filesystem revalidates its cache."""
        with self._io_lock, self._pool_lock:
            if self._closed:
                return
            old_ref = self._ref_handle
            new_handle = self._open()
            self._generation += 1
            self._handle = new_handle
            self._ref_handle = _RefHandle(self._handle, self._generation)
            self._tracked_handles[:] = [self._ref_handle]
            self._drain_read_pool()
            self._pid = os.getpid()
        if old_ref is not None:
            old_ref.release()

    @property
    def capacity(self) -> int:
        """Row slots the file currently has room for, read from the filesystem."""
        return self.file_bytes // self.row_bytes

    @property
    def file_bytes(self) -> int:
        with self._io_lock:
            return os.fstat(self._file.fileno()).st_size

    # -- positional I/O ----------------------------------------------------

    def _pread(self, offset: int, buffer: memoryview) -> None:
        with self._checkout_read_handle() as handle:
            _pread_handle(handle, offset, buffer, None)

    def _pwrite(self, offset: int, data: memoryview) -> None:
        self._require_writable()
        with self._io_lock:
            _pwrite_handle(self._file, offset, data, None)

    def _fadvise(self, handle, offset: int, length: int, advice: int) -> None:
        if _HAS_FADVISE:
            try:
                os.posix_fadvise(handle.fileno(), offset, length, advice)
            except OSError:
                pass

    # -- file management ---------------------------------------------------

    def reserve(self, rows_needed: int) -> None:
        """Make sure at least ``rows_needed`` slots exist, growing with a capped step."""
        self._require_writable()
        with self._io_lock:
            fd = self._file.fileno()
            capacity = os.fstat(fd).st_size // self.row_bytes
            if rows_needed <= capacity:
                return
            min_cap = min(MIN_CAPACITY, max(1, MAX_GROWTH_BYTES // self.row_bytes))
            max_extra = max(min_cap, MAX_GROWTH_BYTES // self.row_bytes)
            grown = min(capacity * 2, capacity + max_extra)
            target = max(rows_needed, grown, min_cap)
            os.ftruncate(fd, target * self.row_bytes)

    def truncate(self, rows: int) -> None:
        """Shrink the file to ``rows`` slots, giving the space back."""
        self._require_writable()
        with self._io_lock:
            fd = self._file.fileno()
            if rows * self.row_bytes < os.fstat(fd).st_size:
                os.ftruncate(fd, rows * self.row_bytes)

    def sync(self) -> None:
        """Flush written rows to the storage device."""
        self._require_writable()
        with self._io_lock:
            fh = self._file
            fh.flush()
            os.fsync(fh.fileno())

    def flush(self) -> None:
        with self._io_lock:
            if not self._read_only and not self._file.closed:
                self._file.flush()

    def close(self) -> None:
        """Close all pools and file handles cleanly without AB-BA deadlocks or double-release."""
        with self._pool_lock:
            self._closed = True
            pool = self._scan_pool
            self._scan_pool = None
            self._tracked_pools.clear()

        if pool is not None:
            pool.shutdown(wait=True)

        with self._io_lock, self._pool_lock:
            self._drain_read_pool()
            if not self._using_shared_tls:
                self._pool_tls = threading.local()
            if not self._handle.closed and not self._read_only and os.getpid() == self._pid:
                try:
                    self._handle.flush()
                except OSError:  # pragma: no cover
                    pass
            ref = self._ref_handle
            self._ref_handle = None
            self._tracked_handles.clear()
            self._tracked_rpools.clear()
            self._finalizer.detach()
        if ref is not None:
            ref.release()

    # -- encoding ----------------------------------------------------------

    def _encode(self, vectors: np.ndarray) -> np.ndarray:
        if self.dtype_name == "int8":
            return np.clip(np.rint(vectors * INT8_SCALE), -127, 127).astype(np.int8)
        return np.ascontiguousarray(vectors, dtype=self.dtype)

    def _decode(self, raw: np.ndarray) -> np.ndarray:
        if self.dtype_name == "float32":
            return raw
        decoded = raw.astype(np.float32)
        if self.dtype_name == "int8":
            decoded /= INT8_SCALE
        return decoded

    @property
    def value_scale(self) -> float:
        return 1.0 / INT8_SCALE if self.dtype_name == "int8" else 1.0

    # -- reads and writes --------------------------------------------------

    def write(
        self,
        rows: np.ndarray,
        vectors: np.ndarray,
        *,
        normalize_rows: bool = False,
    ) -> None:
        """Write ``vectors`` into the given row slots, streaming in ``CHUNK_BYTES`` slices.

        When ``normalize_rows=True``, normalizes each chunk as it is written so
        huge batches never copy the full input matrix in RAM.
        """
        self._require_writable()
        rows = self._check_rows(rows)
        if rows.size == 0:
            return
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape != (rows.size, self.dim):
            raise ValueError(
                f"Expected vectors of shape {(rows.size, self.dim)}, got {vectors.shape}."
            )
        self.reserve(int(rows.max()) + 1)

        step = self.chunk_rows
        if rows.size == 1 or bool(np.all(np.diff(rows) == 1)):
            start_row = int(rows[0])
            for pos in range(0, rows.size, step):
                end = min(pos + step, rows.size)
                chunk = normalize(vectors[pos:end], copy=True) if normalize_rows else vectors[pos:end]
                encoded = self._encode(chunk)
                self._pwrite((start_row + pos) * self.row_bytes, memoryview(encoded).cast("B"))
            return

        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        position = 0
        for start, length in _contiguous_runs(sorted_rows):
            for offset in range(0, length, step):
                sub = min(step, length - offset)
                idx = order[position + offset : position + offset + sub]
                chunk = vectors[idx]
                if normalize_rows:
                    chunk = normalize(chunk, copy=False)  # vectors[idx] is already a fresh copy
                block = self._encode(chunk)
                self._pwrite((start + offset) * self.row_bytes, memoryview(block).cast("B"))
            position += length

    def copy_rows(self, sources: np.ndarray, targets: np.ndarray) -> None:
        """Copy raw on-disk row bytes from ``sources`` to ``targets`` without decoding."""
        self._require_writable()
        sources = self._check_rows(sources)
        targets = self._check_rows(targets)
        if sources.size != targets.size:
            raise ValueError("sources and targets must have equal length.")
        if sources.size == 0:
            return
        self.reserve(int(targets.max()) + 1)

        rb = self.row_bytes
        step = self.chunk_rows

        multi_batch_overlap = (
            sources.size > step
            and not (int(targets.max()) < int(sources.min()) or int(sources.max()) < int(targets.min()))
            and np.intersect1d(sources, targets).size > 0
        )

        if multi_batch_overlap:
            raw = np.empty((step, rb), dtype=np.uint8)
            raw_view = memoryview(raw).cast("B")
            with tempfile.TemporaryFile() as stage:
                for batch_start in range(0, sources.size, step):
                    src = sources[batch_start : batch_start + step]
                    cnt = src.size
                    s_order = np.argsort(src, kind="stable")
                    pos = 0
                    for run_start, run_len in _contiguous_runs(src[s_order]):
                        self._pread(run_start * rb, raw_view[pos * rb : (pos + run_len) * rb])
                        pos += run_len
                    inv_s = np.empty(cnt, dtype=np.int64)
                    inv_s[s_order] = np.arange(cnt, dtype=np.int64)
                    stage.write(np.ascontiguousarray(raw[inv_s]).tobytes())
                stage.seek(0)
                for batch_start in range(0, targets.size, step):
                    dst = targets[batch_start : batch_start + step]
                    cnt = dst.size
                    buf = np.frombuffer(stage.read(cnt * rb), dtype=np.uint8).reshape(cnt, rb)
                    d_order = np.argsort(dst, kind="stable")
                    write_buf = np.ascontiguousarray(buf[d_order])
                    w_view = memoryview(write_buf).cast("B")
                    pos = 0
                    for run_start, run_len in _contiguous_runs(dst[d_order]):
                        self._pwrite(run_start * rb, w_view[pos * rb : (pos + run_len) * rb])
                        pos += run_len
            return

        raw = np.empty((min(step, sources.size), rb), dtype=np.uint8)
        raw_view = memoryview(raw).cast("B")

        for batch_start in range(0, sources.size, step):
            src = sources[batch_start : batch_start + step]
            dst = targets[batch_start : batch_start + step]
            count = src.size

            s_order = np.argsort(src, kind="stable")
            pos = 0
            for run_start, run_len in _contiguous_runs(src[s_order]):
                self._pread(run_start * rb, raw_view[pos * rb : (pos + run_len) * rb])
                pos += run_len

            inv_s = np.empty(count, dtype=np.int64)
            inv_s[s_order] = np.arange(count, dtype=np.int64)
            d_order = np.argsort(dst, kind="stable")
            write_buf = np.ascontiguousarray(raw[inv_s[d_order]])
            w_view = memoryview(write_buf).cast("B")

            pos = 0
            for run_start, run_len in _contiguous_runs(dst[d_order]):
                self._pwrite(run_start * rb, w_view[pos * rb : (pos + run_len) * rb])
                pos += run_len

    def write_raw(self, start_row: int, raw: np.ndarray) -> None:
        """Write contiguous pre-encoded ``self.dtype`` rows starting at ``start_row``."""
        self._require_writable()
        if isinstance(start_row, bool) or not isinstance(start_row, (int, np.integer)):
            raise ValueError(f"start_row must be a non-negative integer, got {start_row!r}.")
        start_idx = int(start_row)
        if start_idx < 0:
            raise ValueError(f"start_row cannot be negative, got {start_idx}.")
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[1] != self.dim or raw.dtype != self.dtype:
            raise ValueError(
                f"Expected raw array of shape (N, {self.dim}) and dtype {self.dtype}, "
                f"got {raw.shape} / {raw.dtype}."
            )
        if raw.shape[0] == 0:
            return
        raw_c = np.ascontiguousarray(raw)
        self.reserve(start_idx + int(raw_c.shape[0]))
        step = self.chunk_rows
        for pos in range(0, raw_c.shape[0], step):
            end = min(pos + step, raw_c.shape[0])
            self._pwrite((start_idx + pos) * self.row_bytes, memoryview(raw_c[pos:end]).cast("B"))

    def read_raw(self, rows: np.ndarray) -> np.ndarray:
        """Read the given rows in requested order as raw on-disk ``self.dtype`` (no decode/drift)."""
        rows = self._check_rows(rows)
        if rows.size == 0:
            return np.zeros((0, self.dim), dtype=self.dtype)

        with self._checkout_read_handle() as handle:
            is_sorted = rows.size == 1 or bool(np.all(np.diff(rows) >= 0))
            if is_sorted:
                raw = np.empty((rows.size, self.dim), dtype=self.dtype)
                view = memoryview(raw).cast("B")
                position = 0
                for start, length in _contiguous_runs(rows):
                    byte_start = position * self.row_bytes
                    _pread_handle(
                        handle,
                        start * self.row_bytes,
                        view[byte_start : byte_start + length * self.row_bytes],
                        None,
                    )
                    position += length
                return raw

            order = np.argsort(rows, kind="stable")
            raw = np.empty((rows.size, self.dim), dtype=self.dtype)
            view = memoryview(raw).cast("B")
            position = 0
            for start, length in _contiguous_runs(rows[order]):
                byte_start = position * self.row_bytes
                _pread_handle(
                    handle,
                    start * self.row_bytes,
                    view[byte_start : byte_start + length * self.row_bytes],
                    None,
                )
                position += length

            inv = np.empty(order.size, dtype=np.int64)
            inv[order] = np.arange(order.size, dtype=np.int64)
            return raw[inv]

    def read(self, rows: np.ndarray) -> np.ndarray:
        """Read the given rows, in the order asked, as a float32 matrix."""
        raw = self.read_raw(rows)
        if raw.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._decode(raw)

    def _check_rows(self, rows: np.ndarray) -> np.ndarray:
        """Row numbers must be 1-D whole non-negative integers."""
        arr = np.asarray(rows)
        if arr.ndim != 1:
            raise ValueError(f"Row numbers must be a 1-D sequence, got shape {arr.shape}.")
        if arr.size and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Row numbers must be integers, got dtype {arr.dtype}.")
        arr = arr.astype(np.int64, copy=False)
        if arr.size and int(arr.min()) < 0:
            raise ValueError(f"Row numbers cannot be negative, got {int(arr.min())}.")
        return arr

    @property
    def chunk_rows(self) -> int:
        return max(1, CHUNK_BYTES // (self.row_bytes + 4))

    def _quant_tile_rows(self, rows_cap: int) -> int:
        """Tile width bounded by both QUANT_TILE_ROWS and QUANT_TILE_MAX_BYTES (256 KiB)."""
        max_by_bytes = max(1, QUANT_TILE_MAX_BYTES // (self.dim * 4))
        return min(rows_cap, QUANT_TILE_ROWS, max_by_bytes)

    def iter_chunks(self, n_rows: int) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield ``(start_row, block)`` blocks covering ``[0, n_rows)``."""
        step = self.chunk_rows
        buffer = np.empty((step, self.dim), dtype=self.dtype)
        view = memoryview(buffer).cast("B")
        with self._checkout_read_handle() as handle:
            for start in range(0, n_rows, step):
                length = min(step, n_rows - start)
                _pread_handle(handle, start * self.row_bytes, view[: length * self.row_bytes], None)
                yield start, buffer[:length]

    # -- scoring helpers ---------------------------------------------------

    def _score_block(
        self,
        block: np.ndarray,
        query: np.ndarray,
        f32_tile: Optional[np.ndarray],
        scores_buf: np.ndarray,
    ) -> np.ndarray:
        """Compute unscaled dot products ``block @ query`` using BLAS SGEMV."""
        n = block.shape[0]
        if self.dtype_name == "float32":
            return np.matmul(block, query, out=scores_buf[:n])
        tile = f32_tile.shape[0]
        out = scores_buf[:n]
        for s in range(0, n, tile):
            e = min(s + tile, n)
            np.copyto(f32_tile[: e - s], block[s:e], casting="unsafe")
            np.matmul(f32_tile[: e - s], query, out=out[s:e])
        return out

    # -- search ------------------------------------------------------------

    def search(
        self,
        query: np.ndarray,
        k: int,
        n_rows: int,
        active: Optional[np.ndarray] = None,
        candidate_rows: Optional[np.ndarray] = None,
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]] = None,
        candidate_stream: Optional[Iterable[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` best ``(rows, scores)`` by cosine similarity."""
        if k <= 0 or n_rows <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        query = normalize(query, copy=True)[0]
        scale = self.value_scale

        if candidate_stream is not None:
            return self._search_stream(query, k, n_rows, candidate_stream, active, chunk_mask_fn, scale)

        if candidate_rows is not None:
            candidate_rows = self._check_rows(candidate_rows)
            if candidate_rows.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            if int(candidate_rows.max()) >= n_rows:
                candidate_rows = candidate_rows[candidate_rows < n_rows]
                if candidate_rows.size == 0:
                    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

            if candidate_rows.size > 1 and not bool(np.all(np.diff(candidate_rows) > 0)):
                candidate_rows = np.unique(candidate_rows)

            if active is not None:
                candidate_rows = candidate_rows[active[candidate_rows]]
                if candidate_rows.size == 0:
                    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

            if chunk_mask_fn is None and self._should_gather(candidate_rows, n_rows):
                return self._search_gather(query, k, candidate_rows, scale)

            if n_rows <= 2_000_000:
                mask = np.zeros(n_rows, dtype=bool)
                mask[candidate_rows] = True
                active = mask
            else:
                sorted_cands = candidate_rows

                def _cand_chunk_mask(start: int, end: int) -> np.ndarray:
                    lo = int(np.searchsorted(sorted_cands, start, side="left"))
                    hi = int(np.searchsorted(sorted_cands, end, side="left"))
                    m = np.zeros(end - start, dtype=bool)
                    if hi > lo:
                        m[sorted_cands[lo:hi] - start] = True
                    return m

                if chunk_mask_fn is None:
                    chunk_mask_fn = _cand_chunk_mask
                else:
                    prev_fn = chunk_mask_fn

                    def _short_circuit_mask(start: int, end: int) -> np.ndarray:
                        # Check cheap in-RAM binary search FIRST so empty chunks
                        # skip prev_fn (e.g. SQLite free_rows_in_range) completely!
                        m = _cand_chunk_mask(start, end)
                        if not m.any():
                            return m
                        p = prev_fn(start, end)
                        return m if p is None else (p & m)

                    chunk_mask_fn = _short_circuit_mask

        return self._search_full(query, k, n_rows, active, chunk_mask_fn, scale)

    def _should_gather(self, sorted_rows: np.ndarray, n_rows: int) -> bool:
        """Decide gather vs. chunk-skipping masked scan by contiguous run count."""
        if GATHER_RATIO <= 0:
            return False
        n_runs = _count_runs(sorted_rows)
        if n_runs <= 64 and sorted_rows.size * 2 < n_rows:
            return True
        if sorted_rows.size * GATHER_RATIO >= n_rows:
            return False
        scan_bytes = n_rows * self.row_bytes
        if _SYSTEM_MEMORY is not None and scan_bytes > _SYSTEM_MEMORY // 2:
            max_runs = max(256, int((scan_bytes / (1 << 30)) * MAX_GATHER_RUNS_PER_GIB))
            if n_runs > max_runs:
                return False
        return True

    def _search_gather(
        self,
        query: np.ndarray,
        k: int,
        sorted_rows: np.ndarray,
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        step = self.chunk_rows
        buf_rows = min(step, sorted_rows.size)
        raw = np.empty((buf_rows, self.dim), dtype=self.dtype)
        view = memoryview(raw).cast("B")
        f32_tile = (
            np.empty((self._quant_tile_rows(buf_rows), self.dim), dtype=np.float32)
            if self.dtype_name != "float32"
            else None
        )
        scores_buf = np.empty(buf_rows, dtype=np.float32)
        rb = self.row_bytes

        best_rows = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        min_best = -np.inf

        with self._checkout_read_handle() as handle:
            for start in range(0, sorted_rows.size, step):
                rows = sorted_rows[start : start + step]
                pos = 0
                for run_start, run_len in _contiguous_runs(rows):
                    byte_start = pos * rb
                    _pread_handle(handle, run_start * rb, view[byte_start : byte_start + run_len * rb], None)
                    pos += run_len
                scores = self._score_block(raw[:pos], query, f32_tile, scores_buf)
                best_rows, best_scores, min_best = self._merge_topk_indexed(
                    best_rows, best_scores, min_best, rows, scores, k
                )

        return self._finalize_topk(best_rows, best_scores, k, scale)

    def _search_stream(
        self,
        query: np.ndarray,
        k: int,
        n_rows: int,
        stream: Iterable[np.ndarray],
        active: Optional[np.ndarray],
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]],
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stream arbitrarily many sorted candidate rows from a cursor in O(1) RAM."""
        step = self.chunk_rows
        raw = np.empty((step, self.dim), dtype=self.dtype)
        view = memoryview(raw).cast("B")
        f32_tile = (
            np.empty((self._quant_tile_rows(step), self.dim), dtype=np.float32)
            if self.dtype_name != "float32"
            else None
        )
        scores_buf = np.empty(step, dtype=np.float32)
        rb = self.row_bytes

        best_rows = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        min_best = -np.inf

        with self._checkout_read_handle() as handle:
            for batch in stream:
                rows = self._check_rows(batch)
                if rows.size == 0:
                    continue
                if int(rows.max()) >= n_rows:
                    rows = rows[rows < n_rows]
                    if rows.size == 0:
                        continue
                if rows.size > 1 and not bool(np.all(np.diff(rows) > 0)):
                    rows = np.unique(rows)
                if active is not None:
                    rows = rows[active[rows]]
                    if rows.size == 0:
                        continue
                for s in range(0, rows.size, step):
                    sub = rows[s : s + step]
                    if chunk_mask_fn is not None and sub.size:
                        # Bound each chunk_mask_fn call to a row-ID span <= step (strict O(1) RAM).
                        kept_parts: List[np.ndarray] = []
                        idx = 0
                        while idx < sub.size:
                            win_start = int(sub[idx])
                            win_limit = win_start + step
                            end_idx = int(np.searchsorted(sub, win_limit, side="left"))
                            win = sub[idx:end_idx]
                            win_end = int(win[-1]) + 1
                            m = chunk_mask_fn(win_start, win_end)
                            if m is None:
                                kept_parts.append(win)
                            else:
                                filtered = win[m[win - win_start]]
                                if filtered.size:
                                    kept_parts.append(filtered)
                            idx = end_idx
                        if not kept_parts:
                            continue
                        sub = kept_parts[0] if len(kept_parts) == 1 else np.concatenate(kept_parts)
                    pos = 0
                    for run_start, run_len in _contiguous_runs(sub):
                        byte_start = pos * rb
                        _pread_handle(
                            handle, run_start * rb, view[byte_start : byte_start + run_len * rb], None
                        )
                        pos += run_len
                    scores = self._score_block(raw[:pos], query, f32_tile, scores_buf)
                    best_rows, best_scores, min_best = self._merge_topk_indexed(
                        best_rows, best_scores, min_best, sub, scores, k
                    )

        return self._finalize_topk(best_rows, best_scores, k, scale)

    def _pool_worker_buffers(self, rows_cap: int) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Reusable buffers cached ONLY on persistent ``_scan_pool`` worker threads."""
        key = (rows_cap, self.dim, self.dtype_name, self._pid)
        cached = getattr(self._pool_tls, "scan_bufs", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        buf = np.empty((rows_cap, self.dim), dtype=self.dtype)
        f32_tile = (
            np.empty((self._quant_tile_rows(rows_cap), self.dim), dtype=np.float32)
            if self.dtype_name != "float32"
            else None
        )
        scores_buf = np.empty(rows_cap, dtype=np.float32)
        self._pool_tls.scan_bufs = (key, buf, f32_tile, scores_buf)
        return buf, f32_tile, scores_buf

    def _search_full(
        self,
        query: np.ndarray,
        k: int,
        n_rows: int,
        active: Optional[np.ndarray],
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]],
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Handle post-fork reset BEFORE touching _active_scans so _reset_after_fork_locked
        # can never wipe an active scan's +1 and drive _active_scans negative.
        _ = self._file

        total_bytes = n_rows * self.row_bytes
        drop_cache = (
            _HAS_FADVISE
            and _SYSTEM_MEMORY is not None
            and total_bytes > _SYSTEM_MEMORY // 2
        )

        with self._scan_count_lock:
            self._active_scans += 1
            concurrent_scans = max(1, self._active_scans)
        try:
            n_workers = max(1, self.scan_threads // concurrent_scans)
            if n_workers > 1 and total_bytes >= PARALLEL_MIN_BYTES and n_rows >= n_workers * 64:
                return self._search_full_parallel(
                    query, k, n_rows, active, chunk_mask_fn, scale, n_workers, drop_cache
                )

            with self._checkout_read_handle() as handle:
                if _HAS_FADVISE and total_bytes >= PARALLEL_MIN_BYTES:
                    self._fadvise(handle, 0, total_bytes, os.POSIX_FADV_SEQUENTIAL)
                step = self.chunk_rows
                buf_rows = min(step, n_rows)
                buf = np.empty((buf_rows, self.dim), dtype=self.dtype)
                f32_tile = (
                    np.empty((self._quant_tile_rows(buf_rows), self.dim), dtype=np.float32)
                    if self.dtype_name != "float32"
                    else None
                )
                scores_buf = np.empty(buf_rows, dtype=np.float32)
                if concurrent_scans > 1:
                    with _blas_single_thread():
                        return self._search_slice(
                            handle=handle,
                            r_start=0,
                            r_end=n_rows,
                            step=step,
                            query=query,
                            k=k,
                            active=active,
                            chunk_mask_fn=chunk_mask_fn,
                            scale=scale,
                            drop_cache=drop_cache,
                            finalize=True,
                            buffers=(buf, f32_tile, scores_buf),
                        )
                return self._search_slice(
                    handle=handle,
                    r_start=0,
                    r_end=n_rows,
                    step=step,
                    query=query,
                    k=k,
                    active=active,
                    chunk_mask_fn=chunk_mask_fn,
                    scale=scale,
                    drop_cache=drop_cache,
                    finalize=True,
                    buffers=(buf, f32_tile, scores_buf),
                )
        finally:
            with self._scan_count_lock:
                self._active_scans = max(0, self._active_scans - 1)

    def _search_full_parallel(
        self,
        query: np.ndarray,
        k: int,
        n_rows: int,
        active: Optional[np.ndarray],
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]],
        scale: float,
        n_workers: int,
        drop_cache: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        per_thread_bytes = max(self.row_bytes + 4, CHUNK_BYTES // n_workers)
        step = max(1, per_thread_bytes // (self.row_bytes + 4))
        pool = self._get_scan_pool()
        edges = np.linspace(0, n_rows, n_workers + 1, dtype=np.int64).tolist()

        if _HAS_FADVISE:
            with self._checkout_read_handle() as h:
                self._fadvise(h, 0, n_rows * self.row_bytes, os.POSIX_FADV_SEQUENTIAL)

        def worker(tid: int) -> Tuple[np.ndarray, np.ndarray]:
            a, b = edges[tid], edges[tid + 1]
            if a >= b:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            bufs = self._pool_worker_buffers(min(step, b - a))
            with _blas_single_thread(), self._checkout_read_handle() as handle:
                return self._search_slice(
                    handle=handle,
                    r_start=a,
                    r_end=b,
                    step=step,
                    query=query,
                    k=k,
                    active=active,
                    chunk_mask_fn=chunk_mask_fn,
                    scale=1.0,
                    drop_cache=drop_cache,
                    finalize=False,
                    buffers=bufs,
                )

        with _blas_single_thread():
            futures = []
            try:
                for tid in range(n_workers):
                    futures.append(pool.submit(worker, tid))
                parts = [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                if futures:
                    wait_futures(futures)
                raise

        rows_parts = [r for r, _ in parts if r.size]
        scores_parts = [s for _, s in parts if s.size]
        if not rows_parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return self._finalize_topk(np.concatenate(rows_parts), np.concatenate(scores_parts), k, scale)

    def _search_slice(
        self,
        handle,
        r_start: int,
        r_end: int,
        step: int,
        query: np.ndarray,
        k: int,
        active: Optional[np.ndarray],
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]],
        scale: float,
        drop_cache: bool,
        finalize: bool,
        buffers: Tuple[np.ndarray, Optional[np.ndarray], np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        buf, f32_tile, scores_buf = buffers
        view = memoryview(buf).cast("B")
        rb = self.row_bytes

        best_rows = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        min_best = -np.inf

        for start in range(r_start, r_end, step):
            end = min(start + step, r_end)
            length = end - start

            mask: Optional[np.ndarray] = None
            if active is not None:
                mask = active[start:end]
                if not mask.any():
                    continue
            if chunk_mask_fn is not None:
                dyn = chunk_mask_fn(start, end)
                if dyn is not None:
                    mask = dyn if mask is None else (mask & dyn)
                    if not mask.any():
                        continue

            byte_off = start * rb
            byte_len = length * rb
            _pread_handle(handle, byte_off, view[:byte_len], None)
            scores = self._score_block(buf[:length], query, f32_tile, scores_buf)
            if drop_cache:
                self._fadvise(handle, byte_off, byte_len, os.POSIX_FADV_DONTNEED)

            if mask is not None:
                scores = scores.copy() if not scores.flags.writeable else scores
                scores[~mask] = -np.inf

            best_rows, best_scores, min_best = self._merge_topk_range(
                best_rows, best_scores, min_best, start, scores, k, has_mask=(mask is not None)
            )

        if finalize:
            return self._finalize_topk(best_rows, best_scores, k, scale)
        return best_rows, best_scores

    @staticmethod
    def _merge_topk_range(
        best_rows: np.ndarray,
        best_scores: np.ndarray,
        min_best: float,
        start: int,
        scores: np.ndarray,
        k: int,
        has_mask: bool,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        if best_scores.size >= k:
            cand = np.flatnonzero(scores > min_best)
            if cand.size == 0:
                return best_rows, best_scores, min_best
            rows = cand + start
            vals = scores[cand]
        else:
            if scores.size > k:
                top = np.argpartition(scores, scores.size - k)[-k:]
                rows = top + start
                vals = scores[top]
            else:
                rows = np.arange(start, start + scores.size, dtype=np.int64)
                vals = scores.copy()

        if has_mask:
            valid = vals > -np.inf
            if not valid.all():
                rows, vals = rows[valid], vals[valid]
                if vals.size == 0:
                    return best_rows, best_scores, min_best

        best_rows = np.concatenate((best_rows, rows))
        best_scores = np.concatenate((best_scores, vals))
        if best_scores.size > k:
            top = np.argpartition(best_scores, best_scores.size - k)[-k:]
            best_rows, best_scores = best_rows[top], best_scores[top]
            min_best = float(best_scores.min())
        elif best_scores.size == k:
            min_best = float(best_scores.min())
        return best_rows, best_scores, min_best

    @staticmethod
    def _merge_topk_indexed(
        best_rows: np.ndarray,
        best_scores: np.ndarray,
        min_best: float,
        row_ids: np.ndarray,
        scores: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        if best_scores.size >= k:
            cand = np.flatnonzero(scores > min_best)
            if cand.size == 0:
                return best_rows, best_scores, min_best
            rows = row_ids[cand]
            vals = scores[cand]
        else:
            if scores.size > k:
                top = np.argpartition(scores, scores.size - k)[-k:]
                rows = row_ids[top]
                vals = scores[top]
            else:
                rows = row_ids
                vals = scores.copy()

        best_rows = np.concatenate((best_rows, rows))
        best_scores = np.concatenate((best_scores, vals))
        if best_scores.size > k:
            top = np.argpartition(best_scores, best_scores.size - k)[-k:]
            best_rows, best_scores = best_rows[top], best_scores[top]
            min_best = float(best_scores.min())
        elif best_scores.size == k:
            min_best = float(best_scores.min())
        return best_rows, best_scores, min_best

    @staticmethod
    def _finalize_topk(
        best_rows: np.ndarray, best_scores: np.ndarray, k: int, scale: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if best_scores.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        order = np.argsort(-best_scores, kind="stable")[:k]
        rows = best_rows[order]
        scores = best_scores[order].astype(np.float32, copy=False)
        if scale != 1.0:
            scores = scores * np.float32(scale)
        return rows, scores
