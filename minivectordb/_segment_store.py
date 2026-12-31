"""Lock-free, immutable-segment out-of-core storage for shared/multi-pod volumes.

Designed for Kubernetes/OpenShift ``ReadWriteMany`` (RWX) PVCs — NFSv3 (even
mounted with ``nolock``), NFSv4, CephFS/ODF, GlusterFS, CIFS, and FUSE/CSI
drivers — where POSIX ``fcntl`` byte-range locking cannot be assumed reliable.

Core invariants:
1. **Strict immutability:** No published file is ever modified in place, and no
   two pods ever write to the same file. Every write builds files in a private
   staging path, calls ``os.fsync()``, and publishes atomically via
   ``os.replace()`` (or atomic ``os.link()`` for exclusive config creation).
2. **Zero ``fcntl`` locks:** Large segments store metadata in self-contained
   SQLite v2 databases (``journal_mode=OFF``, ``temp_store=FILE`` at build time)
   opened by all readers with ``?mode=ro&immutable=1`` — zero filesystem locks,
   zero WAL/shm, full read-only mount (``ROX``) compatibility. Small writes
   (``<= 256`` rows) publish a single compact binary ``.sseg`` file (1 ``fsync``
   + 1 ``rename``).
3. **Total deterministic LWW ordering & tombstone retention:** Every record and
   tombstone preserves its originating Hybrid Logical Clock version ``ver``
   across compactions (via bounded-RAM ``versions`` table). Tombstones are
   retained for ``slot_reuse_delay`` (filesystem-clock relative) so concurrent
   compactions or slow in-flight writes cannot resurrect deleted rows.
4. **Strict O(1) RAM out-of-core operation:** Streaming k-way merge compaction,
   O(1)-RAM chunk-masked shadowing fallback for heavy update/delete ratios,
   bounded version maps, and bottom-up filesystem-clock GC with fail-safe abort
   on transient manifest I/O errors.
"""
from __future__ import annotations

import copy
import errno
import heapq
import json
import math
import os
import shutil
import sqlite3
import struct
import tempfile
import threading
import time
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote as _url_quote

import numpy as np

from ._metadata_store import (
    FILTER_RAM_ROWS,
    META_INDEX_V2_INDEXES,
    META_INDEX_V2_TABLE,
    SCHEMA_VERSION,
    SLOT_REUSE_DELAY_SECONDS,
    MetadataStore,
    _as_clauses,
    _chunks,
    _close_pool_and_conns,
    _index_rows,
    _multi_insert,
    _sqlite_ro_uri,
    decode as decode_json,
    encode,
    matches_filter,
    validate_filter_tree,
)
from ._vector_store import CHUNK_BYTES, DEFAULT_SCAN_THREADS, DTYPES, INT8_SCALE, VectorStore, normalize
from .rerank import autocut as autocut_scores

SEGMENTS_DIR = "segments"
STAGING_DIR = "_staging"
STORAGE_CONFIG_FILE = "storage.json"
DIMENSION_CONFIG_FILE = "dimension.json"
STORAGE_FORMAT = "segments_v1"

MICRO_MAGIC = b"MVSG0001"
MICRO_HEADER_STRUCT = struct.Struct("<8sI")

#: Maximum live rows / tombstones written as a single-file compact micro-segment.
MICRO_MAX_ROWS = 256
MICRO_MAX_TOMBSTONES = 1024

#: Tiered auto-compaction thresholds (keep active segment count small & bounded).
TIER0_COMPACT_COUNT = 12
TIER_COMPACT_COUNT = 6

#: Best-effort non-blocking compaction dedup marker staleness (seconds, FS clock).
COMPACT_LOCK_STALE_SECONDS = 120.0

#: Minimum age before GC removes orphaned staging/incomplete segment files (FS clock).
ORPHAN_FILE_AGE_SECONDS = 3600.0

#: Rows streamed per batch during OOC merge compaction / legacy migration.
STREAM_BATCH_ROWS = 2048

#: Maximum distinct versions cached in RAM per segment/builder (~500 KiB ceiling).
#: Above this threshold, SQLite JOIN / indexed lookups are used (0 extra RAM).
_MAX_RAM_VERSIONS = 4096

#: Fast over-fetch ceiling before switching to O(1)-RAM chunk-masked shadowing scan.
_FAST_OVERFETCH_CAP = 4096

#: Fixed row sub-window inside ``_shadow_chunk_mask`` so Python heap stays <= ~2 MiB
#: even when ``VectorStore.chunk_rows`` reaches 1M rows for low-dim int8 stores.
_SHADOW_SUB_CHUNK = 8192

_OOC_SEGMENT_SCHEMA = (
    "CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE versions (vid INTEGER PRIMARY KEY, ver TEXT NOT NULL UNIQUE);"
    "CREATE TABLE entries (row INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE, meta TEXT NOT NULL, vid INTEGER NOT NULL DEFAULT 0);"
    "CREATE TABLE tombstones (uid TEXT PRIMARY KEY, vid INTEGER NOT NULL, born_fs REAL);"
)


def _stream_batch_rows(dim: Optional[int], dtype_name: str) -> int:
    """Return a streaming row batch size bounded by both ``STREAM_BATCH_ROWS`` and ``CHUNK_BYTES``."""
    width = max(1, int(dim) if dim else 1)
    row_bytes = max(1, width * DTYPES[dtype_name].itemsize)
    # Factor 2 accounts for raw + decoded/copy working buffers in high-dim batches.
    return max(1, min(STREAM_BATCH_ROWS, CHUNK_BYTES // (row_bytes * 2)))


def _is_tmpfs_path(path: str) -> bool:
    """Return True on Linux if ``path`` resides on a RAM-backed ``tmpfs``/``ramfs`` mount."""
    if os.name != "posix" or not os.path.exists("/proc/self/mountinfo"):
        return False
    try:
        real = os.path.realpath(path)
        best_len = -1
        best_fstype = ""
        with open("/proc/self/mountinfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                sep = line.find(" - ")
                if sep < 0:
                    continue
                left = line[:sep].split()
                right = line[sep + 3 :].split()
                if len(left) < 5 or not right:
                    continue
                mp = left[4].replace("\\040", " ").replace("\\011", "\t")
                if real == mp or (mp == "/" and real.startswith("/")) or real.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > best_len:
                        best_len = len(mp)
                        best_fstype = right[0].lower()
        return best_fstype in ("tmpfs", "ramfs")
    except OSError:
        return False


def _choose_sqlite_build_dir(staging_dir: str) -> Tuple[str, bool]:
    """Pick a disk-backed build directory for ``_OocSegmentBuilder`` SQLite files.

    Avoids OOMKilling pods when ``/tmp`` is RAM-backed ``tmpfs`` in OpenShift/K8s.
    Returns ``(build_dir, on_shared_staging)``.
    """
    override = os.environ.get("MINIVECTORDB_TMPDIR")
    if override:
        os.makedirs(override, exist_ok=True)
        return tempfile.mkdtemp(prefix="mvdb-oocbuild-", dir=override), False
    default_tmp = tempfile.gettempdir()
    if not _is_tmpfs_path(default_tmp):
        return tempfile.mkdtemp(prefix="mvdb-oocbuild-"), False
    if os.path.isdir("/var/tmp") and os.access("/var/tmp", os.W_OK) and not _is_tmpfs_path("/var/tmp"):
        return tempfile.mkdtemp(prefix="mvdb-oocbuild-", dir="/var/tmp"), False
    os.makedirs(staging_dir, exist_ok=True)
    return tempfile.mkdtemp(prefix=".oocbuild-", dir=staging_dir), True


def _sqlite_private_uri(path: str, *, no_lock: bool = False) -> str:
    abs_path = os.path.abspath(path).replace("\\", "/")
    if not abs_path.startswith("/"):
        abs_path = "/" + abs_path
    escaped = _url_quote(abs_path, safe="/:")
    return f"file:{escaped}?vfs=unix-none" if (no_lock and os.name == "posix") else f"file:{escaped}"


@dataclass
class _DirLockHandle:
    lock_dir: str
    token: str
    stale_seconds: float
    last_heartbeat: float


# -- low-level crash-safe filesystem primitives ----------------------------

def _is_readonly_oserror(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EROFS)


def _fsync_dir(path: str) -> None:
    """Flush directory entry metadata (POSIX); harmless no-op where unsupported."""
    flags = getattr(os, "O_DIRECTORY", None)
    if flags is None:
        return
    try:
        fd = os.open(path, os.O_RDONLY | flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(staging_dir: str, final_path: str, payload: bytes) -> None:
    """Write ``payload`` to staging, ``fsync``, and publish via atomic ``os.replace``."""
    os.makedirs(staging_dir, exist_ok=True)
    tmp_path = os.path.join(staging_dir, f".{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, final_path)
        _fsync_dir(os.path.dirname(final_path) or ".")
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _copy_file_atomic(src_path: str, staging_dir: str, final_path: str) -> None:
    """Stream-copy ``src_path`` in 4 MiB chunks to staging, ``fsync``, and ``os.replace``."""
    os.makedirs(staging_dir, exist_ok=True)
    tmp_path = os.path.join(staging_dir, f".{uuid.uuid4().hex}.tmp")
    try:
        with open(src_path, "rb") as src, open(tmp_path, "wb") as dst:
            while True:
                buf = src.read(4 << 20)
                if not buf:
                    break
                dst.write(buf)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, final_path)
        _fsync_dir(os.path.dirname(final_path) or ".")
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _create_exclusive_atomic(staging_dir: str, final_path: str, payload: bytes) -> bool:
    """Atomically publish ``payload`` ONLY if ``final_path`` does not exist.

    Writes full bytes to staging + ``fsync`` first, then publishes via
    ``os.link(tmp, final_path)`` so a 0-byte file can NEVER be observed even
    under concurrent opens or ``SIGKILL``. Falls back to ``os.replace`` if the
    filesystem does not support hard links.
    """
    os.makedirs(staging_dir, exist_ok=True)
    tmp_path = os.path.join(staging_dir, f".{uuid.uuid4().hex}.excl.tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp_path, final_path)
            _fsync_dir(os.path.dirname(final_path) or ".")
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            # Filesystems without hardlink support (e.g. some FUSE/CIFS/FAT):
            # serialize check-and-replace via an atomic mkdir guard to prevent TOCTOU overwrites.
            if exc.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL):
                init_lock = f"{final_path}.init.lock"
                deadline = time.monotonic() + 10.0
                acquired = False
                while True:
                    if os.path.exists(final_path):
                        return False
                    try:
                        os.mkdir(init_lock)
                        acquired = True
                        break
                    except FileExistsError:
                        try:
                            if time.time() - os.stat(init_lock).st_mtime >= 30.0:
                                os.rmdir(init_lock)
                                continue
                        except OSError:
                            pass
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.02)
                    except OSError:
                        break
                try:
                    if os.path.exists(final_path):
                        return False
                    os.replace(tmp_path, final_path)
                    _fsync_dir(os.path.dirname(final_path) or ".")
                    return True
                finally:
                    if acquired:
                        try:
                            os.rmdir(init_lock)
                        except OSError:
                            pass
            raise
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _encode_vectors(vectors: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "int8":
        return np.clip(np.rint(vectors * INT8_SCALE), -127, 127).astype(np.int8)
    return np.ascontiguousarray(vectors, dtype=DTYPES[dtype_name])


def _decode_vectors(raw: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "float32":
        return raw
    out = raw.astype(np.float32)
    if dtype_name == "int8":
        out /= INT8_SCALE
    return out


def _ver_ts_ns(ver: str) -> int:
    try:
        return int(ver.split("_", 1)[0])
    except (ValueError, IndexError):
        return 0


def _tier_bucket(item_count: int) -> int:
    if item_count <= MICRO_MAX_ROWS:
        return 0
    if item_count <= 16_384:
        return 1
    if item_count <= 262_144:
        return 2
    return 3 + max(0, int(math.log(max(1, item_count // 262_144), 8)))


def _read_manifest_and_payload(name: str, full_path: str) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Read a ``.sseg`` in ONE ``open()`` returning ``(header, vec_bytes)`` or a ``.seg`` returning ``(header, None)``."""
    with open(full_path, "rb") as f:
        data = f.read()
    if name.endswith(".sseg"):
        if len(data) < MICRO_HEADER_STRUCT.size:
            raise ValueError(f"Truncated micro-segment header in {full_path}")
        magic, hlen = MICRO_HEADER_STRUCT.unpack_from(data, 0)
        if magic != MICRO_MAGIC:
            raise ValueError(f"Invalid micro-segment magic in {full_path}")
        header_end = MICRO_HEADER_STRUCT.size + hlen
        if header_end > len(data):
            raise ValueError(f"Truncated micro-segment JSON header in {full_path}")
        return json.loads(data[MICRO_HEADER_STRUCT.size : header_end].decode("utf-8")), data[header_end:]
    return json.loads(data.decode("utf-8")), None


def _read_manifest_header(name: str, full_path: str) -> Dict[str, Any]:
    """Read ONLY the small JSON header of a ``.sseg`` or ``.seg`` file (no SQLite/vec open)."""
    if name.endswith(".sseg"):
        with open(full_path, "rb") as f:
            prefix = f.read(MICRO_HEADER_STRUCT.size)
            if len(prefix) < MICRO_HEADER_STRUCT.size:
                raise ValueError(f"Truncated micro-segment header in {full_path}")
            magic, hlen = MICRO_HEADER_STRUCT.unpack(prefix)
            if magic != MICRO_MAGIC:
                raise ValueError(f"Invalid micro-segment magic in {full_path}")
            raw_hdr = f.read(hlen)
            if len(raw_hdr) != hlen:
                raise ValueError(f"Truncated micro-segment JSON header in {full_path}")
            return json.loads(raw_hdr.decode("utf-8"))
    with open(full_path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


# -- immutable segment readers (ref-counted so GC never closes active FDs) --

class _Segment:
    """Base class for a ref-counted, immutable on-disk segment."""

    def __init__(
        self,
        seg_id: str,
        manifest_path: str,
        kind: str,
        dtype_name: str,
        dimension: Optional[int],
        min_ver: str,
        max_ver: str,
        row_count: int,
        tombstone_count: int,
        replaces: Tuple[str, ...],
        mtime: float,
        tomb_min_born_fs: Optional[float] = None,
        may_shadow: bool = False,
    ) -> None:
        self.seg_id = seg_id
        self.manifest_path = manifest_path
        self.kind = kind
        self.dtype_name = dtype_name
        self.dimension = dimension
        self.min_ver = min_ver
        self.max_ver = max_ver
        self.row_count = int(row_count)
        self.tombstone_count = int(tombstone_count)
        self.replaces = replaces
        self.mtime = float(mtime)
        self.tomb_min_born_fs: Optional[float] = (
            float(tomb_min_born_fs)
            if tomb_min_born_fs is not None
            else (float(mtime) if int(tombstone_count) > 0 else None)
        )
        self.may_shadow = bool(may_shadow)
        self._lock = threading.Lock()
        self._refs = 1  # owned by SegmentStorage._seg_cache
        self._closed = False

    @property
    def item_count(self) -> int:
        return self.row_count + self.tombstone_count

    @property
    def order_key(self) -> Tuple[str, str]:
        return (self.max_ver, self.seg_id)

    def acquire(self) -> bool:
        with self._lock:
            if self._refs <= 0 or self._closed:
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        close_now = False
        with self._lock:
            if self._refs <= 0:
                return
            self._refs -= 1
            if self._refs == 0 and not self._closed:
                self._closed = True
                close_now = True
        if close_now:
            self._close_resources()

    def _close_resources(self) -> None:
        pass

    def _discard_after_fork(self) -> None:
        """Drop inherited resources in a forked child without locking or joining thread pools."""
        self._closed = True
        self._refs = 0

    def lookup_uid(self, uid_enc: str) -> Optional[Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        raise NotImplementedError

    def lookup_batch(
        self, uid_encs: Sequence[str]
    ) -> Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        raise NotImplementedError

    def versions_for_uids(self, uid_encs: Sequence[str]) -> Dict[str, Tuple[str, bool]]:
        raise NotImplementedError

    def read_vector_by_row(self, row: int) -> np.ndarray:
        raise NotImplementedError

    def read_raw_rows(self, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def search(
        self,
        query: np.ndarray,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        k: int,
        exclude_uids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        raise NotImplementedError

    def iter_records_by_uid(
        self,
        page_size: int = 2000,
        *,
        start_after: Optional[str] = None,
        include_meta: bool = True,
    ) -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], Optional[float]]]:
        raise NotImplementedError


class _MicroSegment(_Segment):
    """Single-file compact segment (<= 256 live rows) loaded completely in RAM."""

    def __init__(
        self,
        path: str,
        mtime: float,
        *,
        header: Optional[Dict[str, Any]] = None,
        vec_bytes: Optional[bytes] = None,
    ) -> None:
        if header is None or vec_bytes is None:
            with open(path, "rb") as f:
                data = f.read()
            if len(data) < MICRO_HEADER_STRUCT.size:
                raise ValueError(f"Truncated micro-segment header in {path}")
            magic, header_len = MICRO_HEADER_STRUCT.unpack_from(data, 0)
            if magic != MICRO_MAGIC:
                raise ValueError(f"Invalid micro-segment magic in {path}")
            header_end = MICRO_HEADER_STRUCT.size + header_len
            if header_end > len(data):
                raise ValueError(f"Truncated micro-segment JSON header in {path}")
            header = json.loads(data[MICRO_HEADER_STRUCT.size : header_end].decode("utf-8"))
            vec_bytes = data[header_end:]

        dtype_name = header["dtype"]
        dim = header.get("dimension")
        row_count = int(header["row_count"])
        tombstone_count = int(header["tombstone_count"])

        if row_count > 0:
            if dim is None or int(dim) <= 0:
                raise ValueError(f"Micro-segment {path} has rows without valid dimension")
            dim = int(dim)
            expected_bytes = row_count * dim * DTYPES[dtype_name].itemsize
            if len(vec_bytes) != expected_bytes:
                raise ValueError(
                    f"Micro-segment {path} vector payload mismatch: got {len(vec_bytes)}, expected {expected_bytes}"
                )
            raw_vecs = np.frombuffer(vec_bytes, dtype=DTYPES[dtype_name]).reshape(row_count, dim).copy()
        else:
            dim = int(dim) if dim is not None else None
            raw_vecs = np.zeros((0, dim or 0), dtype=DTYPES[dtype_name])

        raw_tombs: List[Tuple[str, str, float]] = []
        min_born: Optional[float] = (
            float(header["tomb_min_born_fs"]) if header.get("tomb_min_born_fs") is not None else None
        )
        for t in header.get("tombstones", ()):
            bf = float(t[2]) if (len(t) >= 3 and t[2] is not None) else float(mtime)
            raw_tombs.append((t[0], t[1], bf))
            if min_born is None or bf < min_born:
                min_born = bf

        super().__init__(
            seg_id=header["seg_id"],
            manifest_path=path,
            kind="micro",
            dtype_name=dtype_name,
            dimension=dim,
            min_ver=header["min_ver"],
            max_ver=header["max_ver"],
            row_count=row_count,
            tombstone_count=tombstone_count,
            replaces=tuple(header.get("replaces", ())),
            mtime=mtime,
            tomb_min_born_fs=min_born,
            may_shadow=bool(header.get("may_shadow", False)),
        )
        self._raw_vecs = raw_vecs
        self._f32_vecs = (
            _decode_vectors(raw_vecs, dtype_name)
            if row_count > 0
            else np.zeros((0, dim or 0), dtype=np.float32)
        )
        self._entries: List[Tuple[str, Dict[str, Any], str]] = [
            (e[0], e[1], e[2]) for e in header.get("entries", ())
        ]
        self._tombstones: List[Tuple[str, str, float]] = raw_tombs
        by_uid: Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]] = {}
        by_uid_born: Dict[str, Optional[float]] = {}
        for row_idx, (uid_enc, meta, ver) in enumerate(self._entries):
            prev = by_uid.get(uid_enc)
            if prev is None or ver >= prev[0]:
                by_uid[uid_enc] = (ver, True, row_idx, meta)
                by_uid_born.pop(uid_enc, None)
        for uid_enc, ver, born_fs in self._tombstones:
            prev = by_uid.get(uid_enc)
            if prev is None or ver >= prev[0]:
                by_uid[uid_enc] = (ver, False, None, None)
                by_uid_born[uid_enc] = born_fs
        self._by_uid = by_uid
        self._by_uid_born = by_uid_born
        self._sorted_uids: List[str] = sorted(by_uid)

    def lookup_uid(self, uid_enc: str) -> Optional[Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        return self._by_uid.get(uid_enc)

    def lookup_batch(
        self, uid_encs: Sequence[str]
    ) -> Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        out: Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]] = {}
        by_uid = self._by_uid
        for u in uid_encs:
            rec = by_uid.get(u)
            if rec is not None:
                out[u] = rec
        return out

    def versions_for_uids(self, uid_encs: Sequence[str]) -> Dict[str, Tuple[str, bool]]:
        out: Dict[str, Tuple[str, bool]] = {}
        by_uid = self._by_uid
        for u in uid_encs:
            rec = by_uid.get(u)
            if rec is not None:
                out[u] = (rec[0], rec[1])
        return out

    def read_vector_by_row(self, row: int) -> np.ndarray:
        v = self._f32_vecs[row : row + 1]
        return (v.copy() if self.dtype_name == "float32" else normalize(v, copy=True))[0]

    def read_raw_rows(self, rows: np.ndarray) -> np.ndarray:
        if rows.size == 0:
            return np.zeros((0, self.dimension or 0), dtype=DTYPES[self.dtype_name])
        return self._raw_vecs[rows]

    def search(
        self,
        query: np.ndarray,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        k: int,
        exclude_uids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        if self.row_count == 0 or k <= 0:
            return []
        has_filter = bool(
            _as_clauses(metadata_filter) or _as_clauses(exclude_filter) or _as_clauses(or_filters)
        )
        matched_rows: List[int] = []
        for idx, (uid_enc, meta, _) in enumerate(self._entries):
            if exclude_uids and uid_enc in exclude_uids:
                continue
            if has_filter and not matches_filter(meta, metadata_filter, exclude_filter, or_filters):
                continue
            matched_rows.append(idx)
        if not matched_rows:
            return []

        idx_arr = np.asarray(matched_rows, dtype=np.int64)
        sub = self._f32_vecs[idx_arr]
        if self.dtype_name != "float32":
            sub = normalize(sub, copy=True)
        scores = sub @ query
        order = np.argsort(-scores, kind="stable")[:k]
        out: List[Tuple[str, float, Dict[str, Any], str]] = []
        for pos in order:
            row_idx = int(idx_arr[pos])
            uid_enc, meta, ver = self._entries[row_idx]
            # Deep copy so callers mutating returned metadata never corrupt cached segment dicts!
            out.append((uid_enc, float(scores[pos]), copy.deepcopy(meta), ver))
        return out

    def iter_records_by_uid(
        self,
        page_size: int = 2000,
        *,
        start_after: Optional[str] = None,
        include_meta: bool = True,
    ) -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], Optional[float]]]:
        import bisect

        uids = self._sorted_uids
        idx = bisect.bisect_right(uids, start_after) if start_after is not None else 0
        by_uid = self._by_uid
        by_born = self._by_uid_born
        for uid_enc in uids[idx:]:
            ver, is_live, row_idx, meta = by_uid[uid_enc]
            meta_json = encode(meta) if (is_live and include_meta) else None
            born_fs = None if is_live else by_born.get(uid_enc, self.mtime)
            yield uid_enc, ver, is_live, meta_json, row_idx, born_fs


class _OocSegment(_Segment):
    """Disk-resident OOC segment backed by read-only VectorStore + immutable SQLite v2."""

    def __init__(
        self,
        manifest_path: str,
        mtime: float,
        scan_threads: int,
        header: Optional[Dict[str, Any]] = None,
        *,
        scan_pool_provider: Optional[Callable[[], ThreadPoolExecutor]] = None,
        shared_pool_tls: Optional[threading.local] = None,
    ) -> None:
        if header is None:
            with open(manifest_path, "rb") as f:
                header = json.loads(f.read().decode("utf-8"))
        if header.get("format") != "ooc_v1":
            raise ValueError(f"Unsupported OOC segment format in {manifest_path}: {header.get('format')!r}")

        seg_dir = os.path.dirname(manifest_path)
        dtype_name = header["dtype"]
        dim = int(header["dimension"]) if header.get("dimension") is not None else None
        row_count = int(header["row_count"])
        tombstone_count = int(header["tombstone_count"])
        vec_file = header.get("vec_file")
        meta_file = header["meta_file"]
        vec_path = os.path.join(seg_dir, vec_file) if vec_file else None
        meta_path = os.path.join(seg_dir, meta_file)

        super().__init__(
            seg_id=header["seg_id"],
            manifest_path=manifest_path,
            kind="ooc",
            dtype_name=dtype_name,
            dimension=dim,
            min_ver=header["min_ver"],
            max_ver=header["max_ver"],
            row_count=row_count,
            tombstone_count=tombstone_count,
            replaces=tuple(header.get("replaces", ())),
            mtime=mtime,
            tomb_min_born_fs=header.get("tomb_min_born_fs"),
            may_shadow=bool(header.get("may_shadow", False)),
        )
        self.vec_path = vec_path
        self.meta_path = meta_path
        self.meta_store = MetadataStore(meta_path, immutable=True)
        self.vector_store: Optional[VectorStore] = None
        self._has_born_fs = False
        try:
            if row_count > 0 and vec_path is not None and dim is not None:
                self.vector_store = VectorStore(
                    vec_path,
                    dim,
                    dtype_name,
                    scan_threads=scan_threads,
                    read_only=True,
                    scan_pool_provider=scan_pool_provider,
                    shared_pool_tls=shared_pool_tls,
                )
            # Load version dictionary into RAM ONLY if bounded (<= _MAX_RAM_VERSIONS);
            # otherwise join against the SQLite `versions` PK table in O(1) RAM!
            with self.meta_store._checkout_read_conn() as c:
                t_cols = {r[1] for r in c.execute("PRAGMA table_info(tombstones)")}
                self._has_born_fs = "born_fs" in t_cols
                v_cnt = c.execute("SELECT COUNT(*) FROM versions").fetchone()[0]
                if v_cnt <= _MAX_RAM_VERSIONS:
                    self._vid_to_ver: Optional[Dict[int, str]] = {
                        int(vid): ver for vid, ver in c.execute("SELECT vid, ver FROM versions").fetchall()
                    }
                else:
                    self._vid_to_ver = None
        except BaseException:
            if self.vector_store is not None:
                try:
                    self.vector_store.close()
                except Exception:  # pragma: no cover
                    pass
                self.vector_store = None
            self.meta_store.close()
            raise

    def _close_resources(self) -> None:
        if self.vector_store is not None:
            try:
                self.vector_store.close()
            except Exception:  # pragma: no cover
                pass
            self.vector_store = None
        try:
            self.meta_store.close()
        except Exception:  # pragma: no cover
            pass

    def _discard_after_fork(self) -> None:
        """Close inherited raw FDs in a forked child without joining inherited ThreadPoolExecutors."""
        self._closed = True
        self._refs = 0
        vs = self.vector_store
        self.vector_store = None
        if vs is not None:
            try:
                vs._closed = True
                vs._scan_pool = None
                vs._tracked_pools.clear()
                vs._drain_read_pool()
                if not vs._handle.closed:
                    vs._handle.close()
                vs._ref_handle = None
                vs._tracked_handles.clear()
                vs._finalizer.detach()
            except Exception:  # pragma: no cover
                pass
        try:
            self.meta_store._closed = True
            self.meta_store._finalizer.detach()
            _close_pool_and_conns(self.meta_store._open_connections, self.meta_store._read_pool)
        except Exception:  # pragma: no cover
            pass

    def lookup_uid(self, uid_enc: str) -> Optional[Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        vid_map = self._vid_to_ver
        with self.meta_store._checkout_read_conn() as c:
            if vid_map is not None:
                row = c.execute("SELECT row, meta, vid FROM entries WHERE uid = ?", (uid_enc,)).fetchone()
                tomb = (
                    c.execute("SELECT vid FROM tombstones WHERE uid = ?", (uid_enc,)).fetchone()
                    if self.tombstone_count > 0
                    else None
                )
            else:
                row = c.execute(
                    "SELECT e.row, e.meta, v.ver FROM entries e JOIN versions v ON e.vid = v.vid WHERE e.uid = ?",
                    (uid_enc,),
                ).fetchone()
                tomb = (
                    c.execute(
                        "SELECT v.ver FROM tombstones t JOIN versions v ON t.vid = v.vid WHERE t.uid = ?",
                        (uid_enc,),
                    ).fetchone()
                    if self.tombstone_count > 0
                    else None
                )
        best: Optional[Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]] = None
        if row is not None:
            ver = vid_map[int(row[2])] if vid_map is not None else str(row[2])
            best = (ver, True, int(row[0]), decode_json(row[1]))
        if tomb is not None:
            t_ver = vid_map[int(tomb[0])] if vid_map is not None else str(tomb[0])
            if best is None or t_ver >= best[0]:
                best = (t_ver, False, None, None)
        return best

    def lookup_batch(
        self, uid_encs: Sequence[str]
    ) -> Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        if not uid_encs:
            return {}
        out: Dict[str, Tuple[str, bool, Optional[int], Optional[Dict[str, Any]]]] = {}
        vid_map = self._vid_to_ver
        uniq = list(dict.fromkeys(uid_encs))
        with self.meta_store._checkout_read_conn() as c:
            for chunk in _chunks(uniq, 512):
                ph = ",".join("?" * len(chunk))
                if self.row_count > 0:
                    if vid_map is not None:
                        q = c.execute(f"SELECT uid, row, meta, vid FROM entries WHERE uid IN ({ph})", chunk)
                        for uid_enc, r, meta_json, vid in q:
                            ver = vid_map[int(vid)]
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, True, int(r), decode_json(meta_json))
                    else:
                        q = c.execute(
                            f"SELECT e.uid, e.row, e.meta, v.ver FROM entries e "
                            f"JOIN versions v ON e.vid = v.vid WHERE e.uid IN ({ph})",
                            chunk,
                        )
                        for uid_enc, r, meta_json, ver in q:
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, True, int(r), decode_json(meta_json))
                if self.tombstone_count > 0:
                    if vid_map is not None:
                        q = c.execute(f"SELECT uid, vid FROM tombstones WHERE uid IN ({ph})", chunk)
                        for uid_enc, vid in q:
                            ver = vid_map[int(vid)]
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, False, None, None)
                    else:
                        q = c.execute(
                            f"SELECT t.uid, v.ver FROM tombstones t "
                            f"JOIN versions v ON t.vid = v.vid WHERE t.uid IN ({ph})",
                            chunk,
                        )
                        for uid_enc, ver in q:
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, False, None, None)
        return out

    def versions_for_uids(self, uid_encs: Sequence[str]) -> Dict[str, Tuple[str, bool]]:
        if not uid_encs:
            return {}
        out: Dict[str, Tuple[str, bool]] = {}
        vid_map = self._vid_to_ver
        uniq = list(dict.fromkeys(uid_encs))
        with self.meta_store._checkout_read_conn() as c:
            for chunk in _chunks(uniq, 512):
                ph = ",".join("?" * len(chunk))
                if self.row_count > 0:
                    if vid_map is not None:
                        for uid_enc, vid in c.execute(
                            f"SELECT uid, vid FROM entries WHERE uid IN ({ph})", chunk
                        ):
                            ver = vid_map[int(vid)]
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, True)
                    else:
                        for uid_enc, ver in c.execute(
                            f"SELECT e.uid, v.ver FROM entries e "
                            f"JOIN versions v ON e.vid = v.vid WHERE e.uid IN ({ph})",
                            chunk,
                        ):
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, True)
                if self.tombstone_count > 0:
                    if vid_map is not None:
                        for uid_enc, vid in c.execute(
                            f"SELECT uid, vid FROM tombstones WHERE uid IN ({ph})", chunk
                        ):
                            ver = vid_map[int(vid)]
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, False)
                    else:
                        for uid_enc, ver in c.execute(
                            f"SELECT t.uid, v.ver FROM tombstones t "
                            f"JOIN versions v ON t.vid = v.vid WHERE t.uid IN ({ph})",
                            chunk,
                        ):
                            prev = out.get(uid_enc)
                            if prev is None or ver >= prev[0]:
                                out[uid_enc] = (ver, False)
        return out

    def read_vector_by_row(self, row: int) -> np.ndarray:
        assert self.vector_store is not None
        raw = self.vector_store.read(np.array([row], dtype=np.int64))
        return (raw if self.dtype_name == "float32" else normalize(raw, copy=False))[0]

    def read_raw_rows(self, rows: np.ndarray) -> np.ndarray:
        if rows.size == 0 or self.vector_store is None:
            return np.zeros((0, self.dimension or 0), dtype=DTYPES[self.dtype_name])
        return self.vector_store.read_raw(rows)

    def _rows_for_uids(self, uid_encs: Sequence[str]) -> np.ndarray:
        if not uid_encs or self.row_count == 0:
            return np.empty(0, dtype=np.int64)
        rows: List[int] = []
        with self.meta_store._checkout_read_conn() as c:
            for chunk in _chunks(list(uid_encs), 512):
                ph = ",".join("?" * len(chunk))
                rows.extend(
                    r[0] for r in c.execute(f"SELECT row FROM entries WHERE uid IN ({ph})", chunk)
                )
        if not rows:
            return np.empty(0, dtype=np.int64)
        arr = np.asarray(rows, dtype=np.int64)
        arr.sort()
        return arr

    def _fetch_row_uid_ver(self, row_list: Sequence[int]) -> Dict[int, Tuple[str, str]]:
        """Lightweight metadata-free fetch of ``(uid_enc, ver)`` for candidate rows."""
        out: Dict[int, Tuple[str, str]] = {}
        vid_map = self._vid_to_ver
        with self.meta_store._checkout_read_conn() as c:
            for chunk in _chunks(list(row_list), 512):
                ph = ",".join("?" * len(chunk))
                if vid_map is not None:
                    for r, uid_enc, vid in c.execute(
                        f"SELECT row, uid, vid FROM entries WHERE row IN ({ph})", chunk
                    ):
                        out[int(r)] = (uid_enc, vid_map[int(vid)])
                else:
                    for r, uid_enc, ver in c.execute(
                        f"SELECT e.row, e.uid, v.ver FROM entries e "
                        f"JOIN versions v ON e.vid = v.vid WHERE e.row IN ({ph})",
                        chunk,
                    ):
                        out[int(r)] = (uid_enc, ver)
        return out

    def _fetch_range_uid_ver(self, start: int, end: int) -> List[Tuple[int, str, str]]:
        """Fetch ``(row, uid_enc, ver)`` for one bounded OOC scan chunk ``[start, end)``."""
        vid_map = self._vid_to_ver
        with self.meta_store._checkout_read_conn() as c:
            if vid_map is not None:
                return [
                    (int(r), u, vid_map[int(vid)])
                    for r, u, vid in c.execute(
                        "SELECT row, uid, vid FROM entries WHERE row >= ? AND row < ?",
                        (start, end),
                    )
                ]
            return [
                (int(r), u, ver)
                for r, u, ver in c.execute(
                    "SELECT e.row, e.uid, v.ver FROM entries e "
                    "JOIN versions v ON e.vid = v.vid WHERE e.row >= ? AND e.row < ?",
                    (start, end),
                )
            ]

    def _materialize_results(
        self, query: np.ndarray, winning_rows: Sequence[int]
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        """Decode exact float32 scores + metadata ONLY for the final un-shadowed winners."""
        if not winning_rows or self.vector_store is None:
            return []
        arr = np.asarray(winning_rows, dtype=np.int64)
        raw = self.vector_store.read(arr)
        scores = (raw if self.dtype_name == "float32" else normalize(raw, copy=False)) @ query
        fetched: Dict[int, Tuple[str, Dict[str, Any], str]] = {}
        vid_map = self._vid_to_ver
        with self.meta_store._checkout_read_conn() as c:
            for chunk in _chunks(list(winning_rows), 512):
                ph = ",".join("?" * len(chunk))
                if vid_map is not None:
                    for r, uid_enc, meta_json, vid in c.execute(
                        f"SELECT row, uid, meta, vid FROM entries WHERE row IN ({ph})", chunk
                    ):
                        fetched[int(r)] = (uid_enc, decode_json(meta_json), vid_map[int(vid)])
                else:
                    for r, uid_enc, meta_json, ver in c.execute(
                        f"SELECT e.row, e.uid, e.meta, v.ver FROM entries e "
                        f"JOIN versions v ON e.vid = v.vid WHERE e.row IN ({ph})",
                        chunk,
                    ):
                        fetched[int(r)] = (uid_enc, decode_json(meta_json), ver)
        order = np.argsort(-scores, kind="stable")
        out: List[Tuple[str, float, Dict[str, Any], str]] = []
        for pos in order:
            r = int(arr[pos])
            item = fetched.get(r)
            if item is not None:
                uid_enc, meta, ver = item
                out.append((uid_enc, float(scores[pos]), meta, ver))
        return out

    def _plan_search_inputs(
        self,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        ex_rows: np.ndarray,
    ):
        plan = self.meta_store.plan_filter(metadata_filter, exclude_filter, or_filters)
        if plan.mode == "empty":
            return None

        active: Optional[np.ndarray] = None
        candidate_rows: Optional[np.ndarray] = None
        chunk_mask_fn = None

        if plan.mode == "include":
            candidate_rows = plan.rows
            if candidate_rows is not None and ex_rows.size:
                candidate_rows = np.setdiff1d(candidate_rows, ex_rows, assume_unique=True)
                if candidate_rows.size == 0:
                    return None
        elif plan.mode == "exclude":
            combined_ex = plan.rows if plan.rows is not None else np.empty(0, dtype=np.int64)
            if ex_rows.size:
                combined_ex = np.union1d(combined_ex, ex_rows) if combined_ex.size else ex_rows
            if combined_ex.size:
                if self.row_count <= 2_000_000:
                    mask = np.ones(self.row_count, dtype=bool)
                    mask[combined_ex[combined_ex < self.row_count]] = False
                    active = mask
                else:
                    ex_arr = combined_ex

                    def _ex_mask(start: int, end: int) -> Optional[np.ndarray]:
                        lo = int(np.searchsorted(ex_arr, start, side="left"))
                        hi = int(np.searchsorted(ex_arr, end, side="left"))
                        if hi <= lo:
                            return None
                        m = np.ones(end - start, dtype=bool)
                        m[ex_arr[lo:hi] - start] = False
                        return m

                    chunk_mask_fn = _ex_mask
        elif plan.mode == "chunked":
            filt_fn = plan.chunk_mask
            if ex_rows.size:
                ex_arr = ex_rows

                def _comb_mask(start: int, end: int) -> np.ndarray:
                    m = filt_fn(start, end)
                    lo = int(np.searchsorted(ex_arr, start, side="left"))
                    hi = int(np.searchsorted(ex_arr, end, side="left"))
                    if hi > lo:
                        m[ex_arr[lo:hi] - start] = False
                    return m

                chunk_mask_fn = _comb_mask
            else:
                chunk_mask_fn = filt_fn
        else:  # plan.mode == "all"
            if ex_rows.size:
                if self.row_count <= 2_000_000:
                    mask = np.ones(self.row_count, dtype=bool)
                    mask[ex_rows[ex_rows < self.row_count]] = False
                    active = mask
                else:
                    ex_arr = ex_rows

                    def _ex_only(start: int, end: int) -> Optional[np.ndarray]:
                        lo = int(np.searchsorted(ex_arr, start, side="left"))
                        hi = int(np.searchsorted(ex_arr, end, side="left"))
                        if hi <= lo:
                            return None
                        m = np.ones(end - start, dtype=bool)
                        m[ex_arr[lo:hi] - start] = False
                        return m

                    chunk_mask_fn = _ex_only

        return active, candidate_rows, chunk_mask_fn

    def search(
        self,
        query: np.ndarray,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        k: int,
        exclude_uids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        if self.row_count == 0 or self.vector_store is None or k <= 0:
            return []
        ex_rows = self._rows_for_uids(list(exclude_uids)) if exclude_uids else np.empty(0, dtype=np.int64)
        inputs = self._plan_search_inputs(metadata_filter, exclude_filter, or_filters, ex_rows)
        if inputs is None:
            return []
        active, candidate_rows, chunk_mask_fn = inputs
        scanned_rows, _ = self.vector_store.search(
            query,
            k=k,
            n_rows=self.row_count,
            active=active,
            candidate_rows=candidate_rows,
            chunk_mask_fn=chunk_mask_fn,
        )
        if scanned_rows.size == 0:
            return []
        return self._materialize_results(query, scanned_rows.tolist())

    def search_unshadowed(
        self,
        query: np.ndarray,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        k: int,
        newer: Sequence[_Segment],
        *,
        micro_overlay: Optional[Dict[str, Tuple[str, str]]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        """Return up to ``k`` un-shadowed top results in strictly bounded O(1) RAM.

        Tries fast metadata-free over-fetch first (never decoding metadata for
        shadowed rows!). Under heavy shadowing (e.g. >90% updated/deleted in a
        500k-row segment, or large ``k``), automatically switches to a single
        streaming O(1)-RAM chunk-masked scan that masks shadowed rows per chunk.
        """
        if self.row_count == 0 or self.vector_store is None or k <= 0:
            return []
        if not newer and not micro_overlay:
            return self.search(query, metadata_filter, exclude_filter, or_filters, k)

        inputs = self._plan_search_inputs(
            metadata_filter, exclude_filter, or_filters, np.empty(0, dtype=np.int64)
        )
        if inputs is None:
            return []
        active, candidate_rows, chunk_mask_fn = inputs

        def _newer_best_for(uids: Sequence[str]) -> Dict[str, Tuple[str, str]]:
            nb: Dict[str, Tuple[str, str]] = {}
            if micro_overlay:
                m_get = micro_overlay.get
                for u in uids:
                    m_rec = m_get(u)
                    if m_rec is not None:
                        nb[u] = m_rec
            for o in newer:
                for u, (o_ver, _) in o.versions_for_uids(uids).items():
                    prev = nb.get(u)
                    if prev is None or (o_ver, o.seg_id) > prev:
                        nb[u] = (o_ver, o.seg_id)
            return nb

        def _filter_unshadowed(row_ids: Sequence[int]) -> Tuple[List[int], int]:
            info = self._fetch_row_uid_ver(row_ids)
            if not info:
                return [], 0
            cand_uids = [info[r][0] for r in row_ids if r in info]
            newer_best = _newer_best_for(cand_uids)
            kept: List[int] = []
            dropped = 0
            for r in row_ids:
                item = info.get(r)
                if item is None:
                    continue
                u, v = item
                nb = newer_best.get(u)
                if nb is not None and nb > (v, self.seg_id):
                    dropped += 1
                else:
                    kept.append(r)
            return kept, dropped

        # Fast path: metadata-free over-fetch when k is moderate (<= _FAST_OVERFETCH_CAP // 2)
        if k <= _FAST_OVERFETCH_CAP // 2:
            for k_try in (min(self.row_count, max(k, min(k * 2, k + 32))), min(self.row_count, _FAST_OVERFETCH_CAP)):
                scanned_rows, _ = self.vector_store.search(
                    query,
                    k=k_try,
                    n_rows=self.row_count,
                    active=active,
                    candidate_rows=candidate_rows,
                    chunk_mask_fn=chunk_mask_fn,
                )
                if scanned_rows.size == 0:
                    return []
                kept, dropped = _filter_unshadowed(scanned_rows.tolist())
                if len(kept) >= k or scanned_rows.size < k_try or k_try >= self.row_count:
                    return self._materialize_results(query, kept[:k])
                if dropped == 0:
                    return self._materialize_results(query, kept[:k])
                if k_try >= _FAST_OVERFETCH_CAP:
                    break

        # Exact O(1)-RAM streaming chunk-masked fallback: evaluates shadowing per chunk
        # so even 99% shadowed multi-million-row segments return the exact true top-k!
        def _shadow_chunk_mask(start: int, end: int) -> Optional[np.ndarray]:
            base_mask: Optional[np.ndarray] = None
            if chunk_mask_fn is not None:
                base_mask = chunk_mask_fn(start, end)
                if base_mask is not None and not base_mask.any():
                    return base_mask
            if active is not None:
                a_slice = active[start:end]
                base_mask = a_slice.copy() if base_mask is None else (base_mask & a_slice)
                if not base_mask.any():
                    return base_mask

            if candidate_rows is not None:
                lo = int(np.searchsorted(candidate_rows, start, side="left"))
                hi = int(np.searchsorted(candidate_rows, end, side="left"))
                if hi <= lo:
                    return np.zeros(end - start, dtype=bool)
                c_slice = candidate_rows[lo:hi]
                if base_mask is not None:
                    c_slice = c_slice[base_mask[c_slice - start]]
                    if c_slice.size == 0:
                        return np.zeros(end - start, dtype=bool)
                m = np.zeros(end - start, dtype=bool)
                for sub_i in range(0, c_slice.size, _SHADOW_SUB_CHUNK):
                    sub_rows = c_slice[sub_i : sub_i + _SHADOW_SUB_CHUNK]
                    row_info = self._fetch_row_uid_ver(sub_rows.tolist())
                    if not row_info:
                        continue
                    uids = [u for u, _ in row_info.values()]
                    newer_best = _newer_best_for(uids)
                    for r, (u, v) in row_info.items():
                        nb = newer_best.get(u)
                        if nb is None or nb <= (v, self.seg_id):
                            m[r - start] = True
                return m

            # Sub-chunk [start, end) in fixed _SHADOW_SUB_CHUNK (8192) windows so Python
            # heap stays strictly <= ~2 MiB even when VectorStore.chunk_rows is 1M rows!
            m = np.ones(end - start, dtype=bool) if base_mask is None else base_mask.copy()
            for win_start in range(start, end, _SHADOW_SUB_CHUNK):
                win_end = min(end, win_start + _SHADOW_SUB_CHUNK)
                if base_mask is not None and not base_mask[win_start - start : win_end - start].any():
                    continue
                triples = self._fetch_range_uid_ver(win_start, win_end)
                if base_mask is not None:
                    triples = [(r, u, v) for r, u, v in triples if base_mask[r - start]]
                if not triples:
                    continue
                uids = [u for _, u, _ in triples]
                newer_best = _newer_best_for(uids)
                for r, u, v in triples:
                    nb = newer_best.get(u)
                    if nb is not None and nb > (v, self.seg_id):
                        m[r - start] = False
            return m

        scanned_rows, _ = self.vector_store.search(
            query,
            k=k,
            n_rows=self.row_count,
            active=None,
            candidate_rows=None,
            chunk_mask_fn=_shadow_chunk_mask,
        )
        if scanned_rows.size == 0:
            return []
        return self._materialize_results(query, scanned_rows.tolist())

    def iter_records_by_uid(
        self,
        page_size: int = 2000,
        *,
        start_after: Optional[str] = None,
        include_meta: bool = True,
    ) -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], Optional[float]]]:
        """O(1)-RAM streaming merge of entries and tombstones strictly ordered by ``uid_enc ASC``."""
        vid_map = self._vid_to_ver
        has_born = self._has_born_fs
        fallback_mtime = self.mtime

        def _entry_stream() -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], Optional[float]]]:
            if self.row_count == 0:
                return
            last_uid: Optional[str] = start_after
            cols_vid = "uid, vid, meta, row" if include_meta else "uid, vid, NULL, row"
            cols_join = "e.uid, v.ver, e.meta, e.row" if include_meta else "e.uid, v.ver, NULL, e.row"
            while True:
                with self.meta_store._checkout_read_conn() as c:
                    if vid_map is not None:
                        if last_uid is None:
                            page = c.execute(
                                f"SELECT {cols_vid} FROM entries ORDER BY uid ASC LIMIT ?",
                                (page_size,),
                            ).fetchall()
                        else:
                            page = c.execute(
                                f"SELECT {cols_vid} FROM entries WHERE uid > ? ORDER BY uid ASC LIMIT ?",
                                (last_uid, page_size),
                            ).fetchall()
                    else:
                        if last_uid is None:
                            page = c.execute(
                                f"SELECT {cols_join} FROM entries e "
                                "JOIN versions v ON e.vid = v.vid ORDER BY e.uid ASC LIMIT ?",
                                (page_size,),
                            ).fetchall()
                        else:
                            page = c.execute(
                                f"SELECT {cols_join} FROM entries e "
                                "JOIN versions v ON e.vid = v.vid WHERE e.uid > ? ORDER BY e.uid ASC LIMIT ?",
                                (last_uid, page_size),
                            ).fetchall()
                if not page:
                    return
                for uid_enc, vid_or_ver, meta_json, row_idx in page:
                    ver = vid_map[int(vid_or_ver)] if vid_map is not None else str(vid_or_ver)
                    yield uid_enc, ver, True, meta_json, int(row_idx), None
                last_uid = page[-1][0]

        def _tomb_stream() -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], Optional[float]]]:
            if self.tombstone_count == 0:
                return
            last_uid: Optional[str] = start_after
            born_col = "born_fs" if has_born else "NULL"
            born_col_t = "t.born_fs" if has_born else "NULL"
            while True:
                with self.meta_store._checkout_read_conn() as c:
                    if vid_map is not None:
                        if last_uid is None:
                            page = c.execute(
                                f"SELECT uid, vid, {born_col} FROM tombstones ORDER BY uid ASC LIMIT ?",
                                (page_size,),
                            ).fetchall()
                        else:
                            page = c.execute(
                                f"SELECT uid, vid, {born_col} FROM tombstones WHERE uid > ? ORDER BY uid ASC LIMIT ?",
                                (last_uid, page_size),
                            ).fetchall()
                    else:
                        if last_uid is None:
                            page = c.execute(
                                f"SELECT t.uid, v.ver, {born_col_t} FROM tombstones t "
                                "JOIN versions v ON t.vid = v.vid ORDER BY t.uid ASC LIMIT ?",
                                (page_size,),
                            ).fetchall()
                        else:
                            page = c.execute(
                                f"SELECT t.uid, v.ver, {born_col_t} FROM tombstones t "
                                "JOIN versions v ON t.vid = v.vid WHERE t.uid > ? ORDER BY t.uid ASC LIMIT ?",
                                (last_uid, page_size),
                            ).fetchall()
                if not page:
                    return
                for uid_enc, vid_or_ver, born_val in page:
                    ver = vid_map[int(vid_or_ver)] if vid_map is not None else str(vid_or_ver)
                    bf = float(born_val) if born_val is not None else fallback_mtime
                    yield uid_enc, ver, False, None, None, bf
                last_uid = page[-1][0]

        e_it = _entry_stream()
        t_it = _tomb_stream()
        e_cur = next(e_it, None)
        t_cur = next(t_it, None)
        while e_cur is not None or t_cur is not None:
            if t_cur is None or (e_cur is not None and e_cur[0] < t_cur[0]):
                yield e_cur
                e_cur = next(e_it, None)
            elif e_cur is None or t_cur[0] < e_cur[0]:
                yield t_cur
                t_cur = next(t_it, None)
            else:
                winner = e_cur if e_cur[1] >= t_cur[1] else t_cur
                yield winner
                e_cur = next(e_it, None)
                t_cur = next(t_it, None)


# -- immutable MVCC snapshot of active segments ----------------------------

@dataclass(frozen=True)
class _SegmentSnapshot:
    active: Tuple[_Segment, ...]          # sorted newest max_ver first
    replaced_ids: FrozenSet[str]
    all_seg_ids: FrozenSet[str]
    dimension: Optional[int]
    dtype: str
    total_stored_rows: int
    total_tombstones: int


def _close_segment_cache(cache_ref: Dict[str, _Segment]) -> None:
    for seg in list(cache_ref.values()):
        try:
            seg.release()
        except Exception:  # pragma: no cover
            pass
    cache_ref.clear()


# -- OOC streaming segment builder (strict O(1) RAM) -----------------------

class _OocSegmentBuilder:
    """Builds one immutable OOC segment (``.vec`` + ``.sqlite`` + ``.seg``) in O(1) RAM."""

    def __init__(
        self,
        segments_dir: str,
        staging_dir: str,
        seg_id: str,
        dtype_name: str,
        dimension: Optional[int],
        replaces: Sequence[str] = (),
        *,
        may_shadow: bool = False,
    ) -> None:
        self.segments_dir = segments_dir
        self.staging_dir = staging_dir
        self.seg_id = seg_id
        self.dtype_name = dtype_name
        self.dimension = dimension
        self.replaces = list(replaces)
        self.may_shadow = bool(may_shadow)
        self._local_tmp, on_shared = _choose_sqlite_build_dir(staging_dir)
        self._local_db_path = os.path.join(self._local_tmp, "meta.sqlite")
        self._vec_tmp_path = os.path.join(staging_dir, f".{seg_id}.{uuid.uuid4().hex}.vec.tmp")
        self._vec_store: Optional[VectorStore] = None
        if on_shared and os.name == "posix":
            self._conn = sqlite3.connect(
                _sqlite_private_uri(self._local_db_path, no_lock=True),
                uri=True,
                isolation_level=None,
            )
        else:
            self._conn = sqlite3.connect(self._local_db_path, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode = OFF")
        self._conn.execute("PRAGMA synchronous = OFF")
        # Spill SQLite index sort runs to disk so CREATE INDEX stays strictly O(1) RAM!
        self._conn.execute("PRAGMA temp_store = FILE")
        self._conn.execute("PRAGMA cache_size = -16000")
        for stmt in _OOC_SEGMENT_SCHEMA.strip().split(";"):
            s = stmt.strip()
            if s:
                self._conn.execute(s)
        self._conn.execute(META_INDEX_V2_TABLE.strip().rstrip(";"))

        self._ver_to_vid: Dict[str, int] = {}
        self._next_vid = 0
        self.row_count = 0
        self.tombstone_count = 0
        self.tomb_min_born_fs: Optional[float] = None
        self.min_ver: Optional[str] = None
        self.max_ver: Optional[str] = None

    def _vid_for(self, ver: str) -> int:
        vid = self._ver_to_vid.get(ver)
        if vid is not None:
            return vid
        if self._next_vid >= _MAX_RAM_VERSIONS:
            # Query SQLite UNIQUE(ver) index so builder RAM stays strictly bounded!
            row = self._conn.execute("SELECT vid FROM versions WHERE ver = ?", (ver,)).fetchone()
            if row is not None:
                return int(row[0])
        vid = self._next_vid
        self._next_vid += 1
        self._conn.execute("INSERT INTO versions (vid, ver) VALUES (?, ?)", (vid, ver))
        if len(self._ver_to_vid) < _MAX_RAM_VERSIONS:
            self._ver_to_vid[ver] = vid
        if self.min_ver is None or ver < self.min_ver:
            self.min_ver = ver
        if self.max_ver is None or ver > self.max_ver:
            self.max_ver = ver
        return vid

    def _ensure_vec_store(self) -> VectorStore:
        if self._vec_store is None:
            if self.dimension is None or self.dimension <= 0:
                raise ValueError("Cannot write vectors without a known positive dimension.")
            os.makedirs(self.staging_dir, exist_ok=True)
            self._vec_store = VectorStore(self._vec_tmp_path, self.dimension, self.dtype_name, scan_threads=1)
        return self._vec_store

    def add_live_batch(
        self,
        uid_encs: Sequence[str],
        meta_dicts_or_jsons: Sequence[Any],
        vers: Sequence[str],
        vectors: np.ndarray,
        *,
        is_raw: bool = False,
        metas_are_json: bool = False,
    ) -> None:
        n = len(uid_encs)
        if n == 0:
            return
        start_row = self.row_count
        vs = self._ensure_vec_store()
        if is_raw:
            vs.write_raw(start_row, vectors)
        else:
            vs.write(np.arange(start_row, start_row + n, dtype=np.int64), vectors, normalize_rows=True)

        entry_rows: List[Tuple[int, str, str, int]] = []
        index_pairs: List[Tuple[int, Dict[str, Any]]] = []
        for offset in range(n):
            row = start_row + offset
            vid = self._vid_for(vers[offset])
            m = meta_dicts_or_jsons[offset]
            if metas_are_json:
                meta_json = m
                meta_dict = decode_json(m)
            else:
                meta_json = encode(m)
                meta_dict = decode_json(meta_json)
            entry_rows.append((row, uid_encs[offset], meta_json, vid))
            index_pairs.append((row, meta_dict))

        _multi_insert(self._conn, "INSERT INTO entries (row, uid, meta, vid)", 4, entry_rows)
        idx_rows = _index_rows(index_pairs)
        if idx_rows:
            _multi_insert(
                self._conn,
                "INSERT INTO meta_index (key, kind, value, value_ci, num, row)",
                6,
                idx_rows,
            )
        self.row_count += n

    def add_tombstones(self, items: Sequence[Tuple[Any, ...]]) -> None:
        if not items:
            return
        rows: List[Tuple[str, int, Optional[float]]] = []
        for item in items:
            uid_enc = item[0]
            ver = item[1]
            born_fs: Optional[float] = item[2] if len(item) >= 3 else None
            if born_fs is not None:
                bf = float(born_fs)
                if self.tomb_min_born_fs is None or bf < self.tomb_min_born_fs:
                    self.tomb_min_born_fs = bf
                born_fs = bf
            rows.append((uid_enc, self._vid_for(ver), born_fs))
        _multi_insert(self._conn, "INSERT INTO tombstones (uid, vid, born_fs)", 3, rows)
        self.tombstone_count += len(rows)

    def publish(self, fallback_ver: str) -> str:
        """Finalize indexes, fsync, and publish ``.sqlite``, ``.vec``, and ``.seg`` atomically."""
        min_v = self.min_ver or fallback_ver
        max_v = self.max_ver or fallback_ver
        if self._next_vid == 0:
            self._vid_for(fallback_ver)

        for stmt in META_INDEX_V2_INDEXES.strip().split(";"):
            s = stmt.strip()
            if s and "free_rows" not in s:
                self._conn.execute(s)

        cfg = [
            ("schema_version", encode(SCHEMA_VERSION)),
            ("dtype", encode(self.dtype_name)),
            ("row_bound", encode(self.row_count)),
        ]
        if self.dimension is not None:
            cfg.append(("dimension", encode(self.dimension)))
        _multi_insert(self._conn, "INSERT INTO config (key, value)", 2, cfg)
        self._conn.close()
        self._conn = None  # type: ignore[assignment]

        # Publish .sqlite FIRST (while .vec.tmp stays in staging), then refresh
        # .vec.tmp mtime, publish .vec, and IMMEDIATELY publish .seg (< 1 ms gap)
        # so GC can never mistake an in-progress slow publish for an orphan!
        meta_name = f"{self.seg_id}.sqlite"
        _copy_file_atomic(
            self._local_db_path,
            self.staging_dir,
            os.path.join(self.segments_dir, meta_name),
        )

        vec_name: Optional[str] = None
        if self._vec_store is not None:
            self._vec_store.truncate(self.row_count)
            self._vec_store.sync()
            self._vec_store.close()
            self._vec_store = None
            try:
                os.utime(self._vec_tmp_path, None)
            except OSError:
                pass
            vec_name = f"{self.seg_id}.vec"
            os.replace(self._vec_tmp_path, os.path.join(self.segments_dir, vec_name))

        _fsync_dir(self.segments_dir)

        manifest = {
            "format": "ooc_v1",
            "seg_id": self.seg_id,
            "dtype": self.dtype_name,
            "dimension": self.dimension,
            "min_ver": min_v,
            "max_ver": max_v,
            "row_count": self.row_count,
            "tombstone_count": self.tombstone_count,
            "tomb_min_born_fs": self.tomb_min_born_fs,
            "may_shadow": self.may_shadow,
            "vec_file": vec_name,
            "meta_file": meta_name,
            "replaces": self.replaces,
        }
        seg_path = os.path.join(self.segments_dir, f"{self.seg_id}.seg")
        _atomic_write_bytes(
            self.staging_dir,
            seg_path,
            json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        )
        self.cleanup()
        return seg_path

    def cleanup(self) -> None:
        if self._vec_store is not None:
            try:
                self._vec_store.close()
            except Exception:  # pragma: no cover
                pass
            self._vec_store = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                pass
            self._conn = None  # type: ignore[assignment]
        if os.path.exists(self._vec_tmp_path):
            try:
                os.unlink(self._vec_tmp_path)
            except OSError:
                pass
        shutil.rmtree(self._local_tmp, ignore_errors=True)


# -- main immutable-segment storage engine ---------------------------------

class SegmentStorage:
    """Lock-free, crash-safe, multi-pod immutable-segment backend for ``VectorDatabase``."""

    def __init__(
        self,
        path: str,
        dtype: str = "float32",
        dimension: Optional[int] = None,
        slot_reuse_delay: float = SLOT_REUSE_DELAY_SECONDS,
        auto_compact: float = 0.2,
        scan_threads: Optional[int] = None,
    ) -> None:
        self.path = path
        self.segments_dir = os.path.join(path, SEGMENTS_DIR)
        self.staging_dir = os.path.join(path, STAGING_DIR)
        self.config_path = os.path.join(path, STORAGE_CONFIG_FILE)
        self.dim_config_path = os.path.join(path, DIMENSION_CONFIG_FILE)
        self.slot_reuse_delay = float(slot_reuse_delay)
        self.auto_compact = float(auto_compact)
        self.scan_threads = (
            max(1, int(scan_threads)) if scan_threads is not None else DEFAULT_SCAN_THREADS
        )

        self._pid = os.getpid()
        self._writer_id = uuid.uuid4().hex[:12]
        self._seq = 0
        self._max_seen_ts = 0
        self._clock_lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._compact_lock = threading.Lock()
        self._scan_pool_lock = threading.Lock()
        self._shared_scan_pool: Optional[ThreadPoolExecutor] = None
        self._shared_pool_tls = threading.local()
        self._last_gc_monotonic: float = 0.0
        self._blind_upsert_count: int = 0
        self._closed = False
        self._read_only = False

        self._seg_cache: Dict[str, _Segment] = {}
        self._replaced_cache: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
        self._last_dir_sig: Optional[Tuple[str, ...]] = None
        self._snapshot: Optional[_SegmentSnapshot] = None
        self._finalizer = weakref.finalize(self, _close_segment_cache, self._seg_cache)

        pre_had_segments = os.path.isdir(self.segments_dir)
        pre_had_staging = os.path.isdir(self.staging_dir)
        self._init_dirs_and_probe_writability()

        # Auto-migrate legacy single-file DB if metadata.sqlite3 exists without storage.json
        legacy_meta = os.path.join(path, "metadata.sqlite3")
        if os.path.exists(legacy_meta) and not os.path.exists(self.config_path):
            try:
                self._migrate_legacy_database(dtype, dimension)
            except BaseException:
                # Never leave empty newly-created segments/ behind on failed WAL check!
                if not pre_had_segments:
                    try:
                        if os.path.isdir(self.segments_dir) and not os.listdir(self.segments_dir):
                            os.rmdir(self.segments_dir)
                    except OSError:
                        pass
                if not pre_had_staging:
                    try:
                        if os.path.isdir(self.staging_dir) and not os.listdir(self.staging_dir):
                            os.rmdir(self.staging_dir)
                    except OSError:
                        pass
                raise

        # Load or atomically create storage.json (zero 0-byte window via staging + os.link)
        cfg = self._load_config()
        dim_cfg = self._load_dimension_config()
        if cfg is not None:
            if cfg.get("format") != STORAGE_FORMAT:
                raise RuntimeError(
                    f"{self.path} uses unsupported shared storage format {cfg.get('format')!r}."
                )
            self.dtype = cfg.get("dtype") or dtype
            stored_dim = dim_cfg if dim_cfg is not None else cfg.get("dimension")
            self.dimension: Optional[int] = (
                int(stored_dim)
                if stored_dim is not None
                else (int(dimension) if dimension is not None else None)
            )
            if stored_dim is None and self.dimension is not None and not self._read_only:
                self._persist_dimension(self.dimension)
        else:
            self.dtype = dtype
            self.dimension = int(dimension) if dimension is not None else None
            if not self._read_only:
                payload = json.dumps(
                    {
                        "format": STORAGE_FORMAT,
                        "dtype": self.dtype,
                        "dimension": self.dimension,
                        "shared_storage": True,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                try:
                    created = _create_exclusive_atomic(self.staging_dir, self.config_path, payload)
                    if not created:
                        cfg = self._load_config()
                        if cfg is not None:
                            self.dtype = cfg.get("dtype") or self.dtype
                            if cfg.get("dimension") is not None:
                                self.dimension = int(cfg["dimension"])
                    if self.dimension is not None:
                        self._persist_dimension(self.dimension)
                except OSError as exc:
                    if _is_readonly_oserror(exc):
                        self._read_only = True
                    else:
                        raise

        self._sync()

    def _init_dirs_and_probe_writability(self) -> None:
        """Create directory layout and actively probe writability for ROX mount detection."""
        try:
            os.makedirs(self.segments_dir, exist_ok=True)
            os.makedirs(self.staging_dir, exist_ok=True)
        except OSError as exc:
            if _is_readonly_oserror(exc):
                self._read_only = True
                return
            raise

        # Even when segments/ and _staging/ already exist (e.g. Kubernetes ROX PVC),
        # probe actual writability via a 0-byte temp file in _staging/.
        probe = os.path.join(self.staging_dir, f".ro_probe.{uuid.uuid4().hex}.tmp")
        try:
            with open(probe, "wb"):
                pass
            try:
                os.unlink(probe)
            except OSError:
                pass
        except OSError as exc:
            if _is_readonly_oserror(exc):
                self._read_only = True
            else:
                raise

    # -- filesystem-relative clock (immune to pod vs NFS wall-clock skew) --

    def _fs_now(self) -> Optional[float]:
        """Return the storage server's current mtime clock, or ``None`` if unavailable.

        Fail-closed: callers MUST treat ``None`` conservatively (abort GC, retain
        tombstones, refuse stale-lock stealing) rather than falling back to local
        wall clock, which could be hours ahead of the storage server.
        """
        if self._read_only:
            return None
        probe = os.path.join(self.staging_dir, f".clock.{uuid.uuid4().hex}.tmp")
        try:
            os.makedirs(self.staging_dir, exist_ok=True)
            with open(probe, "wb"):
                pass
            mtime = os.stat(probe).st_mtime
            return float(mtime)
        except OSError as exc:
            if exc.errno == errno.EROFS:
                self._read_only = True
            return None
        finally:
            try:
                os.unlink(probe)
            except OSError:
                pass

    def _get_shared_scan_pool(self) -> ThreadPoolExecutor:
        self._check_fork()
        with self._scan_pool_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed VectorDatabase.")
            if self._shared_scan_pool is None:
                self._shared_scan_pool = ThreadPoolExecutor(max_workers=self.scan_threads)
            return self._shared_scan_pool

    # -- lifecycle & fork safety -------------------------------------------

    def _check_fork(self) -> None:
        if os.getpid() != self._pid:
            with self._sync_lock, self._clock_lock:
                if os.getpid() != self._pid:
                    self._writer_id = uuid.uuid4().hex[:12]
                    self._seq = 0
                    self._compact_lock = threading.Lock()
                    self._scan_pool_lock = threading.Lock()
                    self._shared_scan_pool = None
                    self._shared_pool_tls = threading.local()
                    for seg in list(self._seg_cache.values()):
                        seg._discard_after_fork()
                    self._seg_cache.clear()
                    self._replaced_cache.clear()
                    self._last_dir_sig = None
                    self._snapshot = None
                    self._pid = os.getpid()

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed VectorDatabase.")

    def _require_writable(self) -> None:
        self._ensure_open()
        if self._read_only:
            raise PermissionError(f"{self.path} is opened read-only and cannot be modified.")

    def close(self) -> None:
        is_forked = os.getpid() != self._pid
        with self._write_lock, self._compact_lock, self._sync_lock:
            if self._closed:
                return
            self._closed = True
            pool: Optional[ThreadPoolExecutor] = None
            if is_forked:
                for seg in list(self._seg_cache.values()):
                    seg._discard_after_fork()
                self._seg_cache.clear()
                self._shared_scan_pool = None
            else:
                _close_segment_cache(self._seg_cache)
                with self._scan_pool_lock:
                    pool = self._shared_scan_pool
                    self._shared_scan_pool = None
            self._replaced_cache.clear()
            self._snapshot = None
            self._last_dir_sig = None
            self._finalizer.detach()
        if pool is not None:
            pool.shutdown(wait=True)

    # -- config & HLC clock ------------------------------------------------

    def _load_config(self) -> Optional[Dict[str, Any]]:
        for attempt in range(3):
            try:
                with open(self.config_path, "rb") as f:
                    raw = f.read()
                if not raw:
                    if attempt < 2:
                        time.sleep(0.01)
                        continue
                    raise ValueError(f"Empty/corrupt {self.config_path}")
                return json.loads(raw.decode("utf-8"))
            except FileNotFoundError:
                return None
        return None

    def _load_dimension_config(self) -> Optional[int]:
        try:
            with open(self.dim_config_path, "rb") as f:
                raw = f.read()
            if not raw:
                return None
            data = json.loads(raw.decode("utf-8"))
            dim = data.get("dimension")
            return int(dim) if dim is not None else None
        except (FileNotFoundError, ValueError, KeyError):
            return None

    def _persist_dimension(self, dim: int) -> None:
        """Atomically lock the database dimension once via exclusive ``dimension.json``."""
        existing = self._load_dimension_config()
        if existing is not None:
            if existing != dim:
                raise ValueError(f"Expected {existing}-dimensional embeddings, got {dim}.")
            self.dimension = existing
            return
        cfg = self._load_config()
        if cfg is not None and cfg.get("dimension") is not None:
            stored = int(cfg["dimension"])
            if stored != dim:
                raise ValueError(f"Expected {stored}-dimensional embeddings, got {dim}.")
            self.dimension = stored
            return

        dim_payload = json.dumps({"dimension": int(dim)}, separators=(",", ":")).encode("utf-8")
        try:
            created = _create_exclusive_atomic(self.staging_dir, self.dim_config_path, dim_payload)
        except OSError as exc:
            if _is_readonly_oserror(exc):
                self._read_only = True
                raise PermissionError(f"{self.path} is opened read-only and cannot be modified.") from exc
            raise
        if not created:
            winner = self._load_dimension_config()
            if winner is not None and winner != dim:
                raise ValueError(f"Expected {winner}-dimensional embeddings, got {dim}.")
            self.dimension = winner if winner is not None else int(dim)
            return

        self.dimension = int(dim)
        # Also mirror dimension into storage.json for human/tool readability
        try:
            cfg_payload = json.dumps(
                {
                    "format": STORAGE_FORMAT,
                    "dtype": self.dtype,
                    "dimension": int(dim),
                    "shared_storage": True,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            _atomic_write_bytes(self.staging_dir, self.config_path, cfg_payload)
        except OSError:
            pass  # dimension.json is already authoritative

    def _next_ver(self) -> Tuple[str, str]:
        self._check_fork()
        with self._clock_lock:
            now_ns = time.time_ns()
            ts = max(now_ns, self._max_seen_ts + 1)
            self._max_seen_ts = ts
            self._seq += 1
            seq = self._seq
            wid = self._writer_id
        ver = f"{ts:020d}_{seq:08d}_{wid}"
        return ver, ver

    def _advance_clock(self, ver: str) -> None:
        ts = _ver_ts_ns(ver)
        if ts > self._max_seen_ts:
            with self._clock_lock:
                if ts > self._max_seen_ts:
                    self._max_seen_ts = ts

    # -- legacy single-file DB auto-migration (O(1) RAM, multi-pod safe) ---

    def _acquire_dir_lock(
        self, lock_dir: str, stale_seconds: float, wait_seconds: float = 0.0
    ) -> Optional[_DirLockHandle]:
        """Acquire a token-owned ``mkdir`` lock with double-steal & busy-loop protection."""
        token = f"{self._writer_id}-{uuid.uuid4().hex[:8]}"
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                os.mkdir(lock_dir)
                try:
                    with open(os.path.join(lock_dir, "owner"), "w", encoding="utf-8") as f:
                        f.write(token)
                        f.flush()
                        os.fsync(f.fileno())
                except OSError:
                    try:
                        os.rmdir(lock_dir)
                    except OSError:
                        pass
                    return None
                return _DirLockHandle(
                    lock_dir=lock_dir,
                    token=token,
                    stale_seconds=stale_seconds,
                    last_heartbeat=time.monotonic(),
                )
            except FileExistsError:
                stole = False
                fs_now = self._fs_now()
                if fs_now is not None:
                    try:
                        age = fs_now - os.stat(lock_dir).st_mtime
                    except OSError:
                        age = 0.0
                    if age >= stale_seconds:
                        # Guard stale eviction with a short-lived .steal mutex so two
                        # peers cannot double-steal a brand-new lock by path!
                        steal_dir = lock_dir + ".steal"
                        steal_acquired = False
                        try:
                            os.mkdir(steal_dir)
                            steal_acquired = True
                        except FileExistsError:
                            try:
                                if fs_now - os.stat(steal_dir).st_mtime >= 30.0:
                                    stale_s = os.path.join(self.staging_dir, f".stale_lock.{uuid.uuid4().hex}")
                                    os.replace(steal_dir, stale_s)
                                    shutil.rmtree(stale_s, ignore_errors=True)
                            except OSError:
                                pass
                        except OSError as exc:
                            if exc.errno == errno.EROFS:
                                self._read_only = True
                                return None

                        if steal_acquired:
                            try:
                                # Re-check staleness inside .steal mutex!
                                if fs_now - os.stat(lock_dir).st_mtime >= stale_seconds:
                                    os.makedirs(self.staging_dir, exist_ok=True)
                                    stale_dst = os.path.join(
                                        self.staging_dir, f".stale_lock.{uuid.uuid4().hex}"
                                    )
                                    os.replace(lock_dir, stale_dst)
                                    shutil.rmtree(stale_dst, ignore_errors=True)
                                    stole = True
                            except OSError as exc:
                                if exc.errno == errno.EROFS:
                                    self._read_only = True
                                    return None
                            finally:
                                try:
                                    os.rmdir(steal_dir)
                                except OSError:
                                    pass
                if stole:
                    continue
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.05)
            except OSError as exc:
                if exc.errno == errno.EROFS:
                    self._read_only = True
                    return None
                # On Windows NTFS, concurrent rmdir leaves the directory briefly
                # delete-pending and os.mkdir raises PermissionError (EACCES).
                if os.name == "nt" and isinstance(exc, PermissionError):
                    if time.monotonic() >= deadline:
                        return None
                    time.sleep(0.05)
                    continue
                return None

    def _check_dir_lock_owner(self, handle: Optional[_DirLockHandle]) -> bool:
        if handle is None:
            return False
        try:
            with open(os.path.join(handle.lock_dir, "owner"), "r", encoding="utf-8") as f:
                return f.read().strip() == handle.token
        except OSError:
            return False

    def _heartbeat_dir_lock(self, handle: Optional[_DirLockHandle]) -> bool:
        """Refresh lock mtime periodically during long OOC jobs; return False if lock was lost."""
        if handle is None:
            return True
        now_m = time.monotonic()
        if now_m - handle.last_heartbeat < max(1.0, handle.stale_seconds / 3.0):
            return True
        if not self._check_dir_lock_owner(handle):
            return False
        try:
            os.utime(handle.lock_dir, None)
            handle.last_heartbeat = now_m
            return True
        except OSError:
            return False

    def _release_dir_lock(self, handle: Optional[_DirLockHandle]) -> None:
        if handle is None:
            return
        # Never unlink if our lease is near/past the staleness boundary (prevents TOCTOU
        # unlinking a peer's freshly acquired lock after a long pause/GC stall).
        if time.monotonic() - handle.last_heartbeat >= handle.stale_seconds * 0.5:
            return
        owner_file = os.path.join(handle.lock_dir, "owner")
        try:
            with open(owner_file, "r", encoding="utf-8") as f:
                if f.read().strip() != handle.token:
                    return
        except OSError:
            return
        try:
            os.unlink(owner_file)
        except OSError:
            pass
        try:
            os.rmdir(handle.lock_dir)
        except OSError:
            pass

    def _migrate_legacy_database(self, default_dtype: str, default_dimension: Optional[int]) -> None:
        """Auto-migrate a legacy single-file DB into immutable segments (O(1) RAM, strictly read-only on legacy DB).

        Serializes concurrent migrating pods with ``.migrate.lock``, never
        migrates without holding the lock, never mutates ``metadata.sqlite3``
        in place (safe on NFSv3 ``nolock``), and refuses if an active legacy
        WAL process holds the database open.
        """
        legacy_meta_path = os.path.join(self.path, "metadata.sqlite3")
        legacy_vec_path = os.path.join(self.path, "vectors.bin")
        ro_uri = _sqlite_ro_uri(legacy_meta_path, immutable=False)

        if self._read_only:
            conn = sqlite3.connect(ro_uri, uri=True, timeout=2.0, isolation_level=None)
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0].upper()
                if mode == "WAL":
                    raise RuntimeError(
                        f"{legacy_meta_path} is on shared storage but is open in write-ahead log mode, "
                        "which does not work between machines. Close every process using this "
                        "database, then open it again."
                    )
            finally:
                conn.close()
            raise PermissionError(
                f"{self.path} contains a legacy database on a read-only mount and cannot be migrated."
            )

        mig_lock = os.path.join(self.staging_dir, ".migrate.lock")
        handle: Optional[_DirLockHandle] = None
        deadline = time.monotonic() + 120.0
        while True:
            if os.path.exists(self.config_path):
                return  # Another pod completed migration!
            handle = self._acquire_dir_lock(mig_lock, stale_seconds=120.0, wait_seconds=0.0)
            if handle is not None:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for another pod to finish migrating legacy database at {self.path}."
                )
            time.sleep(0.05)

        try:
            if os.path.exists(self.config_path):
                return  # Completed while we waited

            # 1. Check WAL safety BEFORE migrating (sole migrator now -> zero self-rejection!).
            conn = sqlite3.connect(legacy_meta_path, timeout=2.0, isolation_level=None)
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0].upper()
                if mode == "WAL":
                    try:
                        conn.execute("PRAGMA journal_mode = TRUNCATE")
                    except sqlite3.OperationalError:
                        pass
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0].upper()
                    if mode == "WAL":
                        raise RuntimeError(
                            f"{legacy_meta_path} is on shared storage but is open in write-ahead log mode, "
                            "which does not work between machines. Close every process using this "
                            "database, then open it again."
                        )
            finally:
                conn.close()

            # 2. Stream legacy entries STRICTLY READ-ONLY (zero mutations or v1->v2 index rebuilds!)
            ro_conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0, isolation_level=None)
            legacy_vs: Optional[VectorStore] = None
            try:
                has_cfg = ro_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'config'"
                ).fetchone()
                stored_dtype = default_dtype
                stored_dim: Optional[int] = None
                if has_cfg:
                    row_dt = ro_conn.execute("SELECT value FROM config WHERE key = 'dtype'").fetchone()
                    if row_dt is not None:
                        stored_dtype = decode_json(row_dt[0]) or default_dtype
                    row_dm = ro_conn.execute("SELECT value FROM config WHERE key = 'dimension'").fetchone()
                    if row_dm is not None:
                        raw_dm = decode_json(row_dm[0])
                        if raw_dm is not None:
                            stored_dim = int(raw_dm)

                dim = (
                    stored_dim
                    if stored_dim is not None
                    else (int(default_dimension) if default_dimension is not None else None)
                )

                has_entries = ro_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entries'"
                ).fetchone()
                live_count = (
                    int(ro_conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
                    if has_entries
                    else 0
                )
                base_ver = "00000000000000000001_00000000_legacy000000"
                seg_id = f"00000000000000000001_00000000_leg{self._writer_id}"

                if live_count > 0 and dim is not None and os.path.exists(legacy_vec_path):
                    legacy_vs = VectorStore(legacy_vec_path, dim, stored_dtype, scan_threads=1, read_only=True)
                    step = _stream_batch_rows(dim, stored_dtype)
                    builder = _OocSegmentBuilder(
                        self.segments_dir, self.staging_dir, seg_id, stored_dtype, dim
                    )
                    try:
                        last_uid: Optional[str] = None
                        while True:
                            if not self._heartbeat_dir_lock(handle):
                                builder.cleanup()
                                return
                            if last_uid is None:
                                page = ro_conn.execute(
                                    "SELECT row, uid, meta FROM entries ORDER BY uid ASC LIMIT ?",
                                    (step,),
                                ).fetchall()
                            else:
                                page = ro_conn.execute(
                                    "SELECT row, uid, meta FROM entries WHERE uid > ? ORDER BY uid ASC LIMIT ?",
                                    (last_uid, step),
                                ).fetchall()
                            if not page:
                                break
                            batch_rows = np.asarray([int(r) for r, _, _ in page], dtype=np.int64)
                            batch_uids = [u for _, u, _ in page]
                            batch_metas = [m for _, _, m in page]
                            raw = legacy_vs.read_raw(batch_rows)
                            builder.add_live_batch(
                                batch_uids,
                                batch_metas,
                                [base_ver] * len(batch_uids),
                                raw,
                                is_raw=True,
                                metas_are_json=True,
                            )
                            last_uid = page[-1][1]

                        if os.path.exists(self.config_path) or not self._check_dir_lock_owner(handle):
                            builder.cleanup()
                            return
                        builder.publish(base_ver)
                    except BaseException:
                        builder.cleanup()
                        raise

                if dim is not None:
                    dim_payload = json.dumps({"dimension": int(dim)}, separators=(",", ":")).encode("utf-8")
                    _create_exclusive_atomic(self.staging_dir, self.dim_config_path, dim_payload)
                payload = json.dumps(
                    {
                        "format": STORAGE_FORMAT,
                        "dtype": stored_dtype,
                        "dimension": dim,
                        "shared_storage": True,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                _create_exclusive_atomic(self.staging_dir, self.config_path, payload)
            finally:
                if legacy_vs is not None:
                    legacy_vs.close()
                ro_conn.close()
        finally:
            self._release_dir_lock(handle)

    # -- segment discovery & MVCC snapshot (retry-clean against GC) --------

    def _scan_segment_files(self) -> List[Tuple[str, str, float]]:
        items: List[Tuple[str, str, float]] = []
        try:
            with os.scandir(self.segments_dir) as it:
                for entry in it:
                    name = entry.name
                    if not (name.endswith(".sseg") or name.endswith(".seg")):
                        continue
                    try:
                        st = entry.stat()
                        items.append((name, entry.path, st.st_mtime))
                    except FileNotFoundError:
                        continue
        except FileNotFoundError:
            return []
        items.sort(key=lambda x: x[0])
        return items

    def _sync(self, *, force: bool = False) -> _SegmentSnapshot:
        """Discover published immutable segments and publish an atomic snapshot.

        Reads tiny manifest headers first to compute ``replaced_ids`` BEFORE
        opening any ``_OocSegment`` SQLite/VectorStore handles, and retries the
        entire scan from scratch if concurrent GC unlinks a file mid-scan (never
        producing a torn snapshot or crashing with ``OperationalError``).
        """
        self._check_fork()
        self._ensure_open()

        scanned = self._scan_segment_files()
        dir_sig = tuple(name for name, _, _ in scanned)
        snap = self._snapshot
        if (
            not force
            and snap is not None
            and dir_sig == self._last_dir_sig
            and (snap.dimension is not None or self._load_dimension_config() is None)
        ):
            return snap

        with self._sync_lock:
            self._ensure_open()
            parsed_cache: Dict[str, Tuple[str, float, Dict[str, Any], Optional[bytes]]] = {}
            for attempt in range(16):
                if attempt > 0:
                    time.sleep(min(0.02, 0.002 * attempt))
                self._ensure_open()
                scanned = self._scan_segment_files()
                dir_sig = tuple(name for name, _, _ in scanned)
                snap = self._snapshot
                if (
                    not force
                    and attempt == 0
                    and snap is not None
                    and dir_sig == self._last_dir_sig
                    and (snap.dimension is not None or self._load_dimension_config() is None)
                ):
                    return snap

                present_names = set(dir_sig)
                # 1. Read manifests (and .sseg payload in ONE open()!) before opening SQLite/vec
                new_headers: Dict[str, Tuple[str, float, Dict[str, Any], Optional[bytes]]] = {}
                torn = False
                for name, full_path, mtime in scanned:
                    if name in self._seg_cache or name in self._replaced_cache:
                        continue
                    cached_h = parsed_cache.get(name)
                    if cached_h is not None:
                        new_headers[name] = cached_h
                        continue
                    try:
                        hdr, payload = _read_manifest_and_payload(name, full_path)
                        item = (full_path, mtime, hdr, payload)
                        new_headers[name] = item
                        parsed_cache[name] = item
                    except FileNotFoundError:
                        torn = True
                        break
                    except PermissionError:
                        if os.name == "nt" and attempt < 15:
                            torn = True
                            break
                        raise
                if torn:
                    continue  # Retry full scan cleanly so we never form a torn snapshot!

                # 2. Compute complete replaced set across cached + newly discovered manifests
                replaced_ids: Set[str] = set()
                all_seg_ids: Set[str] = set()
                for name, seg in self._seg_cache.items():
                    if name in present_names:
                        all_seg_ids.add(seg.seg_id)
                        if seg.replaces:
                            replaced_ids.update(seg.replaces)
                for name, (sid, reps) in self._replaced_cache.items():
                    if name in present_names:
                        all_seg_ids.add(sid)
                        if reps:
                            replaced_ids.update(reps)
                for name, (_, _, hdr, _) in new_headers.items():
                    sid = hdr["seg_id"]
                    reps = tuple(hdr.get("replaces", ()))
                    all_seg_ids.add(sid)
                    if reps:
                        replaced_ids.update(reps)

                # 3. Open ONLY active new segments; record already-replaced ones directly in _replaced_cache!
                opened_now: Dict[str, _Segment] = {}
                new_replaced: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
                for name, (full_path, mtime, hdr, payload) in new_headers.items():
                    sid = hdr["seg_id"]
                    reps = tuple(hdr.get("replaces", ()))
                    if sid in replaced_ids:
                        new_replaced[name] = (sid, reps)
                        continue
                    try:
                        if name.endswith(".sseg"):
                            seg: _Segment = _MicroSegment(
                                full_path, mtime, header=hdr, vec_bytes=payload
                            )
                        else:
                            seg = _OocSegment(
                                full_path,
                                mtime,
                                self.scan_threads,
                                header=hdr,
                                scan_pool_provider=self._get_shared_scan_pool,
                                shared_pool_tls=self._shared_pool_tls,
                            )
                        opened_now[name] = seg
                    except (FileNotFoundError, sqlite3.OperationalError):
                        # Concurrent GC removed this segment mid-open -> release & retry full scan!
                        for s in opened_now.values():
                            s.release()
                        parsed_cache.pop(name, None)
                        torn = True
                        break
                    except PermissionError:
                        if os.name == "nt" and attempt < 15:
                            for s in opened_now.values():
                                s.release()
                            parsed_cache.pop(name, None)
                            torn = True
                            break
                        for s in opened_now.values():
                            s.release()
                        raise
                if torn:
                    continue

                # 4. Commit cache updates atomically
                for name, seg in opened_now.items():
                    self._seg_cache[name] = seg
                    self._advance_clock(seg.max_ver)
                self._replaced_cache.update(new_replaced)

                for stale_name in [k for k in self._seg_cache if k not in present_names]:
                    old = self._seg_cache.pop(stale_name)
                    old.release()
                for stale_name in [k for k in self._replaced_cache if k not in present_names]:
                    self._replaced_cache.pop(stale_name, None)

                active_list: List[_Segment] = []
                dim = self.dimension
                total_rows = 0
                total_tombs = 0
                for name, seg in list(self._seg_cache.items()):
                    if dim is None and seg.dimension is not None:
                        dim = seg.dimension
                    if seg.seg_id in replaced_ids:
                        self._replaced_cache[name] = (seg.seg_id, seg.replaces)
                        self._seg_cache.pop(name)
                        seg.release()
                        continue
                    active_list.append(seg)
                    total_rows += seg.row_count
                    total_tombs += seg.tombstone_count

                if dim is None:
                    dim = self._load_dimension_config()
                if dim is not None and self.dimension is None:
                    self.dimension = dim

                active_list.sort(key=lambda s: s.order_key, reverse=True)
                new_snap = _SegmentSnapshot(
                    active=tuple(active_list),
                    replaced_ids=frozenset(replaced_ids),
                    all_seg_ids=frozenset(all_seg_ids),
                    dimension=dim,
                    dtype=self.dtype,
                    total_stored_rows=total_rows,
                    total_tombstones=total_tombs,
                )
                self._last_dir_sig = dir_sig
                self._snapshot = new_snap
                return new_snap

            raise RuntimeError(
                f"Failed to read a consistent segment snapshot in {self.segments_dir} after 16 retries."
            )

    @contextmanager
    def _acquire_snapshot(self, *, force: bool = False) -> Iterator[_SegmentSnapshot]:
        while True:
            snap = self._sync(force=force)
            force = False
            acquired: List[_Segment] = []
            ok = True
            for seg in snap.active:
                if seg.acquire():
                    acquired.append(seg)
                else:
                    ok = False
                    break
            if ok:
                try:
                    yield snap
                finally:
                    for seg in acquired:
                        seg.release()
                return
            for seg in acquired:
                seg.release()
            force = True

    # -- low-level publishing ----------------------------------------------

    def _publish_micro_segment(
        self,
        seg_id: str,
        min_ver: str,
        max_ver: str,
        entries: Sequence[Tuple[str, Dict[str, Any], str]],
        vectors_raw: Optional[np.ndarray],
        tombstones: Sequence[Tuple[Any, ...]],
        replaces: Sequence[str] = (),
        *,
        may_shadow: bool = False,
    ) -> str:
        tomb_list: List[List[Any]] = []
        min_born: Optional[float] = None
        for t in tombstones:
            bf = t[2] if len(t) >= 3 else None
            if bf is not None:
                bf = float(bf)
                if min_born is None or bf < min_born:
                    min_born = bf
            tomb_list.append([t[0], t[1], bf])
        header = {
            "seg_id": seg_id,
            "dtype": self.dtype,
            "dimension": self.dimension,
            "min_ver": min_ver,
            "max_ver": max_ver,
            "row_count": len(entries),
            "tombstone_count": len(tomb_list),
            "tomb_min_born_fs": min_born,
            "may_shadow": bool(may_shadow),
            "replaces": list(replaces),
            "entries": [[u, m, v] for u, m, v in entries],
            "tombstones": tomb_list,
        }
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        vec_bytes = (
            np.ascontiguousarray(vectors_raw, dtype=DTYPES[self.dtype]).tobytes()
            if (vectors_raw is not None and len(entries) > 0)
            else b""
        )
        prefix = MICRO_HEADER_STRUCT.pack(MICRO_MAGIC, len(header_bytes))
        final_path = os.path.join(self.segments_dir, f"{seg_id}.sseg")
        try:
            _atomic_write_bytes(self.staging_dir, final_path, prefix + header_bytes + vec_bytes)
        except OSError as exc:
            if _is_readonly_oserror(exc):
                self._read_only = True
                raise PermissionError(f"{self.path} is opened read-only and cannot be modified.") from exc
            raise
        return final_path

    def _publish_batch(
        self,
        encoded_uids: Sequence[str],
        vectors: Optional[np.ndarray],
        metadatas: Optional[Sequence[Dict[str, Any]]],
        tombstone_uids: Sequence[str] = (),
        *,
        vectors_are_raw: bool = False,
        may_shadow: bool = False,
    ) -> None:
        n_live = len(encoded_uids)
        n_tomb = len(tombstone_uids)
        if n_live == 0 and n_tomb == 0:
            return

        if n_live > 0:
            assert vectors is not None and metadatas is not None
            width = int(vectors.shape[1])
            if self.dimension is None:
                self._persist_dimension(width)
            elif width != self.dimension:
                raise ValueError(f"Expected {self.dimension}-dimensional embeddings, got {width}.")

        ver, seg_id = self._next_ver()
        tomb_born_fs = self._fs_now() if n_tomb > 0 else None

        if n_live <= MICRO_MAX_ROWS and n_tomb <= MICRO_MAX_TOMBSTONES:
            if n_live > 0:
                assert vectors is not None and metadatas is not None
                if vectors_are_raw:
                    raw = np.ascontiguousarray(vectors, dtype=DTYPES[self.dtype])
                else:
                    raw = _encode_vectors(normalize(vectors, copy=True), self.dtype)
                # Normalize dict key order via encode/decode for exact WAL parity
                entries = [(u, decode_json(encode(m)), ver) for u, m in zip(encoded_uids, metadatas)]
            else:
                raw = None
                entries = []
            tombs = [(u, ver, tomb_born_fs) for u in tombstone_uids]
            self._publish_micro_segment(
                seg_id, ver, ver, entries, raw, tombs, may_shadow=may_shadow
            )
            return

        builder = _OocSegmentBuilder(
            self.segments_dir,
            self.staging_dir,
            seg_id,
            self.dtype,
            self.dimension,
            may_shadow=may_shadow,
        )
        try:
            if n_live > 0:
                assert vectors is not None and metadatas is not None
                step = _stream_batch_rows(int(vectors.shape[1]), self.dtype)
                for start in range(0, n_live, step):
                    end = min(start + step, n_live)
                    builder.add_live_batch(
                        encoded_uids[start:end],
                        metadatas[start:end],
                        [ver] * (end - start),
                        vectors[start:end],
                        is_raw=vectors_are_raw,
                    )
            if n_tomb > 0:
                for chunk in _chunks(list(tombstone_uids), 5000):
                    builder.add_tombstones([(u, ver, tomb_born_fs) for u in chunk])
            builder.publish(ver)
        except OSError as exc:
            builder.cleanup()
            if _is_readonly_oserror(exc):
                self._read_only = True
                raise PermissionError(f"{self.path} is opened read-only and cannot be modified.") from exc
            raise
        except BaseException:
            builder.cleanup()
            raise

    # -- lookup helpers across active segments -----------------------------

    def _lookup_latest(
        self, snap: _SegmentSnapshot, uid_enc: str
    ) -> Optional[Tuple[_Segment, str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        best: Optional[Tuple[_Segment, str, bool, Optional[int], Optional[Dict[str, Any]]]] = None
        for seg in snap.active:
            if best is not None and seg.max_ver < best[1]:
                break
            rec = seg.lookup_uid(uid_enc)
            if rec is not None:
                ver, is_live, row_idx, meta = rec
                if best is None or (ver, seg.seg_id) > (best[1], best[0].seg_id):
                    best = (seg, ver, is_live, row_idx, meta)
        return best

    def _lookup_latest_batch(
        self, snap: _SegmentSnapshot, uid_encs: Sequence[str]
    ) -> Dict[str, Tuple[_Segment, str, bool, Optional[int], Optional[Dict[str, Any]]]]:
        """Batched LWW lookup across active segments (IN-512 SQLite queries, not 1-by-1)."""
        if not uid_encs or not snap.active:
            return {}
        best: Dict[str, Tuple[_Segment, str, bool, Optional[int], Optional[Dict[str, Any]]]] = {}
        uniq = list(dict.fromkeys(uid_encs))
        for seg in snap.active:
            to_check = [u for u in uniq if (u not in best) or seg.max_ver >= best[u][1]]
            if not to_check:
                break
            found = seg.lookup_batch(to_check)
            for u, (ver, is_live, row_idx, meta) in found.items():
                prev = best.get(u)
                if prev is None or (ver, seg.seg_id) > (prev[1], prev[0].seg_id):
                    best[u] = (seg, ver, is_live, row_idx, meta)
        return best

    def _live_uids_in_set(self, snap: _SegmentSnapshot, uid_encs: Sequence[str]) -> Set[str]:
        if not uid_encs or not snap.active:
            return set()
        best: Dict[str, Tuple[str, str, bool]] = {}
        uniq = list(dict.fromkeys(uid_encs))
        for seg in snap.active:
            to_check = [u for u in uniq if (u not in best) or seg.max_ver >= best[u][0]]
            if not to_check:
                break
            found = seg.versions_for_uids(to_check)
            for u, (ver, is_live) in found.items():
                prev = best.get(u)
                if prev is None or (ver, seg.seg_id) > (prev[0], prev[1]):
                    best[u] = (ver, seg.seg_id, is_live)
        return {u for u, (_, _, is_live) in best.items() if is_live}

    # -- public write operations -------------------------------------------

    def store_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        encoded_uids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        self._require_writable()
        if not unique_ids:
            return
        with self._write_lock:
            with self._acquire_snapshot(force=True) as snap:
                existing = self._live_uids_in_set(snap, encoded_uids)
                if existing:
                    raise ValueError(f"Unique ID already exists: {sorted(existing)[0]}")
            self._publish_batch(encoded_uids, vectors, metadatas, may_shadow=False)
            self._last_dir_sig = None
        self._maybe_auto_compact()

    def upsert_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        encoded_uids: Sequence[str],
        vectors: np.ndarray,
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        self._require_writable()
        if not unique_ids:
            return
        with self._write_lock:
            if self.dimension is None:
                self._sync()
            self._publish_batch(encoded_uids, vectors, metadatas, may_shadow=True)
            # Invalidate dir signature lazily so blind writers don't waste I/O opening peer segments!
            self._last_dir_sig = None
            self._blind_upsert_count += 1
            blind_small = len(encoded_uids) <= MICRO_MAX_ROWS and (self._blind_upsert_count % 8) != 0
        self._maybe_auto_compact(lazy_blind=blind_small)

    def update_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        encoded_uids: Sequence[str],
        vectors: Optional[np.ndarray],
        metadatas: Optional[Sequence[Dict[str, Any]]],
    ) -> None:
        self._require_writable()
        if not unique_ids:
            return
        with self._write_lock:
            with self._acquire_snapshot(force=True) as snap:
                n = len(encoded_uids)
                if vectors is not None and metadatas is not None:
                    live = self._live_uids_in_set(snap, encoded_uids)
                    for uid, enc in zip(unique_ids, encoded_uids):
                        if enc not in live:
                            raise ValueError(f"Unique ID does not exist: {uid!r}")
                    self._publish_batch(encoded_uids, vectors, metadatas, may_shadow=True)
                elif n <= MICRO_MAX_ROWS:
                    found = self._lookup_latest_batch(snap, encoded_uids)
                    # Validate existence BEFORE resolving dimension (empty DB raises ValueError, never AssertionError!)
                    for uid, enc in zip(unique_ids, encoded_uids):
                        rec = found.get(enc)
                        if rec is None or not rec[2]:
                            raise ValueError(f"Unique ID does not exist: {uid!r}")
                    resolved_metas: List[Dict[str, Any]] = []
                    dim = self.dimension or snap.dimension
                    assert dim is not None
                    if vectors is None:
                        # Copy raw on-disk bytes directly -> ZERO int8/float16 re-quantization drift!
                        raw_out = np.empty((n, dim), dtype=DTYPES[self.dtype])
                        by_seg: Dict[str, List[Tuple[int, int]]] = {}
                        seg_map: Dict[str, _Segment] = {}
                        for idx, enc in enumerate(encoded_uids):
                            seg, _, _, row_idx, old_meta = found[enc]
                            assert row_idx is not None
                            resolved_metas.append(metadatas[idx] if metadatas is not None else (old_meta or {}))
                            seg_map[seg.seg_id] = seg
                            by_seg.setdefault(seg.seg_id, []).append((idx, row_idx))
                        for sid, pairs in by_seg.items():
                            positions = [p for p, _ in pairs]
                            rows_arr = np.asarray([r for _, r in pairs], dtype=np.int64)
                            raw_out[positions] = seg_map[sid].read_raw_rows(rows_arr)
                        self._publish_batch(
                            encoded_uids, raw_out, resolved_metas, vectors_are_raw=True, may_shadow=True
                        )
                    else:
                        for idx, enc in enumerate(encoded_uids):
                            rec = found[enc]
                            resolved_metas.append(metadatas[idx] if metadatas is not None else (rec[4] or {}))
                        self._publish_batch(
                            encoded_uids, vectors, resolved_metas, vectors_are_raw=False, may_shadow=True
                        )
                else:
                    # Large OOC partial update (> 256 rows): verify all UIDs in batches first, then
                    # stream in CHUNK_BYTES-bounded batches with coalesced per-segment raw vector reads!
                    live = self._live_uids_in_set(snap, encoded_uids)
                    for uid, enc in zip(unique_ids, encoded_uids):
                        if enc not in live:
                            raise ValueError(f"Unique ID does not exist: {uid!r}")

                    ver, seg_id = self._next_ver()
                    dim = self.dimension or snap.dimension
                    if vectors is not None:
                        width = int(vectors.shape[1])
                        if dim is None:
                            self._persist_dimension(width)
                            dim = width
                        elif width != dim:
                            raise ValueError(f"Expected {dim}-dimensional embeddings, got {width}.")
                    assert dim is not None
                    step = _stream_batch_rows(dim, self.dtype)
                    builder = _OocSegmentBuilder(
                        self.segments_dir,
                        self.staging_dir,
                        seg_id,
                        self.dtype,
                        dim,
                        may_shadow=True,
                    )
                    try:
                        for start in range(0, n, step):
                            end = min(start + step, n)
                            b_encs = encoded_uids[start:end]
                            chunk_found = self._lookup_latest_batch(snap, b_encs)
                            b_metas: List[Dict[str, Any]] = []
                            if vectors is not None:
                                for offset, enc in enumerate(b_encs):
                                    rec = chunk_found.get(enc)
                                    if rec is None or not rec[2]:
                                        raise ValueError(f"Unique ID does not exist: {unique_ids[start + offset]!r}")
                                    b_metas.append(
                                        metadatas[start + offset] if metadatas is not None else (rec[4] or {})
                                    )
                                builder.add_live_batch(
                                    b_encs, b_metas, [ver] * len(b_encs), vectors[start:end], is_raw=False
                                )
                            else:
                                raw_mat = np.empty((len(b_encs), dim), dtype=DTYPES[self.dtype])
                                by_seg = {}
                                seg_map = {}
                                for offset, enc in enumerate(b_encs):
                                    rec = chunk_found.get(enc)
                                    if rec is None or not rec[2]:
                                        raise ValueError(f"Unique ID does not exist: {unique_ids[start + offset]!r}")
                                    seg, _, _, row_idx, old_meta = rec
                                    assert row_idx is not None
                                    b_metas.append(
                                        metadatas[start + offset] if metadatas is not None else (old_meta or {})
                                    )
                                    seg_map[seg.seg_id] = seg
                                    by_seg.setdefault(seg.seg_id, []).append((offset, row_idx))
                                for sid, pairs in by_seg.items():
                                    positions = [p for p, _ in pairs]
                                    rows_arr = np.asarray([r for _, r in pairs], dtype=np.int64)
                                    raw_mat[positions] = seg_map[sid].read_raw_rows(rows_arr)
                                builder.add_live_batch(
                                    b_encs, b_metas, [ver] * len(b_encs), raw_mat, is_raw=True
                                )
                        builder.publish(ver)
                    except OSError as exc:
                        builder.cleanup()
                        if _is_readonly_oserror(exc):
                            self._read_only = True
                            raise PermissionError(f"{self.path} is opened read-only and cannot be modified.") from exc
                        raise
                    except BaseException:
                        builder.cleanup()
                        raise
            self._last_dir_sig = None
        self._maybe_auto_compact()

    def delete_embeddings_batch(
        self, unique_ids: Sequence[Any], encoded_uids: Sequence[str]
    ) -> None:
        self._require_writable()
        if not unique_ids:
            return
        # Deduplicate preserving order (parity with WAL: duplicate IDs in delete batch succeed cleanly!)
        dedup_encs = list(dict.fromkeys(encoded_uids))
        with self._write_lock:
            with self._acquire_snapshot(force=True) as snap:
                live = self._live_uids_in_set(snap, dedup_encs)
                for uid, enc in zip(unique_ids, encoded_uids):
                    if enc not in live:
                        raise ValueError(f"Unique ID does not exist: {uid!r}")
            self._publish_batch((), None, None, tombstone_uids=dedup_encs)
            self._last_dir_sig = None
        self._maybe_auto_compact()

    # -- public read operations --------------------------------------------

    def get_vector(self, unique_id: Any) -> np.ndarray:
        uid_enc = encode(unique_id)
        with self._acquire_snapshot() as snap:
            rec = self._lookup_latest(snap, uid_enc)
            if rec is None or not rec[2]:
                raise ValueError("Unique ID does not exist.")
            seg, _, _, row_idx, _ = rec
            assert row_idx is not None
            return seg.read_vector_by_row(row_idx)

    def get_metadata(self, unique_id: Any) -> Dict[str, Any]:
        uid_enc = encode(unique_id)
        with self._acquire_snapshot() as snap:
            rec = self._lookup_latest(snap, uid_enc)
            if rec is None or not rec[2]:
                raise ValueError("Unique ID does not exist.")
            # Deep copy so callers mutating nested lists/dicts cannot corrupt _MicroSegment cache
            return copy.deepcopy(rec[4] or {})

    def contains(self, unique_id: Any) -> bool:
        uid_enc = encode(unique_id)
        with self._acquire_snapshot() as snap:
            rec = self._lookup_latest(snap, uid_enc)
            return rec is not None and rec[2]

    def _kway_merge_live(
        self,
        segments: Sequence[_Segment],
        *,
        include_tombstones: bool = False,
        start_after: Optional[str] = None,
        include_meta: bool = True,
    ) -> Iterator[Tuple[str, str, bool, Optional[str], Optional[int], _Segment, Optional[float]]]:
        if not segments:
            return
        iters = [
            seg.iter_records_by_uid(start_after=start_after, include_meta=include_meta)
            for seg in segments
        ]
        heap: List[Tuple[str, int, str, bool, Optional[str], Optional[int], Optional[float]]] = []
        for idx, it in enumerate(iters):
            first = next(it, None)
            if first is not None:
                uid_enc, ver, is_live, meta_json, row_idx, born_fs = first
                heapq.heappush(heap, (uid_enc, idx, ver, is_live, meta_json, row_idx, born_fs))

        while heap:
            uid_enc, idx, ver, is_live, meta_json, row_idx, born_fs = heapq.heappop(heap)
            best_seg = segments[idx]
            best = (ver, best_seg.seg_id, is_live, meta_json, row_idx, best_seg, born_fs)

            nxt = next(iters[idx], None)
            if nxt is not None:
                heapq.heappush(heap, (nxt[0], idx, nxt[1], nxt[2], nxt[3], nxt[4], nxt[5]))

            while heap and heap[0][0] == uid_enc:
                _, o_idx, o_ver, o_live, o_meta, o_row, o_born = heapq.heappop(heap)
                o_seg = segments[o_idx]
                if (o_ver, o_seg.seg_id) > (best[0], best[1]):
                    best = (o_ver, o_seg.seg_id, o_live, o_meta, o_row, o_seg, o_born)
                o_nxt = next(iters[o_idx], None)
                if o_nxt is not None:
                    heapq.heappush(heap, (o_nxt[0], o_idx, o_nxt[1], o_nxt[2], o_nxt[3], o_nxt[4], o_nxt[5]))

            if best[2] or include_tombstones:
                yield uid_enc, best[0], best[2], best[3], best[4], best[5], best[6]

    def _live_count_snapshot(self, snap: _SegmentSnapshot) -> int:
        if not snap.active:
            return 0
        # Within a single segment, entries and tombstones are strictly disjoint!
        if len(snap.active) == 1:
            return snap.active[0].row_count

        # Fast O(others) path when one base segment dominates (avoids scanning 10M base rows!).
        base = max(snap.active, key=lambda s: s.row_count)
        others = [s for s in snap.active if s is not base]
        others_items = sum(s.item_count for s in others)
        if base.row_count > 0 and others_items <= max(256, base.row_count // 10):
            delta = 0
            batch: List[Tuple[str, str, str, bool]] = []

            def _apply_batch() -> None:
                nonlocal delta
                if not batch:
                    return
                base_map = base.versions_for_uids([x[0] for x in batch])
                for uid_enc, o_ver, o_sid, o_live in batch:
                    b_rec = base_map.get(uid_enc)
                    if b_rec is None:
                        if o_live:
                            delta += 1
                    else:
                        b_ver, b_live = b_rec
                        if (o_ver, o_sid) > (b_ver, base.seg_id):
                            if b_live and not o_live:
                                delta -= 1
                            elif not b_live and o_live:
                                delta += 1
                batch.clear()

            for uid_enc, ver, is_live, _, _, seg, _ in self._kway_merge_live(
                others, include_tombstones=True, include_meta=False
            ):
                batch.append((uid_enc, ver, seg.seg_id, is_live))
                if len(batch) >= 512:
                    _apply_batch()
            _apply_batch()
            return max(0, base.row_count + delta)

        total = 0
        for _ in self._kway_merge_live(snap.active, include_tombstones=False, include_meta=False):
            total += 1
        return total

    def count(self) -> int:
        with self._acquire_snapshot() as snap:
            return self._live_count_snapshot(snap)

    def holes(self) -> int:
        """Return redundant uncompacted vector rows (shadowed or deleted but still in ``.vec``)."""
        with self._acquire_snapshot() as snap:
            if len(snap.active) <= 1:
                return 0
            live = self._live_count_snapshot(snap)
            return max(0, snap.total_stored_rows - live)

    def iter_entries_page(
        self, after_uid_enc: Optional[str], page_size: int = 1000
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Return one bounded page of live ``(uid_enc, meta_dict)`` without holding locks across yields."""
        page: List[Tuple[str, Dict[str, Any]]] = []
        with self._acquire_snapshot() as snap:
            for uid_enc, _, _, meta_json, _, _, _ in self._kway_merge_live(
                snap.active, include_tombstones=False, start_after=after_uid_enc
            ):
                page.append((uid_enc, decode_json(meta_json) if meta_json is not None else {}))
                if len(page) >= page_size:
                    break
        return page

    def find_most_similar(
        self,
        query_arr: np.ndarray,
        metadata_filter: Any = None,
        exclude_filter: Any = None,
        or_filters: Any = None,
        k: int = 5,
        autocut: bool = False,
    ) -> Tuple[List[Any], List[float], List[Dict[str, Any]]]:
        empty: Tuple[List[Any], List[float], List[Dict[str, Any]]] = ([], [], [])
        validate_filter_tree(metadata_filter, exclude_filter, or_filters)
        if k <= 0:
            return empty

        with self._acquire_snapshot() as snap:
            # Always validate query dimension even on an empty DB with explicit dimension (WAL parity!).
            if snap.dimension is not None and query_arr.shape[0] != snap.dimension:
                raise ValueError(
                    f"Expected {snap.dimension}-dimensional query embedding, got {query_arr.shape[0]}."
                )
            if not snap.active or snap.dimension is None:
                return empty
            query = normalize(query_arr, copy=True)[0]

            # Fast path: single active segment (entries and tombstones are disjoint within one segment).
            if len(snap.active) == 1:
                hits = snap.active[0].search(query, metadata_filter, exclude_filter, or_filters, k)
                ids = [decode_json(u) for u, _, _, _ in hits]
                scores = [s for _, s, _, _ in hits]
                metas = [m for _, _, m, _ in hits]
            else:
                merged: Dict[str, Tuple[float, Dict[str, Any], str, str]] = {}
                micro_segs: List[_MicroSegment] = []
                ooc_segs: List[_OocSegment] = []
                for seg in snap.active:
                    if isinstance(seg, _MicroSegment):
                        micro_segs.append(seg)
                    else:
                        assert isinstance(seg, _OocSegment)
                        ooc_segs.append(seg)

                # Collapse ALL active micro-segments in ONE O(total_micro_items) pass (never O(S^2)!)
                micro_overlay: Optional[Dict[str, Tuple[str, str]]] = None
                max_micro_ver = ""
                if micro_segs:
                    micro_best: Dict[str, Tuple[str, str, bool, _MicroSegment, Optional[int], Optional[Dict[str, Any]]]] = {}
                    min_micro_ver = micro_segs[0].min_ver
                    max_micro_ver = micro_segs[0].max_ver
                    for mseg in micro_segs:
                        if mseg.min_ver < min_micro_ver:
                            min_micro_ver = mseg.min_ver
                        if mseg.max_ver > max_micro_ver:
                            max_micro_ver = mseg.max_ver
                        sid = mseg.seg_id
                        for u, (ver, is_live, row_idx, meta) in mseg._by_uid.items():
                            prev = micro_best.get(u)
                            if prev is None or (ver, sid) > (prev[0], prev[1]):
                                micro_best[u] = (ver, sid, is_live, mseg, row_idx, meta)

                    micro_overlay = {u: (rec[0], rec[1]) for u, rec in micro_best.items()}

                    # Score live winning micro rows in a single vectorized BLAS matvec!
                    has_filter = bool(
                        _as_clauses(metadata_filter)
                        or _as_clauses(exclude_filter)
                        or _as_clauses(or_filters)
                    )
                    live_micro: List[Tuple[str, str, str, _MicroSegment, int, Dict[str, Any]]] = []
                    for u, (ver, sid, is_live, mseg, row_idx, meta) in micro_best.items():
                        if not is_live or row_idx is None:
                            continue
                        m_dict = meta or {}
                        if has_filter and not matches_filter(m_dict, metadata_filter, exclude_filter, or_filters):
                            continue
                        live_micro.append((u, ver, sid, mseg, row_idx, m_dict))

                    if live_micro:
                        # Exclude any micro winner shadowed by a newer OOC segment (usually 0 OOC segs!)
                        newer_oocs = [o for o in ooc_segs if o.max_ver >= min_micro_ver]
                        if newer_oocs:
                            live_uids = [x[0] for x in live_micro]
                            ooc_best: Dict[str, Tuple[str, str]] = {}
                            for o in newer_oocs:
                                for u, (o_ver, _) in o.versions_for_uids(live_uids).items():
                                    prev = ooc_best.get(u)
                                    if prev is None or (o_ver, o.seg_id) > prev:
                                        ooc_best[u] = (o_ver, o.seg_id)
                            live_micro = [
                                x
                                for x in live_micro
                                if (x[0] not in ooc_best) or ooc_best[x[0]] <= (x[1], x[2])
                            ]

                        if live_micro:
                            mat = np.empty((len(live_micro), snap.dimension), dtype=np.float32)
                            for i_m, (_, _, _, mseg, row_idx, _) in enumerate(live_micro):
                                mat[i_m] = mseg._f32_vecs[row_idx]
                            if self.dtype != "float32":
                                normalize(mat, copy=False)
                            m_scores = mat @ query
                            top_idx = np.argsort(-m_scores, kind="stable")[:k]
                            for pos in top_idx:
                                u, ver, sid, _, _, m_dict = live_micro[int(pos)]
                                merged[u] = (float(m_scores[pos]), copy.deepcopy(m_dict), ver, sid)

                for seg in ooc_segs:
                    if seg.row_count == 0:
                        continue
                    newer_ooc = [o for o in ooc_segs if o is not seg and o.max_ver >= seg.min_ver]
                    m_ov = micro_overlay if (micro_overlay is not None and max_micro_ver >= seg.min_ver) else None
                    cands = seg.search_unshadowed(
                        query,
                        metadata_filter,
                        exclude_filter,
                        or_filters,
                        k,
                        newer_ooc,
                        micro_overlay=m_ov,
                    )
                    for u, s, m, v in cands:
                        prev = merged.get(u)
                        if prev is None or (v, seg.seg_id) > (prev[2], prev[3]):
                            merged[u] = (s, m, v, seg.seg_id)

                if not merged:
                    return empty
                ranked = sorted(
                    merged.items(),
                    key=lambda kv: (-kv[1][0], kv[0]),
                )[:k]
                ids = [decode_json(u) for u, _ in ranked]
                scores = [val[0] for _, val in ranked]
                metas = [val[1] for _, val in ranked]

        if autocut and scores:
            dropped = set(autocut_scores(scores))
            if dropped:
                ids = [v for i, v in enumerate(ids) if i not in dropped]
                scores = [v for i, v in enumerate(scores) if i not in dropped]
                metas = [v for i, v in enumerate(metas) if i not in dropped]
        return ids, scores, metas

    # -- O(1)-RAM streaming compaction & safe bottom-up FS-clock GC --------

    def _any_input_already_replaced_on_disk(self, replaces: Sequence[str]) -> bool:
        """Return True if any input ``seg_id`` is already replaced by another published segment."""
        target = set(replaces)
        if not target:
            return False
        for name, full_path, _ in self._scan_segment_files():
            try:
                hdr = _read_manifest_header(name, full_path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError):
                return True  # Fail closed: abort compaction publish on unreadable manifest!
            for r in hdr.get("replaces", ()):
                if r in target:
                    return True
        return False

    def _compact_subset(
        self,
        inputs: Sequence[_Segment],
        all_active: Sequence[_Segment],
        *,
        allow_tombstone_purge: bool = True,
        lock_handle: Optional[_DirLockHandle] = None,
    ) -> int:
        """Stream-merge ``inputs`` into 1 clean immutable segment in O(1) RAM.

        Tombstones preserve their originating FS-clock creation time ``born_fs``
        across compactions and are retained unless BOTH:
        - no active segment outside ``inputs`` has ``min_ver <= ver``, AND
        - ``allow_tombstone_purge`` is True, ``_fs_now()`` succeeded, AND
          ``(fs_now - born_fs) >= slot_reuse_delay``.
        Heartbeats ``lock_handle`` and verifies before publish that no input
        segment was already superseded by a concurrent compactor.
        """
        if not inputs:
            return 0
        input_ids = {s.seg_id for s in inputs}
        outside = [s for s in all_active if s.seg_id not in input_ids]
        oldest_outside_min_ver = min((s.min_ver for s in outside), default=None)

        replaces = [s.seg_id for s in inputs]
        fallback_ver = max(s.max_ver for s in inputs)
        _, seg_id = self._next_ver()

        fs_now = self._fs_now()
        tomb_grace = max(0.0, self.slot_reuse_delay)
        may_shadow = bool(outside) and any(s.may_shadow for s in inputs)

        dim = self.dimension
        for s in inputs:
            if dim is None and s.dimension is not None:
                dim = s.dimension
        live_batch_cap = _stream_batch_rows(dim, self.dtype)

        builder = _OocSegmentBuilder(
            self.segments_dir,
            self.staging_dir,
            seg_id,
            self.dtype,
            dim,
            replaces=replaces,
            may_shadow=may_shadow,
        )
        moved = 0
        try:
            live_buf: List[Tuple[str, str, str, int, _Segment]] = []
            tomb_buf: List[Tuple[str, str, Optional[float]]] = []

            def flush_live() -> bool:
                nonlocal moved
                if not live_buf:
                    return True
                if not self._heartbeat_dir_lock(lock_handle):
                    return False
                by_seg: Dict[str, List[Tuple[int, int]]] = {}
                seg_lookup: Dict[str, _Segment] = {}
                for pos, (_, _, _, row_idx, seg) in enumerate(live_buf):
                    seg_lookup[seg.seg_id] = seg
                    by_seg.setdefault(seg.seg_id, []).append((pos, row_idx))

                assert dim is not None
                raw_out = np.empty((len(live_buf), dim), dtype=DTYPES[self.dtype])
                for sid, pairs in by_seg.items():
                    positions = [p for p, _ in pairs]
                    row_arr = np.asarray([r for _, r in pairs], dtype=np.int64)
                    raw_out[positions] = seg_lookup[sid].read_raw_rows(row_arr)

                builder.add_live_batch(
                    [x[0] for x in live_buf],
                    [x[2] for x in live_buf],
                    [x[1] for x in live_buf],
                    raw_out,
                    is_raw=True,
                    metas_are_json=True,
                )
                moved += len(live_buf)
                live_buf.clear()
                return True

            def flush_tombs() -> bool:
                if not tomb_buf:
                    return True
                if not self._heartbeat_dir_lock(lock_handle):
                    return False
                builder.add_tombstones(tomb_buf)
                tomb_buf.clear()
                return True

            for uid_enc, ver, is_live, meta_json, row_idx, seg, born_fs in self._kway_merge_live(
                inputs, include_tombstones=True
            ):
                if is_live:
                    assert meta_json is not None and row_idx is not None
                    live_buf.append((uid_enc, ver, meta_json, row_idx, seg))
                    if len(live_buf) >= live_batch_cap:
                        if not flush_live():
                            builder.cleanup()
                            return 0
                else:
                    older_outside_exists = (
                        oldest_outside_min_ver is not None and oldest_outside_min_ver <= ver
                    )
                    t_born = born_fs if born_fs is not None else seg.mtime
                    within_grace = (fs_now is None) or ((fs_now - t_born) < tomb_grace)
                    if older_outside_exists or (not allow_tombstone_purge) or within_grace:
                        tomb_buf.append((uid_enc, ver, t_born))
                        if len(tomb_buf) >= 5000:
                            if not flush_tombs():
                                builder.cleanup()
                                return 0

            if not flush_live() or not flush_tombs():
                builder.cleanup()
                return 0

            # Pre-publish guard: abort cleanly if our lock was stolen or any input was already replaced!
            if lock_handle is not None and not self._check_dir_lock_owner(lock_handle):
                builder.cleanup()
                return 0
            if self._any_input_already_replaced_on_disk(replaces):
                builder.cleanup()
                return 0

            if builder.row_count == 0 and builder.tombstone_count == 0:
                builder.cleanup()
                self._publish_micro_segment(
                    seg_id,
                    fallback_ver,
                    fallback_ver,
                    (),
                    None,
                    (),
                    replaces=replaces,
                    may_shadow=may_shadow,
                )
            else:
                builder.publish(fallback_ver)
        except OSError as exc:
            builder.cleanup()
            if _is_readonly_oserror(exc):
                self._read_only = True
                raise PermissionError(f"{self.path} is opened read-only and cannot be modified.") from exc
            raise
        except BaseException:
            builder.cleanup()
            raise
        return moved

    def _maybe_gc_throttled(self, total_on_disk: int, active_count: int) -> None:
        """Run ``_gc_obsolete()`` periodically when obsolete files remain on disk."""
        if total_on_disk <= active_count:
            return
        interval = min(30.0, max(0.05, self.slot_reuse_delay / 4.0))
        if time.monotonic() - self._last_gc_monotonic >= interval:
            self._gc_obsolete()

    def _maybe_auto_compact(self, *, lazy_blind: bool = False) -> None:
        if self._read_only or self._closed:
            return
        if self.auto_compact <= 0:
            interval = min(30.0, max(0.05, self.slot_reuse_delay / 4.0))
            if time.monotonic() - self._last_gc_monotonic < interval:
                return
            if self._compact_lock.acquire(blocking=False):
                try:
                    if time.monotonic() - self._last_gc_monotonic >= interval:
                        self._gc_obsolete()
                finally:
                    self._compact_lock.release()
            return
        # Cheap directory count check first: avoid opening peer segments on every single blind upsert!
        scanned = self._scan_segment_files()
        if len(scanned) < 2:
            return
        if lazy_blind and len(scanned) < TIER0_COMPACT_COUNT:
            return
        if not self._compact_lock.acquire(blocking=False):
            return
        try:
            ran_compact = False
            with self._acquire_snapshot() as snap:
                active = snap.active

                chosen: Optional[List[_Segment]] = None
                total_items = snap.total_stored_rows + snap.total_tombstones

                if len(active) == 1:
                    # Purge expired retained tombstones from a single consolidated segment once grace elapses!
                    only = active[0]
                    if (
                        only.tombstone_count > 0
                        and only.tombstone_count >= self.auto_compact * max(1, total_items)
                        and total_items >= 16
                    ):
                        fs_now = self._fs_now()
                        t_min = only.tomb_min_born_fs if only.tomb_min_born_fs is not None else only.mtime
                        if fs_now is not None and (fs_now - t_min) >= max(0.0, self.slot_reuse_delay):
                            chosen = [only]
                else:
                    # 1. Actionable tombstones + shadowing-overlay ratio:
                    #    - Excludes unexpired retained tombstones already consolidated in the oldest base
                    #      segment (prevents infinite O(N) compaction storms!).
                    #    - Counts only `may_shadow` overlay segments (prevents O(N^2) write amplification
                    #      on pure disjoint `store_embeddings_batch` loads!).
                    if total_items >= 16:
                        oldest_base = min(active, key=lambda s: s.order_key)
                        largest = max(active, key=lambda s: s.row_count)
                        actionable_tombs = sum(
                            s.tombstone_count for s in active if s is not oldest_base
                        )
                        if oldest_base.tombstone_count > 0:
                            fs_now = self._fs_now()
                            t_min = (
                                oldest_base.tomb_min_born_fs
                                if oldest_base.tomb_min_born_fs is not None
                                else oldest_base.mtime
                            )
                            if fs_now is not None and (fs_now - t_min) >= max(0.0, self.slot_reuse_delay):
                                actionable_tombs += oldest_base.tombstone_count

                        shadow_overlay = sum(
                            s.row_count for s in active if s is not largest and s.may_shadow
                        )
                        if (
                            actionable_tombs >= self.auto_compact * total_items
                            or shadow_overlay >= self.auto_compact * total_items
                        ):
                            chosen = list(active)

                    # 2. Tiered segment count caps (O(N log N) consolidation)
                    if chosen is None:
                        buckets: Dict[int, List[_Segment]] = {}
                        for seg in active:
                            buckets.setdefault(_tier_bucket(seg.item_count), []).append(seg)
                        if len(buckets.get(0, ())) >= TIER0_COMPACT_COUNT:
                            chosen = list(buckets[0])
                        else:
                            for tier in sorted(k for k in buckets if k > 0):
                                if len(buckets[tier]) >= TIER_COMPACT_COUNT:
                                    chosen = list(buckets[tier])
                                    break

                if chosen is None:
                    self._maybe_gc_throttled(len(scanned), len(active))
                    return

                lock_dir = os.path.join(self.segments_dir, ".compact.lock")
                handle = self._acquire_dir_lock(
                    lock_dir, stale_seconds=COMPACT_LOCK_STALE_SECONDS, wait_seconds=0.0
                )
                if handle is None:
                    return
                try:
                    self._compact_subset(
                        chosen, active, allow_tombstone_purge=True, lock_handle=handle
                    )
                    ran_compact = True
                finally:
                    self._release_dir_lock(handle)

            if ran_compact:
                self._sync(force=True)
                self._gc_obsolete()
        finally:
            self._compact_lock.release()

    def compact(self) -> int:
        """Consolidate all active segments into 1 clean OOC segment (O(1) RAM)."""
        self._require_writable()
        moved = 0
        lock_dir = os.path.join(self.segments_dir, ".compact.lock")
        with self._compact_lock:
            handle = self._acquire_dir_lock(
                lock_dir, stale_seconds=COMPACT_LOCK_STALE_SECONDS, wait_seconds=5.0
            )
            if handle is None:
                # Another pod is actively compacting (holding a live lock): never run an
                # uncoordinated duplicate compaction that could publish superseded rows!
                self._sync(force=True)
                return 0
            try:
                with self._acquire_snapshot(force=True) as snap:
                    active = snap.active
                    if not active:
                        return 0
                    if len(active) == 1:
                        only = active[0]
                        if only.tombstone_count == 0 and (only.kind == "ooc" or only.row_count == 0):
                            moved = 0
                        elif only.kind == "ooc" and only.tombstone_count > 0:
                            # Skip pointless full-DB rewrite if no tombstones are eligible to purge yet!
                            fs_now = self._fs_now()
                            t_min = only.tomb_min_born_fs if only.tomb_min_born_fs is not None else only.mtime
                            if fs_now is None or (fs_now - t_min) < max(0.0, self.slot_reuse_delay):
                                moved = 0
                            else:
                                moved = self._compact_subset(
                                    active, active, allow_tombstone_purge=True, lock_handle=handle
                                )
                        else:
                            moved = self._compact_subset(
                                active, active, allow_tombstone_purge=True, lock_handle=handle
                            )
                    else:
                        moved = self._compact_subset(
                            active, active, allow_tombstone_purge=True, lock_handle=handle
                        )
            finally:
                self._release_dir_lock(handle)
            self._sync(force=True)
            self._gc_obsolete()
        return moved

    def _gc_obsolete(self) -> None:
        """Fail-safe bottom-up GC using filesystem-relative time (1 leaf layer per pass).

        Safety guarantees:
        - Uses fail-closed ``_fs_now()`` (storage server mtime); aborts immediately if
          unavailable so pod clock skew can NEVER delete live files.
        - Aborts the entire pass immediately if ANY manifest raises a non-``FileNotFoundError``
          ``OSError`` so transient NFS glitches can never misclassify active data files as orphans.
        - Never mutates ``existing_ids`` inside the deletion loop (deletes at most 1 leaf layer
          per pass, preventing multi-generation cascades against concurrent ``_sync()``).
        - Re-checks ``not os.path.exists(seg_manifest)`` before unlinking any orphan ``.vec``/``.sqlite``.
        """
        if self._read_only or self._closed:
            return
        fs_now = self._fs_now()
        if fs_now is None:
            return  # Fail closed when FS clock cannot be probed!
        self._last_gc_monotonic = time.monotonic()
        grace = max(0.0, self.slot_reuse_delay)
        orphan_age = max(ORPHAN_FILE_AGE_SECONDS, grace)

        # 1. Clean genuinely stale staging .tmp files & .stale_lock.* dirs (from crashed pods)
        try:
            with os.scandir(self.staging_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.endswith(".tmp"):
                        try:
                            if fs_now - entry.stat().st_mtime >= orphan_age:
                                os.unlink(entry.path)
                        except OSError:
                            pass
                    elif name.startswith(".stale_lock.") or name.startswith(".oocbuild-"):
                        try:
                            if fs_now - entry.stat().st_mtime >= orphan_age:
                                shutil.rmtree(entry.path, ignore_errors=True)
                        except OSError:
                            pass
        except OSError:
            pass

        # 2. Scan ALL published manifests; ABORT pass on any non-ENOENT error!
        manifests: Dict[str, Tuple[str, Tuple[str, ...], float, Optional[str], Optional[str]]] = {}
        replaced_by_mtime: Dict[str, float] = {}
        referenced_data_files: Set[str] = set()

        for name, full_path, mtime in self._scan_segment_files():
            try:
                hdr = _read_manifest_header(name, full_path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError):
                # Transient I/O error or unreadable manifest -> abort GC safely!
                return
            sid = hdr["seg_id"]
            reps = tuple(hdr.get("replaces", ()))
            vf = hdr.get("vec_file") if name.endswith(".seg") else None
            mf = hdr.get("meta_file") if name.endswith(".seg") else None
            manifests[sid] = (full_path, reps, mtime, vf, mf)
            if vf:
                referenced_data_files.add(vf)
            if mf:
                referenced_data_files.add(mf)
            for r in reps:
                prev = replaced_by_mtime.get(r)
                if prev is None or mtime < prev:
                    replaced_by_mtime[r] = mtime

        # Frozen snapshot of existing_ids: delete ONLY current leaves (no same-pass cascade!)
        existing_ids = frozenset(manifests.keys())
        deleted_any = False
        for sid, (mpath, reps, _, vf, mf) in list(manifests.items()):
            rep_mtime = replaced_by_mtime.get(sid)
            if rep_mtime is None:
                continue
            if fs_now - rep_mtime < grace:
                continue
            if any(child in existing_ids for child in reps):
                continue
            mname = os.path.basename(mpath)
            with self._sync_lock:
                cached = self._seg_cache.pop(mname, None)
                if cached is not None:
                    cached.release()
                self._replaced_cache.pop(mname, None)
            try:
                os.unlink(mpath)
                deleted_any = True
            except OSError:
                continue
            for extra in (vf, mf):
                if extra:
                    try:
                        os.unlink(os.path.join(self.segments_dir, extra))
                    except OSError:
                        pass

        # 3. Clean orphan .vec / .sqlite with no matching .seg older than orphan_age
        try:
            with os.scandir(self.segments_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.endswith(".vec"):
                        stem = name[:-4]
                    elif name.endswith(".sqlite"):
                        stem = name[:-7]
                    else:
                        continue
                    if name in referenced_data_files:
                        continue
                    # Re-check live manifest existence right before unlinking!
                    if os.path.exists(os.path.join(self.segments_dir, f"{stem}.seg")):
                        continue
                    try:
                        if fs_now - entry.stat().st_mtime >= orphan_age:
                            os.unlink(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass

        if deleted_any:
            with self._sync_lock:
                self._last_dir_sig = None

    def flush(self) -> None:
        self._ensure_open()
        _fsync_dir(self.segments_dir)
