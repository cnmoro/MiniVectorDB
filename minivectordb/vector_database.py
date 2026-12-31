"""An out-of-core vector database.

Vectors are kept in a file of fixed-size rows and metadata in SQLite, so the
working set is bounded by the search chunk size rather than by the number of
indexed vectors. Everything is written as it arrives; there is no separate
"build the index" step and nothing to rebuild after a restart.

Several processes and threads may share one database directory concurrently.
Writers take SQLite's write lock while they allocate row slots and store
vectors, and readers use lock-free snapshots with a readers-writer lock inside
a process and a consistent SQLite version counter across processes.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ._metadata_store import (
    SLOT_REUSE_DELAY_SECONDS,
    FilterPlan,
    MetadataStore,
    _as_clauses,
    decode as decode_json,
    encode,
    environment_override,
    is_network_storage,
    validate_filter_tree,
)
from ._segment_store import SEGMENTS_DIR, STORAGE_CONFIG_FILE, SegmentStorage
from ._vector_store import CHUNK_BYTES, DEFAULT_SCAN_THREADS, DTYPES, VectorStore, normalize
from .rerank import autocut as autocut_scores
from .rerank import hybrid_rerank

VECTOR_FILE = "vectors.bin"
METADATA_FILE = "metadata.sqlite3"

#: Rows moved per read/write round trip while compacting (O(1) memory).
MOVE_BATCH = 1024

#: Maximum ``row_bound`` for retaining an in-memory boolean active mask (<= 2 MiB).
#: Above this threshold, free rows are queried per scan chunk in O(chunk_rows) RAM.
ACTIVE_MASK_MAX_ROWS = 2_000_000

#: How many times a search starts over when compaction or updates race under it.
SEARCH_ATTEMPTS = 5

#: How many times ``get_vector`` retries if compaction or slot reuse races it.
GET_VECTOR_ATTEMPTS = 5

SearchResult = Tuple[List[Any], List[float], List[Dict[str, Any]]]


class _RWLock:
    """Reentrant-safe readers-writer lock for intra-process read parallelism."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers: Dict[int, int] = {}
        self._writer_tid: Optional[int] = None
        self._write_depth = 0
        self._writers_waiting = 0

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._write_depth += 1
                is_writer = True
            else:
                is_writer = False
                if tid not in self._readers:
                    while self._writer_tid is not None or self._writers_waiting > 0:
                        self._cond.wait()
                self._readers[tid] = self._readers.get(tid, 0) + 1
        try:
            yield
        finally:
            with self._cond:
                if is_writer:
                    self._write_depth -= 1
                    if self._write_depth == 0:
                        self._writer_tid = None
                        self._cond.notify_all()
                else:
                    depth = self._readers[tid] - 1
                    if depth == 0:
                        del self._readers[tid]
                        if not self._readers:
                            self._cond.notify_all()
                    else:
                        self._readers[tid] = depth

    def _acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._write_depth += 1
                return
            if tid in self._readers:
                raise RuntimeError("Cannot upgrade a held read lock to a write lock.")
            self._writers_waiting += 1
            try:
                while self._writer_tid is not None or self._readers:
                    self._cond.wait()
                self._writer_tid = tid
                self._write_depth = 1
            finally:
                self._writers_waiting -= 1
                if self._writers_waiting == 0 and self._writer_tid is None:
                    self._cond.notify_all()

    def _release_write(self) -> None:
        with self._cond:
            if self._writer_tid != threading.get_ident() or self._write_depth <= 0:
                raise RuntimeError("Cannot release write lock not held by current thread.")
            self._write_depth -= 1
            if self._write_depth == 0:
                self._writer_tid = None
                self._cond.notify_all()

    def acquire(self) -> bool:
        self._acquire_write()
        return True

    def release(self) -> None:
        self._release_write()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        self._acquire_write()
        try:
            yield
        finally:
            self._release_write()

    def __enter__(self) -> None:
        self._acquire_write()

    def __exit__(self, *exc_info) -> None:
        self._release_write()


@dataclass(frozen=True)
class _SyncState:
    """Immutable view of database metadata state shared safely across reader threads."""

    version: Tuple[int, int]
    layout_version: int
    row_bound: int
    active: Optional[np.ndarray]
    has_free_rows: bool
    vector_store: Optional[VectorStore]
    dimension: Optional[int]


def _cleanup_database(
    vector_store_ref: List[Optional[VectorStore]],
    metadata_store: Optional[MetadataStore],
    segment_store: Optional[SegmentStorage],
    temp_path: Optional[str],
) -> None:
    """Close file handles & SQLite connections before removing a temp directory."""
    vs = vector_store_ref[0]
    if vs is not None:
        try:
            vs.close()
        except Exception:  # pragma: no cover
            pass
        vector_store_ref[0] = None
    if metadata_store is not None:
        try:
            metadata_store.close()
        except Exception:  # pragma: no cover
            pass
    if segment_store is not None:
        try:
            segment_store.close()
        except Exception:  # pragma: no cover
            pass
    if temp_path is not None:
        shutil.rmtree(temp_path, ignore_errors=True)


def _detect_shared_storage(path: str, shared_storage: Optional[bool]) -> bool:
    """Decide whether ``path`` should use lock-free immutable shared-storage segments."""
    storage_json = os.path.join(path, STORAGE_CONFIG_FILE)
    segments_dir = os.path.join(path, SEGMENTS_DIR)
    legacy_meta = os.path.join(path, METADATA_FILE)

    has_segments_layout = os.path.exists(storage_json)
    if not has_segments_layout and os.path.isdir(segments_dir):
        if not os.path.exists(legacy_meta):
            # Existing segments/ without legacy metadata.sqlite3 (e.g. ROX missing storage.json)
            has_segments_layout = True
        else:
            # If legacy metadata.sqlite3 also exists (e.g. aborted migration left empty segments/),
            # treat as segments mode ONLY when at least one segment file was actually published.
            try:
                has_segments_layout = any(
                    entry.name.endswith((".seg", ".sseg"))
                    for entry in os.scandir(segments_dir)
                )
            except OSError:
                has_segments_layout = False

    if has_segments_layout:
        if shared_storage is False:
            raise RuntimeError(
                f"{path} uses immutable shared-storage segments and cannot be opened in local WAL mode."
            )
        return True

    requested = environment_override() if shared_storage is None else shared_storage
    if requested is not None:
        return bool(requested)

    # Check if an existing legacy metadata.sqlite3 already recorded shared_storage=True
    # (if False, still fall through to is_network_storage() in case a local DB was moved to NFS!).
    if os.path.exists(legacy_meta):
        try:
            conn = sqlite3.connect(legacy_meta, timeout=5.0, isolation_level=None)
            try:
                has_cfg = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'config'"
                ).fetchone()
                if has_cfg:
                    row = conn.execute(
                        "SELECT value FROM config WHERE key = 'shared_storage'"
                    ).fetchone()
                    if row is not None and bool(decode_json(row[0])):
                        return True
            finally:
                conn.close()
        except sqlite3.Error:
            pass

    return is_network_storage(path)


def _validate_metadatas(metadatas: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate that every metadata dict has string keys and JSON-encodable values."""
    cleaned: List[Dict[str, Any]] = []
    for meta in metadatas:
        doc = dict(meta or {})
        for key in doc:
            if not isinstance(key, str):
                raise ValueError(f"Metadata keys must be strings, got {type(key).__name__}.")
        encode(doc)
        cleaned.append(doc)
    return cleaned


class VectorDatabase:
    """Store embeddings with metadata and search them by cosine similarity."""

    def __init__(
        self,
        path: Optional[str] = None,
        dtype: str = "float32",
        dimension: Optional[int] = None,
        shared_storage: Optional[bool] = None,
        slot_reuse_delay: float = SLOT_REUSE_DELAY_SECONDS,
        auto_compact: float = 0.2,
        scan_threads: Optional[int] = None,
    ):
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPES)}")
        if dimension is not None and int(dimension) <= 0:
            raise ValueError(f"Vectors need at least one dimension, got {dimension}.")
        if scan_threads is not None and int(scan_threads) <= 0:
            raise ValueError(f"scan_threads must be >= 1, got {scan_threads}.")

        if path is None:
            self._temporary = True
            self.path = tempfile.mkdtemp(prefix="minivectordb-")
        else:
            path_str = os.fspath(path)
            if not path_str:
                raise ValueError("Database path cannot be empty; pass None for a temporary database.")
            self._temporary = False
            self.path = path_str

        self.metadata_store: Optional[MetadataStore] = None  # type: ignore[assignment]
        self.vector_store: Optional[VectorStore] = None
        self._segment_store: Optional[SegmentStorage] = None
        self.storage_mode: str = "wal"
        self._dimension: Optional[int] = None
        self._vector_store_ref: List[Optional[VectorStore]] = [None]
        try:
            try:
                os.makedirs(self.path, exist_ok=True)
            except OSError:
                if not os.path.isdir(self.path):
                    raise
            self._rwlock = _RWLock()
            self.lock = self._rwlock
            self._write_lock = threading.RLock()
            self._sync_lock = threading.Lock()
            self._closed = False
            self.slot_reuse_delay = slot_reuse_delay
            self.auto_compact = auto_compact
            self.scan_threads = (
                max(1, int(scan_threads)) if scan_threads is not None else DEFAULT_SCAN_THREADS
            )

            use_shared = _detect_shared_storage(self.path, shared_storage)
            if use_shared:
                self._segment_store = SegmentStorage(
                    self.path,
                    dtype=dtype,
                    dimension=dimension,
                    slot_reuse_delay=slot_reuse_delay,
                    auto_compact=auto_compact,
                    scan_threads=self.scan_threads,
                )
                self.dtype = self._segment_store.dtype
                self.dimension = self._segment_store.dimension
                self.storage_mode = "segments"
                self._version: Optional[Tuple[int, int]] = None
                self._row_bound = 0
                self._active: Optional[np.ndarray] = None
                self._has_free_rows = False
                self._state: Optional[_SyncState] = None
                self._cleanup = weakref.finalize(
                    self,
                    _cleanup_database,
                    self._vector_store_ref,
                    None,
                    self._segment_store,
                    self.path if self._temporary else None,
                )
                return

            self.storage_mode = "wal"
            self.metadata_store = MetadataStore(
                os.path.join(self.path, METADATA_FILE), shared_storage=False
            )
            stored_dtype = self.metadata_store.get_config("dtype")
            stored_dimension = self.metadata_store.get_config("dimension")
            self.dtype = stored_dtype or dtype
            self.dimension = stored_dimension or (int(dimension) if dimension is not None else None)
            if stored_dtype is None or (self.dimension is not None and stored_dimension is None):
                with self.metadata_store.transaction():
                    self.dtype = self.metadata_store.set_config_if_absent("dtype", self.dtype)
                    if self.dimension is not None:
                        self.dimension = self.metadata_store.set_config_if_absent(
                            "dimension", int(self.dimension)
                        )

            self._cleanup = weakref.finalize(
                self,
                _cleanup_database,
                self._vector_store_ref,
                self.metadata_store,
                None,
                self.path if self._temporary else None,
            )

            self._version = None
            self._row_bound = 0
            self._active = None
            self._has_free_rows = False
            self._state = None
            if self.dimension is not None:
                self._open_vector_store()
            self._sync()
        except BaseException:
            if self.vector_store is not None:
                try:
                    self.vector_store.close()
                except Exception:  # pragma: no cover
                    pass
                self.vector_store = None
                self._vector_store_ref[0] = None
            if self.metadata_store is not None:
                try:
                    self.metadata_store.close()
                except Exception:  # pragma: no cover
                    pass
            if self._segment_store is not None:
                try:
                    self._segment_store.close()
                except Exception:  # pragma: no cover
                    pass
            if self._temporary:
                shutil.rmtree(self.path, ignore_errors=True)
            raise

    @property
    def shared_storage(self) -> bool:
        """Whether the database uses lock-free shared-storage immutable segments."""
        if self.storage_mode == "segments" or self._segment_store is not None:
            return True
        if self.metadata_store is None:
            return False
        return self.metadata_store.shared_storage

    @property
    def dimension(self) -> Optional[int]:
        """Vector dimensionality, or ``None`` until fixed or first vector is written."""
        if self._segment_store is not None:
            return self._segment_store.dimension
        return self._dimension

    @dimension.setter
    def dimension(self, value: Optional[int]) -> None:
        self._dimension = value

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed VectorDatabase.")

    @contextmanager
    def _writer_guard(self, *, may_init_store: bool = False, exclusive: bool = False) -> Iterator[None]:
        """Serialize intra-process writers WITHOUT blocking concurrent WAL readers.

        Steady-state local/WAL writes (once ``vector_store`` is open) acquire
        ``_rwlock.read_lock()`` + ``_write_lock`` so readers and writers run
        concurrently via SQLite WAL + positional I/O (same model as
        multi-process access). ``close()``, ``compact()``, ``shared_storage``
        (rollback-journal) writes, first-write initialization, and external
        ``with db.lock:`` acquire ``_rwlock.write_lock()``.
        Lock order is strictly ``_rwlock`` -> ``_write_lock``.
        """
        while True:
            need_excl = (
                exclusive
                or self.metadata_store.shared_storage
                or (may_init_store and (self.vector_store is None or self.dimension is None))
            )
            if need_excl:
                with self._rwlock.write_lock(), self._write_lock:
                    self._ensure_open()
                    yield
                return
            with self._rwlock.read_lock(), self._write_lock:
                self._ensure_open()
                if may_init_store and (self.vector_store is None or self.dimension is None):
                    # A racing first-write init rolled back while we waited;
                    # release read_lock and retry cleanly with write_lock.
                    pass
                else:
                    yield
                    return

    def _open_vector_store(self) -> None:
        self.dtype = self.metadata_store.get_config("dtype") or self.dtype
        store = VectorStore(
            os.path.join(self.path, VECTOR_FILE),
            self.dimension,
            self.dtype,
            scan_threads=self.scan_threads,
        )
        self.vector_store = store
        self._vector_store_ref[0] = store

    def _sync(self, *, force: bool = False) -> _SyncState:
        """Pick up writes made by this or any other process.

        On shared storage (NFS), reads SQLite metadata BEFORE calling
        ``vector_store.reopen()`` so release-acquire ordering matches writers
        (writer: ``pwrite -> fsync -> SQLite COMMIT``; reader: ``SQLite read -> reopen -> pread``).
        """
        if not force:
            version = self.metadata_store.version()
            state = self._state
            if state is not None and self._version == version and state.version == version:
                return state

        with self._sync_lock:
            version = self.metadata_store.version()
            state = self._state
            if not force and state is not None and self._version == version and state.version == version:
                return state

            # 1. Read consistent SQLite metadata snapshot FIRST.
            #    Capture version() BEFORE the first SELECT in read_snapshot() so
            #    state.version can never be newer than the snapshot contents.
            with self.metadata_store.read_snapshot():
                version = self.metadata_store.version()
                layout_version = self.metadata_store.layout_version()
                dim_cfg = (
                    self.metadata_store.get_config("dimension")
                    if (self.dimension is None or self.vector_store is None)
                    else None
                )
                row_bound = self.metadata_store.row_bound()
                if row_bound <= ACTIVE_MASK_MAX_ROWS:
                    free_rows = self.metadata_store.free_rows()
                    has_free = bool(free_rows.size)
                    if has_free:
                        masked = free_rows[free_rows < row_bound]
                        active: Optional[np.ndarray] = np.ones(row_bound, dtype=bool)
                        active[masked] = False
                    else:
                        active = None
                else:
                    has_free = self.metadata_store.has_free_rows()
                    active = None

            # 2. Open or revalidate vectors.bin AFTER observing the SQLite commit.
            opened_now = False
            if (self.dimension is None or self.vector_store is None) and dim_cfg is not None:
                self.dimension = int(dim_cfg)
                if self.vector_store is None:
                    self._open_vector_store()
                    opened_now = True
            if self.vector_store is not None and self.metadata_store.shared_storage and not opened_now:
                self.vector_store.reopen()

            self._version = version
            self._row_bound = row_bound
            self._active = active
            self._has_free_rows = has_free
            new_state = _SyncState(
                version=version,
                layout_version=layout_version,
                row_bound=row_bound,
                active=active,
                has_free_rows=has_free,
                vector_store=self.vector_store,
                dimension=self.dimension,
            )
            self._state = new_state
            return new_state

    # -- writing -----------------------------------------------------------

    def store_embedding(
        self, unique_id: Any, embedding: Sequence[float], metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Store one embedding. Raises ``ValueError`` if the id already exists."""
        self.store_embeddings_batch([unique_id], [embedding], [metadata or {}])

    def store_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        """Store many embeddings in one transaction."""
        unique_ids, encoded_uids, vectors, metadatas = self._check_batch(unique_ids, embeddings, metadatas)
        if not unique_ids:
            return
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                self._segment_store.store_embeddings_batch(unique_ids, encoded_uids, vectors, metadatas)
                self.dimension = self._segment_store.dimension
            return

        with self._writer_guard(may_init_store=True):
            prev_dim, prev_vs = self.dimension, self.vector_store
            try:
                with self.metadata_store.transaction():
                    existing = self.metadata_store.existing_uids(encoded_uids, pre_encoded=True)
                    if existing:
                        raise ValueError(f"Unique ID already exists: {sorted(existing)[0]}")
                    self._insert(unique_ids, encoded_uids, vectors, metadatas)
            except BaseException:
                self._rollback_vector_store(prev_dim, prev_vs)
                raise
            self._sync()

    def upsert_embedding(
        self, unique_id: Any, embedding: Sequence[float], metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Store one embedding, replacing it if the id is already there."""
        self.upsert_embeddings_batch([unique_id], [embedding], [metadata or {}])

    def upsert_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        """Store many embeddings, replacing any id that is already there."""
        unique_ids, encoded_uids, vectors, metadatas = self._check_batch(unique_ids, embeddings, metadatas)
        if not unique_ids:
            return
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                self._segment_store.upsert_embeddings_batch(unique_ids, encoded_uids, vectors, metadatas)
                self.dimension = self._segment_store.dimension
            return

        with self._writer_guard(may_init_store=True):
            prev_dim, prev_vs = self.dimension, self.vector_store
            try:
                with self.metadata_store.transaction():
                    self._ensure_vector_store_for_write(int(vectors.shape[1]))
                    rows = self.metadata_store.rows_for(encoded_uids, pre_encoded=True)
                    known = [index for index, uid in enumerate(encoded_uids) if uid in rows]
                    fresh = [index for index, uid in enumerate(encoded_uids) if uid not in rows]

                    # Always insert BEFORE _overwrite: _overwrite's relocate() inserts
                    # old committed slots into free_rows inside this uncommitted
                    # transaction, so running _insert first ensures fresh rows can
                    # NEVER overwrite live committed slots before COMMIT.
                    if fresh:
                        self._insert(
                            [unique_ids[index] for index in fresh],
                            [encoded_uids[index] for index in fresh],
                            vectors[fresh],
                            [metadatas[index] for index in fresh],
                        )
                    if known:
                        self._overwrite(
                            [rows[encoded_uids[index]] for index in known],
                            vectors[known],
                            [metadatas[index] for index in known],
                        )
            except BaseException:
                self._rollback_vector_store(prev_dim, prev_vs)
                raise
            self._sync()
        if known:
            self._compact_if_needed()

    def update_embedding(
        self,
        unique_id: Any,
        embedding: Optional[Sequence[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Replace the vector, the metadata, or both, of an existing id."""
        self.update_embeddings_batch(
            [unique_id],
            None if embedding is None else [embedding],
            None if metadata is None else [metadata],
        )

    def update_embeddings_batch(
        self,
        unique_ids: Sequence[Any],
        embeddings: Optional[Sequence[Sequence[float]]] = None,
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        """Replace vectors, metadata, or both, of ids that already exist."""
        unique_ids = list(unique_ids)
        if embeddings is None and metadatas is None:
            if not unique_ids:
                return
            raise ValueError("Nothing to update: pass embeddings, metadata, or both.")

        vectors = None
        if embeddings is not None:
            vectors = self._check_vectors(embeddings, len(unique_ids))
        if metadatas is not None:
            if len(metadatas) != len(unique_ids):
                raise ValueError("Metadata dictionaries must be provided for all unique IDs.")
            metadatas = _validate_metadatas(metadatas)

        if not unique_ids:
            return

        encoded_uids = [encode(unique_id) for unique_id in unique_ids]
        if len(set(encoded_uids)) != len(unique_ids):
            raise ValueError("Duplicate unique IDs in the same batch.")
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                self._segment_store.update_embeddings_batch(unique_ids, encoded_uids, vectors, metadatas)
                self.dimension = self._segment_store.dimension
            return

        with self._writer_guard(may_init_store=(vectors is not None)):
            prev_dim, prev_vs = self.dimension, self.vector_store
            try:
                with self.metadata_store.transaction():
                    rows = self.metadata_store.rows_for(encoded_uids, pre_encoded=True)
                    missing = [
                        unique_ids[index] for index, uid in enumerate(encoded_uids) if uid not in rows
                    ]
                    if missing:
                        raise ValueError(f"Unique ID does not exist: {missing[0]!r}")
                    if vectors is not None:
                        self._ensure_vector_store_for_write(int(vectors.shape[1]))
                    self._overwrite([rows[uid] for uid in encoded_uids], vectors, metadatas)
            except BaseException:
                self._rollback_vector_store(prev_dim, prev_vs)
                raise
            self._sync()
        if vectors is not None:
            self._compact_if_needed()

    def _rollback_vector_store(
        self, prev_dim: Optional[int], prev_vs: Optional[VectorStore]
    ) -> None:
        if prev_vs is None and self.vector_store is not None:
            try:
                self.vector_store.close()
            except Exception:  # pragma: no cover
                pass
            self.vector_store = None
            self._vector_store_ref[0] = None
        if prev_dim is None:
            self.dimension = None

    def _check_batch(self, unique_ids, embeddings, metadatas):
        unique_ids = list(unique_ids)
        vectors = self._check_vectors(embeddings, len(unique_ids))
        if metadatas is None:
            cleaned_metas = [{} for _ in range(len(unique_ids))]
        else:
            if len(metadatas) != len(unique_ids):
                raise ValueError("Metadata dictionaries must be provided for all unique IDs.")
            cleaned_metas = _validate_metadatas(metadatas)
        encoded_uids = [encode(unique_id) for unique_id in unique_ids]
        if len(set(encoded_uids)) != len(unique_ids):
            raise ValueError("Duplicate unique IDs in the same batch.")
        return unique_ids, encoded_uids, vectors, cleaned_metas

    def _check_vectors(self, embeddings, count: int) -> np.ndarray:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if count == 0:
            if vectors.size == 0 and vectors.ndim in (1, 2):
                return vectors.reshape(0, vectors.shape[1] if vectors.ndim == 2 else 0)
            raise ValueError("Got a different number of unique ids and embeddings.")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2:
            raise ValueError(
                f"Embeddings must be one vector or a list of vectors, got {vectors.ndim} dimensions."
            )
        if vectors.shape[0] != count:
            raise ValueError("Got a different number of unique ids and embeddings.")
        if vectors.shape[1] == 0:
            raise ValueError("Embeddings need at least one dimension.")
        # Check finiteness in bounded CHUNK_BYTES slices so huge batches don't allocate a huge bool mask.
        step = max(1, CHUNK_BYTES // max(1, vectors.shape[1] * 4))
        for start in range(0, vectors.shape[0], step):
            if not np.isfinite(vectors[start : start + step]).all():
                raise ValueError("Embeddings cannot contain NaN or infinite values.")
        # Read only committed dimension (from _state or SQLite config under read_lock)
        # so an uncommitted failing first write cannot leak its provisional dimension.
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                expected = self._segment_store.dimension
                if expected is None:
                    snap = self._segment_store._sync()
                    expected = snap.dimension
        else:
            state = self._state
            expected = state.dimension if state is not None else None
            if expected is None:
                with self._rwlock.read_lock():
                    self._ensure_open()
                    expected = self.metadata_store.get_config("dimension")
        if expected is not None and vectors.shape[1] != expected:
            raise ValueError(f"Expected {expected}-dimensional embeddings, got {vectors.shape[1]}.")
        return vectors

    def _ensure_vector_store_for_write(self, width: int) -> None:
        stored_dimension = self.metadata_store.get_config("dimension")
        if stored_dimension is None:
            stored_dimension = self.metadata_store.set_config_if_absent("dimension", width)
        if width != stored_dimension:
            raise ValueError(f"Expected {stored_dimension}-dimensional embeddings, got {width}.")
        if self.dimension is None or self.vector_store is None:
            self.dimension = int(stored_dimension)
            self._open_vector_store()

    def _insert(self, unique_ids, encoded_uids, vectors, metadatas) -> None:
        """Claim row slots and fill them in bounded RAM. Write transaction must be held."""
        self._ensure_vector_store_for_write(int(vectors.shape[1]))
        rows = self.metadata_store.allocate_rows(len(unique_ids), self.slot_reuse_delay)
        self.vector_store.write(np.asarray(rows, dtype=np.int64), vectors, normalize_rows=True)
        self.vector_store.sync()  # vectors must be durable before metadata commits
        self.metadata_store.add(list(zip(rows, unique_ids, metadatas)))

    def _overwrite(self, rows, vectors, metadatas) -> None:
        """Give existing entries a new vector, new metadata, or both."""
        if vectors is not None:
            fresh = self.metadata_store.allocate_rows(len(rows), self.slot_reuse_delay)
            self.vector_store.write(np.asarray(fresh, dtype=np.int64), vectors, normalize_rows=True)
            self.vector_store.sync()  # readable before the entry points at it
            self.metadata_store.relocate(list(zip(rows, fresh)))
            rows = fresh
        if metadatas is not None:
            self.metadata_store.replace_metadata(list(zip(rows, metadatas)))

    # -- deleting ----------------------------------------------------------

    def delete_embedding(self, unique_id: Any) -> None:
        self.delete_embeddings_batch([unique_id])

    def delete_embeddings_batch(self, unique_ids: Sequence[Any]) -> None:
        unique_ids = list(unique_ids)
        if not unique_ids:
            return
        encoded_uids = [encode(unique_id) for unique_id in unique_ids]
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                self._segment_store.delete_embeddings_batch(unique_ids, encoded_uids)
            return
        with self._writer_guard(may_init_store=False):
            with self.metadata_store.transaction():
                existing = self.metadata_store.existing_uids(encoded_uids, pre_encoded=True)
                missing = [
                    unique_id for unique_id, enc in zip(unique_ids, encoded_uids) if enc not in existing
                ]
                if missing:
                    raise ValueError(f"Unique ID does not exist: {missing[0]!r}")
                rows = self.metadata_store.remove(encoded_uids, pre_encoded=True)
            self._sync()
        if rows:
            self._compact_if_needed()

    # -- compacting (strictly O(1) memory) ---------------------------------

    def holes(self) -> int:
        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                return self._segment_store.holes()
            state = self._sync()
            return max(0, state.row_bound - self.metadata_store.count())

    def _compact_if_needed(self) -> None:
        if self.auto_compact <= 0:
            return
        with self._rwlock.read_lock():
            self._ensure_open()
            state = self._sync()
            bound = state.row_bound
            live = self.metadata_store.count()
        if bound and (bound - live) >= self.auto_compact * bound:
            self.compact()

    def compact(self) -> int:
        """Close gaps left by deletions/updates and shrink ``vectors.bin`` in O(1) RAM."""
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                return self._segment_store.compact()
        moved = 0
        with self._writer_guard(may_init_store=True, exclusive=True):
            with self.metadata_store.transaction():
                if self.vector_store is None:
                    dim = self.metadata_store.get_config("dimension")
                    if dim is None:
                        return 0
                    self.dimension = int(dim)
                    self._open_vector_store()
                elif self.metadata_store.shared_storage:
                    self.vector_store.reopen()
                live = self.metadata_store.count()
                bound = self.metadata_store.row_bound()
                if bound > live:
                    moved = self._plan_and_move_streaming(live)

            self._truncate_to(live)
            self._sync()
        return moved

    def _plan_and_move_streaming(self, live: int) -> int:
        moved = 0
        while True:
            sources, targets = self.metadata_store.next_compact_batch(live, MOVE_BATCH)
            if sources.size == 0:
                break
            self.vector_store.copy_rows(sources, targets)
            self.metadata_store.apply_compact_batch(sources, targets)
            moved += int(sources.size)
        if moved:
            self.vector_store.sync()
        self.metadata_store.reset_free_rows(live)
        self.metadata_store.bump_layout_version()
        return moved

    def _truncate_to(self, live: int) -> None:
        with self._writer_guard(may_init_store=False, exclusive=True), self.metadata_store.transaction():
            if self.vector_store is not None and self.metadata_store.row_bound() == live:
                self.vector_store.truncate(live)

    # -- reading -----------------------------------------------------------

    def get_vector(self, unique_id: Any) -> np.ndarray:
        """Return the stored vector for an id, as a unit vector."""
        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                return self._segment_store.get_vector(unique_id)
            for _ in range(GET_VECTOR_ATTEMPTS):
                state = self._sync()
                v_before = state.version
                row = self.metadata_store.row_for(unique_id)
                if row is None:
                    raise ValueError("Unique ID does not exist.")
                vs = state.vector_store
                if vs is None or row >= state.row_bound:
                    self._sync(force=True)
                    continue
                raw = vs.read(np.array([row], dtype=np.int64))
                vector = (raw if self.dtype == "float32" else normalize(raw, copy=False))[0]
                if self.metadata_store.version() == v_before:
                    return vector
                # Slow path: a write committed concurrently. Check layout_version
                # and row_for inside ONE read_snapshot() so a slot reuse or
                # compaction cannot commit between them. Because both compact()
                # and allocate_rows() (on any slot reuse) bump layout_version,
                # unchanged layout_version + row < state.row_bound + unchanged row
                # mapping guarantees this slot's bytes on disk (including NFS) are
                # untouched since state was synced/reopened.
                with self.metadata_store.read_snapshot():
                    layout_same = self.metadata_store.layout_version() == state.layout_version
                    row_same = layout_same and self.metadata_store.row_for(unique_id) == row
                if not layout_same:
                    self._sync(force=True)
                    continue
                if row_same:
                    return vector
            raise RuntimeError(
                f"Vector for {unique_id!r} moved concurrently during {GET_VECTOR_ATTEMPTS} read attempts."
            )

    def get_metadata(self, unique_id: Any) -> Dict[str, Any]:
        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                return self._segment_store.get_metadata(unique_id)
            metadata = self.metadata_store.metadata_for(unique_id)
            if metadata is None:
                raise ValueError("Unique ID does not exist.")
            return metadata

    def iter_entries(self) -> Iterable[Tuple[Any, Dict[str, Any]]]:
        """Iterate over ``(unique_id, metadata)`` pairs without loading them all."""
        if self.storage_mode == "segments":
            after_uid: Optional[str] = None
            page_size = 1000
            while True:
                with self._rwlock.read_lock():
                    self._ensure_open()
                    assert self._segment_store is not None
                    page = self._segment_store.iter_entries_page(after_uid, page_size)
                if not page:
                    return
                for uid_enc, meta in page:
                    yield decode_json(uid_enc), meta
                after_uid = page[-1][0]
        last_uid = ""
        page_size = 1000
        while True:
            with self._rwlock.read_lock():
                self._ensure_open()
                with self.metadata_store._checkout_read_conn() as c:
                    page = c.execute(
                        "SELECT uid, meta FROM entries WHERE uid > ? ORDER BY uid LIMIT ?",
                        (last_uid, page_size),
                    ).fetchall()
            if not page:
                return
            for uid, meta in page:
                yield decode_json(uid), decode_json(meta)
            last_uid = page[-1][0]

    def __len__(self) -> int:
        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                return self._segment_store.count()
            return self.metadata_store.count()

    def __contains__(self, unique_id: Any) -> bool:
        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                return self._segment_store.contains(unique_id)
            return self.metadata_store.contains(unique_id)

    # -- searching ---------------------------------------------------------

    def _check_query(self, embedding: Sequence[float]) -> np.ndarray:
        query_arr = np.asarray(embedding, dtype=np.float32)
        if query_arr.ndim == 2 and query_arr.shape[0] == 1:
            query_arr = query_arr[0]
        if query_arr.ndim != 1 or query_arr.size == 0:
            raise ValueError(
                f"Query embedding must be a non-empty 1-D vector, got shape {query_arr.shape}."
            )
        if not np.isfinite(query_arr).all():
            raise ValueError("Query embedding cannot contain NaN or infinite values.")
        return query_arr

    def find_most_similar(
        self,
        embedding: Sequence[float],
        metadata_filter: Any = None,
        exclude_filter: Any = None,
        or_filters: Any = None,
        k: int = 5,
        autocut: bool = False,
    ) -> SearchResult:
        """Return the ``k`` closest ``(ids, scores, metadatas)`` to ``embedding``."""
        empty: SearchResult = ([], [], [])
        validate_filter_tree(metadata_filter, exclude_filter, or_filters)
        if k <= 0:
            return empty
        query_arr = self._check_query(embedding)

        with self._rwlock.read_lock():
            self._ensure_open()
            if self._segment_store is not None:
                res = self._segment_store.find_most_similar(
                    query_arr,
                    metadata_filter=metadata_filter,
                    exclude_filter=exclude_filter,
                    or_filters=or_filters,
                    k=k,
                    autocut=autocut,
                )
                self.dimension = self._segment_store.dimension
                return res
            for _ in range(SEARCH_ATTEMPTS):
                state = self._sync()
                found = self._search_once(state, query_arr, metadata_filter, exclude_filter, or_filters, k)
                if found is None:
                    # Retry if compaction or concurrent relocation happened during the pass.
                    if self.metadata_store.version() != state.version:
                        continue
                    return empty
                rows, scores, entries, settled, complete, layout_ok = found
                if complete and settled.all() and layout_ok:
                    break
            else:
                found = self._settled(found)
            if found is None:
                return empty
            rows, scores, entries = found[:3]

        ids: List[Any] = []
        distances: List[float] = []
        metadatas: List[Dict[str, Any]] = []
        for position in np.argsort(-scores, kind="stable"):
            row = int(rows[position])
            unique_id, metadata = entries[row]
            ids.append(unique_id)
            distances.append(float(scores[position]))
            metadatas.append(metadata)

        if autocut:
            dropped = set(autocut_scores(distances))
            if dropped:
                ids = [value for i, value in enumerate(ids) if i not in dropped]
                distances = [value for i, value in enumerate(distances) if i not in dropped]
                metadatas = [value for i, value in enumerate(metadatas) if i not in dropped]

        return ids, distances, metadatas

    def _build_chunk_mask(
        self, state: _SyncState, plan: FilterPlan
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Callable[[int, int], Optional[np.ndarray]]]]:
        """Translate ``(state, plan)`` into bounded-memory ``(active, candidate_rows, chunk_mask_fn)``."""
        active = state.active
        candidate_rows: Optional[np.ndarray] = None
        chunk_mask_fn: Optional[Callable[[int, int], Optional[np.ndarray]]] = None

        # For plan.mode == "include", plan.rows come from live meta_index entries
        # (never deleted rows; concurrent deletes are filtered by fetch()), so
        # return active=None as well as no _free_chunk_mask: otherwise a stale
        # state.active from before a concurrent slot reuse could drop a live row!
        if plan.mode == "include":
            return None, plan.rows, None

        if active is None and state.has_free_rows:
            ms = self.metadata_store

            def _free_chunk_mask(start: int, end: int) -> Optional[np.ndarray]:
                freed = ms.free_rows_in_range(start, end)
                if freed.size == 0:
                    return None
                m = np.ones(end - start, dtype=bool)
                m[freed - start] = False
                return m

            chunk_mask_fn = _free_chunk_mask

        if plan.mode == "exclude":
            ex = plan.rows
            if ex is not None and ex.size:
                if state.row_bound <= ACTIVE_MASK_MAX_ROWS:
                    ex_in = ex[ex < state.row_bound]
                    if ex_in.size:
                        mask = active.copy() if active is not None else np.ones(state.row_bound, dtype=bool)
                        mask[ex_in] = False
                        active = mask
                else:
                    prev_fn = chunk_mask_fn

                    def _exclude_chunk_mask(start: int, end: int) -> Optional[np.ndarray]:
                        base = prev_fn(start, end) if prev_fn is not None else None
                        lo = int(np.searchsorted(ex, start, side="left"))
                        hi = int(np.searchsorted(ex, end, side="left"))
                        if hi <= lo:
                            return base
                        m = base if base is not None else np.ones(end - start, dtype=bool)
                        m[ex[lo:hi] - start] = False
                        return m

                    chunk_mask_fn = _exclude_chunk_mask
        elif plan.mode == "chunked":
            filt_fn = plan.chunk_mask
            prev_fn = chunk_mask_fn
            if prev_fn is None:
                chunk_mask_fn = filt_fn
            else:
                def _combined_chunk_mask(start: int, end: int) -> np.ndarray:
                    m = filt_fn(start, end)
                    if not m.any():
                        return m
                    f = prev_fn(start, end)
                    return m if f is None else (m & f)

                chunk_mask_fn = _combined_chunk_mask

        return active, candidate_rows, chunk_mask_fn

    def _search_once(self, state: _SyncState, query_arr, metadata_filter, exclude_filter, or_filters, k):
        """One pass: choose candidate rows, then score them from a fresh read."""
        vs = state.vector_store
        if vs is None:
            return None
        if query_arr.shape[0] != state.dimension:
            raise ValueError(
                f"Expected {state.dimension}-dimensional query embedding, got {query_arr.shape[0]}."
            )

        v_plan = state.version
        layout_start = state.layout_version
        plan = self.metadata_store.plan_filter(metadata_filter, exclude_filter, or_filters)
        if plan.mode == "empty":
            return None

        # If concurrent inserts/updates relocated matching rows past state.row_bound
        # between _sync() and plan_filter(), refresh state before scanning so we
        # don't drop live rows or return a spurious empty result. Keep v_plan and
        # layout_start anchored to the pre-plan_filter snapshot so any concurrent
        # compaction or metadata mutation is still detected below.
        if plan.mode == "include" and plan.rows is not None and plan.rows.size:
            if int(plan.rows.max()) >= state.row_bound:
                state = self._sync(force=True)
                vs = state.vector_store
                if vs is None:
                    return None

        query = normalize(query_arr, copy=True)[0]
        active, candidate_rows, chunk_mask_fn = self._build_chunk_mask(state, plan)
        scan_row_bound = state.row_bound
        scanned_rows, _ = vs.search(
            query,
            k=k,
            n_rows=scan_row_bound,
            active=active,
            candidate_rows=candidate_rows,
            chunk_mask_fn=chunk_mask_fn,
        )
        if scanned_rows.size == 0:
            return None

        if self.metadata_store.shared_storage:
            v_mid = self.metadata_store.version()
            if v_mid != state.version:
                # Peer committed since _sync() (possibly reusing a slot < row_bound):
                # revalidate NFS handle before reading vectors.
                state = self._sync(force=True)
                vs = state.vector_store
                if vs is None:
                    return None

        entries = self.metadata_store.fetch(scanned_rows.tolist())
        rows = np.array([row for row in scanned_rows.tolist() if row in entries], dtype=np.int64)
        if rows.size == 0:
            return None
        complete = rows.size == scanned_rows.size

        raw = vs.read(rows)
        scores = (raw if self.dtype == "float32" else normalize(raw, copy=False)) @ query

        v_after = self.metadata_store.version()
        if v_after == v_plan:
            # Zero writes or compactions occurred from _sync() through vs.read().
            return rows, scores, entries, np.ones(rows.size, dtype=bool), complete, True

        # Slow path: a write committed during the search — verify layout, row
        # identity, dynamic chunk bound consistency, and (whenever ANY filter was
        # requested, even if plan.mode == "all") per-row filter membership in
        # O(k log N) under a single read_snapshot().
        has_filter = bool(
            _as_clauses(metadata_filter)
            or _as_clauses(exclude_filter)
            or _as_clauses(or_filters)
        )
        with self.metadata_store.read_snapshot():
            layout_ok = self.metadata_store.layout_version() == layout_start
            if self.metadata_store.shared_storage and int(rows.max()) >= state.row_bound:
                layout_ok = False
            if chunk_mask_fn is not None and self.metadata_store.row_bound() > scan_row_bound:
                # A live SQLite chunk_mask_fn may have masked out a row's old slot
                # after it was relocated past scan_row_bound; force a retry.
                complete = False
            after = self.metadata_store.fetch(rows.tolist())
            settled = np.array([after.get(row) == entries[row] for row in rows.tolist()], dtype=bool)

            if has_filter:
                row_list = rows.tolist()
                still_ok = np.ones(len(row_list), dtype=bool)
                for idx, r in enumerate(row_list):
                    if not settled[idx]:
                        continue
                    sub = self.metadata_store._evaluate_filters(
                        metadata_filter, exclude_filter, or_filters, limit=None, row_range=(r, r + 1)
                    )
                    if sub is not None:
                        matched = r in sub.rows.tolist()
                        still_ok[idx] = (not matched) if sub.negated else matched
                settled = settled & still_ok

        return rows, scores, entries, settled, complete, layout_ok

    def _settled(self, found):
        if found is None:
            return None
        rows, scores, entries, settled, complete, layout_ok = found
        if not layout_ok or not settled.any():
            return None
        return rows[settled], scores[settled], entries, settled[settled], complete, layout_ok

    def hybrid_rerank_results(
        self,
        sentences: Sequence[str],
        search_scores: Sequence[float],
        query: str,
        k: int = 5,
        weights: Tuple[float, float, float] = (0.80, 0.15, 0.05),
    ) -> Tuple[List[str], List[float]]:
        return hybrid_rerank(sentences, search_scores, query, k=k, weights=weights)

    @staticmethod
    def autocut_scores(scores: Sequence[float], threshold: float = 0.2) -> List[int]:
        return autocut_scores(scores, threshold)

    # -- lifecycle ---------------------------------------------------------

    def flush(self) -> None:
        if self.storage_mode == "segments":
            with self._rwlock.read_lock():
                self._ensure_open()
                assert self._segment_store is not None
                self._segment_store.flush()
            return
        with self._writer_guard(may_init_store=False):
            if self.vector_store is not None:
                self.vector_store.sync()

    def close(self) -> None:
        with self._rwlock.write_lock(), self._write_lock:
            if self._closed:
                return
            self._closed = True
            if self._segment_store is not None:
                self._segment_store.close()
                self._segment_store = None
            if self.vector_store is not None:
                self.vector_store.close()
                self.vector_store = None
                self._vector_store_ref[0] = None
            if self.metadata_store is not None:
                self.metadata_store.close()
            self._state = None
            self._cleanup()

    def __enter__(self) -> "VectorDatabase":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
