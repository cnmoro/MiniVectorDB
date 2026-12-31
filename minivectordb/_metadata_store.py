"""SQLite-backed metadata storage, auto-migrating v2 covering index, and filtering.

Identifiers, metadata documents and the inverted index all live in a single
SQLite file, so metadata never has to be held in memory. Covering indexes
answer equality, numeric ranges, list membership, and both case-sensitive and
Unicode case-insensitive string queries directly from the index B-trees.

Large filters and compaction never materialize all rows in memory: negated
filters stay inverted as exclusion sets, oversized filter predicates fall back
to chunk-scoped range queries using ``meta_index_row``, and compaction streams
B-tree edge batches.
"""
from __future__ import annotations

import functools
import json
import math
import os
import queue
import sqlite3
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from operator import itemgetter
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import quote as url_quote

import numpy as np

from ._vector_store import _effective_cpu_count

SCHEMA_VERSION = 2

#: Value kind codes stored in ``meta_index.kind``.
KIND_JSON_SCALAR = 0
KIND_STR_SCALAR = 1
KIND_JSON_LIST = 2
KIND_STR_LIST = 3

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entries (
    row INTEGER PRIMARY KEY,
    uid TEXT NOT NULL UNIQUE,
    meta TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS free_rows (row INTEGER PRIMARY KEY, freed_at REAL NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS free_rows_freed_at ON free_rows (freed_at, row);
"""

META_INDEX_V2_TABLE = """
CREATE TABLE IF NOT EXISTS meta_index (
    key TEXT NOT NULL,
    kind INTEGER NOT NULL DEFAULT 0,
    value TEXT,
    value_ci TEXT,
    num REAL,
    row INTEGER NOT NULL
);
"""

META_INDEX_V2_INDEXES = """
CREATE INDEX IF NOT EXISTS meta_index_kv ON meta_index (key, kind, value, row);
CREATE INDEX IF NOT EXISTS meta_index_kci ON meta_index (key, kind, value_ci, row) WHERE value_ci IS NOT NULL;
CREATE INDEX IF NOT EXISTS meta_index_kn ON meta_index (key, kind, num, row) WHERE num IS NOT NULL;
CREATE INDEX IF NOT EXISTS meta_index_row ON meta_index (row, key);
CREATE INDEX IF NOT EXISTS free_rows_freed_at ON free_rows (freed_at, row);
"""

#: Bounded SQLite page cache per pooled connection (16 MiB) for OOC predictability.
SQLITE_CACHE_KB = -16000

#: Smaller SQLite page cache for immutable multi-segment stores (8 MiB per reader).
SQLITE_IMMUTABLE_CACHE_KB = -8000

#: Maximum idle read connections kept in the bounded reader pool (cgroup-aware).
MAX_READ_POOL = max(8, _effective_cpu_count())

#: Maximum row IDs materialized in RAM for a single filter before switching
#: to chunk-scoped O(chunk_rows) streaming evaluation (250k int64 = 2 MiB).
FILTER_RAM_ROWS = 250_000

#: Upper row bound for single-step C ``group_concat`` aggregation (~2.5 MiB CSV),
#: avoiding per-row Python GIL thrashing in multi-threaded SQLite reads.
_GROUP_CONCAT_MAX_ROWS = 250_000

#: Rows migrated per page when auto-upgrading a v1 database to v2 (O(1) RAM).
MIGRATE_PAGE_SIZE = 5000

#: SQLite expression returning current Unix timestamp with millisecond precision.
_NOW_SQL = "(julianday('now') - 2440587.5) * 86400.0"

LOCAL_FILESYSTEMS = frozenset({
    "apfs", "bcachefs", "btrfs", "exfat", "ext2", "ext3", "ext4", "f2fs",
    "hfs", "hfsplus", "jfs", "msdos", "nilfs2", "ntfs", "ntfs3", "overlay",
    "ramfs", "reiserfs", "tmpfs", "ufs", "vfat", "xfs", "zfs",
})

SHARED_STORAGE_VARIABLE = "MINIVECTORDB_SHARED_STORAGE"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

BUSY_TIMEOUT_SECONDS = 30.0
SLOT_REUSE_DELAY_SECONDS = 300.0

OPERATORS = (
    "$eq", "$ne",
    "$ieq", "$ine",
    "$gt", "$gte", "$lt", "$lte",
    "$igt", "$igte", "$ilt", "$ilte",
    "$in", "$nin",
    "$iin", "$inin",
    "$contains", "$icontains",
    "$exists",
    "$case_sensitive",
)

_COMPARISONS = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
_CI_COMPARISONS = {"$igt": ">", "$igte": ">=", "$ilt": "<", "$ilte": "<="}
_CASE_INSENSITIVE_MAP = {
    "$eq": "$ieq",
    "$ne": "$ine",
    "$gt": "$igt",
    "$gte": "$igte",
    "$lt": "$ilt",
    "$lte": "$ilte",
    "$in": "$iin",
    "$nin": "$inin",
    "$contains": "$icontains",
}


def synchronized(method):
    """Serialize write-connection use, so threads never interleave statements."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)

    return wrapper


def _normalize_dict_keys(value: Any) -> Any:
    """Recursively coerce nested dict keys to str so sort_keys matches post-JSON order."""
    if isinstance(value, dict):
        return {str(k): _normalize_dict_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_dict_keys(v) for v in value]
    if isinstance(value, tuple):
        return [_normalize_dict_keys(v) for v in value]
    return value


def encode(value: Any) -> str:
    """JSON-encode a value so equality and ordering are type-aware."""
    t = type(value)
    if t is int:
        return str(value)
    if t is str:
        if value.isascii() and '"' not in value and "\\" not in value and value.isprintable():
            return f'"{value}"'
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float):
        if value == 0.0:
            return "0.0"  # -0.0 and 0.0 (including float subclasses) keep one spelling
        if t is float and math.isfinite(value):
            return repr(value)
        return json.dumps(float(value))
    if t is bool:
        return "true" if value else "false"
    if value is None:
        return "null"
    try:
        if t is dict:
            # Coerce any non-string keys to str before sorting so pre- and post-JSON
            # round-trip encodings (e.g. {10: "a", 2: "b"}) stay 100% identical.
            if any(type(k) is not str for k in value) or any(
                isinstance(v, (dict, list, tuple)) for v in value.values()
            ):
                value = _normalize_dict_keys(value)
        elif t in (list, tuple):
            if any(isinstance(v, (dict, list, tuple)) for v in value):
                value = _normalize_dict_keys(value)
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError as error:
        raise ValueError(
            f"Ids and metadata values must be JSON-encodable, got {type(value).__name__}: {error}"
        ) from error


def decode(value: str) -> Any:
    return json.loads(value)


def _numeric(value: Any) -> Optional[float]:
    """Convert numeric values to IEEE-754 float64 for SQLite ``REAL`` ordering.

    Preserves ``+inf``/``-inf`` (natively ordered by SQLite's ``REAL`` B-tree)
    and clamps huge overflowing integers to ``±inf`` (consistent with float64
    ordering). Returns ``None`` for booleans, non-numbers, and ``NaN``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:
        return float("inf") if value > 0 else float("-inf")
    return None if math.isnan(f) else f


def filesystem_type(path: str) -> str:
    """The filesystem type ``path`` sits on, or ``""`` when it cannot be told."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as mounts:
            entries = [line.split() for line in mounts]
    except OSError:  # pragma: no cover - not Linux
        return ""

    target = os.path.realpath(path)
    best_point, best_type = "", ""
    for fields in entries:
        if "-" not in fields:
            continue  # pragma: no cover - unexpected mountinfo format
        separator = fields.index("-")
        mount_point, mount_type = fields[4], fields[separator + 1]
        if (target == mount_point or target.startswith(mount_point.rstrip("/") + "/")) and len(
            mount_point
        ) >= len(best_point):
            best_point, best_type = mount_point, mount_type
    return best_type


def environment_override() -> Optional[bool]:
    """The value of ``MINIVECTORDB_SHARED_STORAGE``, or ``None`` if unset."""
    value = os.environ.get(SHARED_STORAGE_VARIABLE, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def is_network_storage(path: str) -> bool:
    """Whether ``path`` may be reachable from more than one machine."""
    filesystem = filesystem_type(path)
    if not filesystem:
        return not _looks_like_a_single_machine()
    return filesystem not in LOCAL_FILESYSTEMS


def _looks_like_a_single_machine() -> bool:
    return not os.path.exists("/proc/self/mountinfo")


class _OversizedResult(Exception):
    """Internal signal when a bounded filter query exceeds ``FILTER_RAM_ROWS``."""


@dataclass
class _RowSet:
    """Compact signed row set: ``negated=False`` means include, ``True`` means exclude."""

    rows: np.ndarray
    negated: bool = False


@dataclass
class FilterPlan:
    """Bounded-memory plan for applying metadata filters to a vector scan."""

    mode: str
    rows: Optional[np.ndarray] = None
    chunk_mask: Optional[Callable[[int, int], np.ndarray]] = None


def _intersect_sets(a: _RowSet, b: _RowSet, limit: Optional[int] = FILTER_RAM_ROWS) -> _RowSet:
    if not a.negated and not b.negated:
        return _RowSet(np.intersect1d(a.rows, b.rows, assume_unique=True), False)
    if not a.negated and b.negated:
        return _RowSet(np.setdiff1d(a.rows, b.rows, assume_unique=True), False)
    if a.negated and not b.negated:
        return _RowSet(np.setdiff1d(b.rows, a.rows, assume_unique=True), False)
    merged = np.union1d(a.rows, b.rows)
    if limit is not None and merged.size > limit:
        raise _OversizedResult()
    return _RowSet(merged, True)


def _union_sets(a: _RowSet, b: _RowSet, limit: Optional[int] = FILTER_RAM_ROWS) -> _RowSet:
    if not a.negated and not b.negated:
        merged = np.union1d(a.rows, b.rows)
        if limit is not None and merged.size > limit:
            raise _OversizedResult()
        return _RowSet(merged, False)
    if a.negated and not b.negated:
        return _RowSet(np.setdiff1d(a.rows, b.rows, assume_unique=True), True)
    if not a.negated and b.negated:
        return _RowSet(np.setdiff1d(b.rows, a.rows, assume_unique=True), True)
    return _RowSet(np.intersect1d(a.rows, b.rows, assume_unique=True), True)


def _as_clauses(filters: Any) -> List[Dict[str, Any]]:
    """Validate and normalize a dict / list of dicts / ``None`` into non-empty dicts."""
    if filters is None:
        return []
    if isinstance(filters, dict):
        return [filters] if filters else []
    if isinstance(filters, (list, tuple)):
        clauses: List[Dict[str, Any]] = []
        for item in filters:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Filter clauses must be dictionaries, got {type(item).__name__}."
                )
            if item:
                clauses.append(item)
        return clauses
    raise ValueError(
        f"Filters must be a dictionary, a list of dictionaries, or None; got {type(filters).__name__}."
    )


def validate_filter_tree(metadata_filter: Any, exclude_filter: Any, or_filters: Any) -> None:
    """Validate filter structure, keys, operators, and operand types eagerly."""
    for group in (metadata_filter, or_filters, exclude_filter):
        for clause in _as_clauses(group):
            for key, condition in clause.items():
                if not isinstance(key, str):
                    raise ValueError(f"Filter keys must be strings, got {type(key).__name__}.")
                if not isinstance(condition, dict):
                    if not isinstance(condition, str):
                        encode(condition)
                    continue
                if not condition:
                    raise ValueError(f"Empty operator document for key {key!r}.")
                has_op = False
                for op, operand in condition.items():
                    if op == "$case_sensitive":
                        if not isinstance(operand, bool):
                            raise ValueError(
                                f"$case_sensitive must be a bool, got {type(operand).__name__}."
                            )
                    else:
                        if op not in OPERATORS:
                            raise ValueError(
                                f"Invalid operator: {op}. Expected one of {', '.join(OPERATORS)}"
                            )
                        has_op = True
                        if op == "$exists":
                            if not isinstance(operand, bool):
                                raise ValueError(
                                    f"$exists operand must be a bool, got {type(operand).__name__}."
                                )
                        elif op in ("$in", "$nin", "$iin", "$inin"):
                            items = operand if isinstance(operand, (list, tuple, set)) else [operand]
                            for v in items:
                                if not isinstance(v, str):
                                    encode(v)
                        else:
                            if not isinstance(operand, str):
                                encode(operand)
                if not has_op:
                    raise ValueError(f"Empty operator document for key {key!r}.")


def _multi_insert(
    conn: sqlite3.Connection,
    sql_prefix: str,
    n_cols: int,
    rows: Sequence[Tuple[Any, ...]],
) -> None:
    """Insert many rows with multi-row ``VALUES`` batches (<= 900 bind params/stmt).

    Avoids CPython ``executemany`` per-row GIL release/acquire convoying under
    concurrent readers while staying below SQLite's historical 999-parameter limit.
    """
    if not rows:
        return
    max_rows = max(1, 900 // n_cols)
    one = "(" + ",".join("?" * n_cols) + ")"
    total = len(rows)
    for start in range(0, total, max_rows):
        chunk = rows[start : start + max_rows]
        ph = ",".join([one] * len(chunk))
        flat = [v for r in chunk for v in r]
        conn.execute(f"{sql_prefix} VALUES {ph}", flat)


def _sqlite_ro_uri(path: str, *, immutable: bool = False) -> str:
    """Build an RFC-compliant SQLite read-only file URI so reads never create deleted files.

    When ``immutable=True``, sets ``immutable=1`` so SQLite acquires zero
    filesystem locks (``fcntl``) and ignores journals — safe on NFSv3 ``nolock``,
    CIFS, FUSE, and read-only (``ROX``) mounts for immutable segment files.
    """
    abs_path = os.path.abspath(path).replace("\\", "/")
    if not abs_path.startswith("/"):
        abs_path = "/" + abs_path
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return f"file:{url_quote(abs_path, safe='/:')}{suffix}"


def _close_pool_and_conns(conns: List[sqlite3.Connection], rpool: queue.LifoQueue) -> None:
    while True:
        try:
            c = rpool.get_nowait()
        except queue.Empty:
            break
        try:
            c.close()
        except sqlite3.Error:  # pragma: no cover
            pass
    for c in conns:
        try:
            c.close()
        except sqlite3.Error:  # pragma: no cover
            pass
    conns.clear()


class MetadataStore:
    """Row identifiers, metadata documents and the v2 covering metadata index."""

    def __init__(
        self,
        path: str,
        shared_storage: Optional[bool] = None,
        *,
        immutable: bool = False,
    ):
        self.path = path
        self.lock = threading.RLock()
        self._version_lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self._immutable = bool(immutable)
        self._requested_shared = environment_override() if shared_storage is None else shared_storage
        self.shared_storage = bool(immutable)
        self.journal_mode = "IMMUTABLE" if immutable else "DELETE"
        self._local_version = 0
        self._pid = os.getpid()
        self._closed = False
        self._in_tx = threading.local()
        self._read_pool: queue.LifoQueue = queue.LifoQueue(maxsize=MAX_READ_POOL)

        if self._immutable:
            self._conn = self._open_raw_connection(cache_kb=-64, read_only=True)
            self._version_conn = self._conn
            self._open_connections: List[sqlite3.Connection] = [self._conn]
        else:
            self._conn = self._connect()
            try:
                self._version_conn = self._open_raw_connection(cache_kb=-64, read_only=True)
            except BaseException:
                self._conn.close()
                raise
            self._open_connections = [self._conn, self._version_conn]
        self._finalizer = weakref.finalize(
            self, _close_pool_and_conns, self._open_connections, self._read_pool
        )

    def _open_raw_connection(
        self, cache_kb: Optional[int] = None, *, read_only: bool = False
    ) -> sqlite3.Connection:
        if cache_kb is None:
            cache_kb = SQLITE_IMMUTABLE_CACHE_KB if self._immutable else SQLITE_CACHE_KB
        if read_only or self._immutable:
            connection = sqlite3.connect(
                _sqlite_ro_uri(self.path, immutable=self._immutable),
                uri=True,
                check_same_thread=False,
                timeout=BUSY_TIMEOUT_SECONDS,
                isolation_level=None,
            )
        else:
            connection = sqlite3.connect(
                self.path,
                check_same_thread=False,
                timeout=BUSY_TIMEOUT_SECONDS,
                isolation_level=None,
            )
        try:
            if not self._immutable:
                connection.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT_SECONDS * 1000)}")
            connection.execute(f"PRAGMA cache_size = {cache_kb}")
            connection.execute("PRAGMA temp_store = MEMORY")
            return connection
        except BaseException:
            connection.close()
            raise

    def _connect(self) -> sqlite3.Connection:
        connection = self._open_raw_connection()
        try:
            # 1. Determine storage mode & enforce journal/WAL safety BEFORE ANY WRITES.
            has_config = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'config'"
            ).fetchone()
            stored_shared: Optional[bool] = None
            if has_config:
                row = connection.execute(
                    "SELECT value FROM config WHERE key = 'shared_storage'"
                ).fetchone()
                stored_shared = decode(row[0]) if row else None

            if self._requested_shared is not None:
                self.shared_storage = self._requested_shared
            elif stored_shared is not None:
                self.shared_storage = stored_shared
            else:
                self.shared_storage = is_network_storage(os.path.dirname(self.path) or ".")

            desired_mode = "TRUNCATE" if self.shared_storage else "WAL"
            try:
                connection.execute(f"PRAGMA journal_mode = {desired_mode}")
            except sqlite3.OperationalError:
                pass  # held by another connection or read-only mount; checked below
            try:
                connection.execute(
                    "PRAGMA synchronous = FULL" if self.shared_storage else "PRAGMA synchronous = NORMAL"
                )
            except sqlite3.OperationalError:
                pass
            self.journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0].upper()
            if self.shared_storage and self.journal_mode == "WAL":
                raise RuntimeError(
                    f"{self.path} is on shared storage but is open in write-ahead log mode, "
                    "which does not work between machines. Close every process using this "
                    "database, then open it again."
                )

            # 2. Safe to create/auto-migrate schema & record shared_storage now.
            self._init_or_migrate_schema(connection, stored_shared)
            return connection
        except BaseException:
            connection.close()
            raise

    def _init_or_migrate_schema(
        self, connection: sqlite3.Connection, stored_shared: Optional[bool]
    ) -> None:
        """Create v2 tables on a new DB, or auto-migrate a v1 DB in O(1) RAM."""
        has_config = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'config'"
        ).fetchone()
        if has_config:
            ver_row = connection.execute(
                "SELECT value FROM config WHERE key = 'schema_version'"
            ).fetchone()
            if ver_row is not None:
                ver = decode(ver_row[0])
                if ver > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"{self.path} uses schema version {ver}, which is newer than "
                        f"supported version {SCHEMA_VERSION}. Upgrade minivectordb-ooc."
                    )
                if ver == SCHEMA_VERSION and stored_shared == self.shared_storage:
                    return

        connection.execute("BEGIN IMMEDIATE")
        try:
            for stmt in BASE_SCHEMA.strip().split(";"):
                s = stmt.strip()
                if s:
                    connection.execute(s)

            cur_shared_row = connection.execute(
                "SELECT value FROM config WHERE key = 'shared_storage'"
            ).fetchone()
            cur_shared = decode(cur_shared_row[0]) if cur_shared_row else None
            if self._requested_shared is None and cur_shared is not None:
                self.shared_storage = cur_shared
            elif cur_shared != self.shared_storage:
                connection.execute(
                    "INSERT INTO config (key, value) VALUES ('shared_storage', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (encode(self.shared_storage),),
                )

            ver_row = connection.execute(
                "SELECT value FROM config WHERE key = 'schema_version'"
            ).fetchone()
            cur_ver = decode(ver_row[0]) if ver_row is not None else None
            if cur_ver is not None and cur_ver > SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} uses schema version {cur_ver}, which is newer than "
                    f"supported version {SCHEMA_VERSION}. Upgrade minivectordb-ooc."
                )

            if cur_ver != SCHEMA_VERSION:
                has_meta_index = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta_index'"
                ).fetchone()
                cols = (
                    {r[1] for r in connection.execute("PRAGMA table_info(meta_index)")}
                    if has_meta_index
                    else set()
                )
                needs_rebuild = has_meta_index is not None and not {"kind", "value_ci"}.issubset(cols)
                if needs_rebuild:
                    connection.execute("DROP TABLE meta_index")
                if not has_meta_index or needs_rebuild:
                    connection.execute(META_INDEX_V2_TABLE.strip().rstrip(";"))

                if needs_rebuild:
                    last_row: Optional[int] = None
                    while True:
                        if last_row is None:
                            page = connection.execute(
                                "SELECT row, meta FROM entries ORDER BY row ASC LIMIT ?",
                                (MIGRATE_PAGE_SIZE,),
                            ).fetchall()
                        else:
                            page = connection.execute(
                                "SELECT row, meta FROM entries WHERE row > ? ORDER BY row ASC LIMIT ?",
                                (last_row, MIGRATE_PAGE_SIZE),
                            ).fetchall()
                        if not page:
                            break
                        decoded_page = [(r, decode(m)) for r, m in page]
                        idx_rows = _index_rows(decoded_page)
                        if idx_rows:
                            _multi_insert(
                                connection,
                                "INSERT INTO meta_index (key, kind, value, value_ci, num, row)",
                                6,
                                idx_rows,
                            )
                        last_row = page[-1][0]

                # Drop all legacy index names before recreating v2 covering indexes.
                for idx_name in ("meta_index_kv", "meta_index_kci", "meta_index_kn", "meta_index_row"):
                    connection.execute(f"DROP INDEX IF EXISTS {idx_name}")
                for stmt in META_INDEX_V2_INDEXES.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        connection.execute(s)

                connection.execute(
                    "INSERT INTO config (key, value) VALUES ('schema_version', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (encode(SCHEMA_VERSION),),
                )

            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def _reset_after_fork_locked(self) -> None:
        """Reconnect cleanly in a forked child, updating ``self._pid`` LAST."""
        if self._closed:
            self._pid = os.getpid()
            return
        if self._immutable:
            new_conn = self._open_raw_connection(cache_kb=-64, read_only=True)
            new_vconn = new_conn
            new_open = [new_conn]
        else:
            new_conn = self._connect()
            try:
                new_vconn = self._open_raw_connection(cache_kb=-64, read_only=True)
            except BaseException:
                new_conn.close()
                raise
            new_open = [new_conn, new_vconn]
        new_pool: queue.LifoQueue = queue.LifoQueue(maxsize=MAX_READ_POOL)

        self._local_version = 0
        self._in_tx = threading.local()
        self._read_pool = new_pool
        self._conn = new_conn
        self._version_conn = new_vconn
        self._open_connections[:] = new_open
        self._finalizer.detach()
        self._finalizer = weakref.finalize(
            self, _close_pool_and_conns, self._open_connections, self._read_pool
        )
        # Update _pid LAST so racing child threads cannot observe half-reset handles.
        self._pid = os.getpid()

    @property
    def conn(self) -> sqlite3.Connection:
        """The write connection, reopened if this process inherited it from a fork."""
        if os.getpid() != self._pid:
            with self.lock, self._version_lock, self._pool_lock:
                if os.getpid() != self._pid:
                    self._reset_after_fork_locked()
        return self._conn

    @contextmanager
    def _checkout_read_conn(self) -> Iterator[sqlite3.Connection]:
        """Borrow an isolated read-only connection from the bounded pool."""
        _ = self.conn  # handle fork first
        if getattr(self._in_tx, "depth", 0) > 0:
            yield self._conn
            return

        active = getattr(self._in_tx, "read_conn", None)
        if active is not None:
            yield active
            return

        with self._pool_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed MetadataStore.")
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = self._read_pool.get_nowait()
        except queue.Empty:
            conn = self._open_raw_connection(read_only=True)
            with self._pool_lock:
                if self._closed:
                    conn.close()
                    raise sqlite3.ProgrammingError("Cannot operate on a closed MetadataStore.")

        self._in_tx.read_conn = conn
        try:
            yield conn
        finally:
            self._in_tx.read_conn = None
            # Never return a connection with an open transaction back to the pool.
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            returned = False
            if not conn.in_transaction:
                with self._pool_lock:
                    if not self._closed:
                        try:
                            self._read_pool.put_nowait(conn)
                            returned = True
                        except queue.Full:
                            pass
            if not returned:
                try:
                    conn.close()
                except sqlite3.Error:  # pragma: no cover
                    pass

    @contextmanager
    def read_snapshot(self) -> Iterator[sqlite3.Connection]:
        """Hold a consistent SQLite ``BEGIN DEFERRED`` read snapshot on one connection."""
        with self._checkout_read_conn() as c:
            if self._immutable or getattr(self._in_tx, "depth", 0) > 0 or c.in_transaction:
                yield c
                return
            c.execute("BEGIN DEFERRED")
            try:
                yield c
            finally:
                if c.in_transaction:
                    c.execute("ROLLBACK")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Hold the cross-process write lock for the duration of the block."""
        with self.lock:
            connection = self.conn
            depth = getattr(self._in_tx, "depth", 0)
            if depth == 0:
                connection.execute("BEGIN IMMEDIATE")
            else:
                connection.execute(f"SAVEPOINT sp_{depth}")
            self._in_tx.depth = depth + 1
            try:
                yield connection
            except BaseException:
                self._in_tx.depth = depth
                if depth == 0:
                    if connection.in_transaction:
                        connection.execute("ROLLBACK")
                else:
                    if connection.in_transaction:
                        connection.execute(f"ROLLBACK TO SAVEPOINT sp_{depth}")
                        connection.execute(f"RELEASE SAVEPOINT sp_{depth}")
                raise
            else:
                self._in_tx.depth = depth
                if depth == 0:
                    try:
                        connection.execute("COMMIT")
                    except BaseException:
                        if connection.in_transaction:
                            connection.execute("ROLLBACK")
                        raise
                    self._local_version += 1
                else:
                    connection.execute(f"RELEASE SAVEPOINT sp_{depth}")

    def version(self) -> Tuple[int, int]:
        """Process-wide consistent version tuple ``(data_version, local_version)``."""
        _ = self.conn  # handle fork first
        with self._version_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed MetadataStore.")
            dv = self._version_conn.execute("PRAGMA data_version").fetchone()[0]
            return dv, self._local_version

    # -- config ------------------------------------------------------------

    def get_config(self, key: str) -> Optional[Any]:
        with self._checkout_read_conn() as c:
            row = c.execute("SELECT value FROM config WHERE key = ?", (key,)).fetchone()
            return decode(row[0]) if row else None

    @synchronized
    def set_config(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO config (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, encode(value)),
        )

    @synchronized
    def set_config_if_absent(self, key: str, value: Any) -> Any:
        """Set ``key`` only if absent, returning the winning value in the DB."""
        self.conn.execute(
            "INSERT OR IGNORE INTO config (key, value) VALUES (?, ?)",
            (key, encode(value)),
        )
        row = self.conn.execute("SELECT value FROM config WHERE key = ?", (key,)).fetchone()
        return decode(row[0])

    # -- rows --------------------------------------------------------------

    def count(self) -> int:
        with self._checkout_read_conn() as c:
            return c.execute("SELECT COUNT(*) FROM entries").fetchone()[0]

    def row_bound(self) -> int:
        """One past the highest row ever allocated."""
        return self.get_config("row_bound") or 0

    @synchronized
    def allocate_rows(self, count: int, reuse_delay: float = SLOT_REUSE_DELAY_SECONDS) -> List[int]:
        """Hand out row slots, reusing eligible slots via ``free_rows_freed_at`` index."""
        reused = [
            r
            for (r,) in self.conn.execute(
                f"SELECT row FROM free_rows WHERE freed_at <= {_NOW_SQL} - ? ORDER BY freed_at ASC, row ASC LIMIT ?",
                (float(reuse_delay), count),
            )
        ]
        if reused:
            for chunk in _chunks(reused, 512):
                placeholders = ",".join("?" * len(chunk))
                self.conn.execute(f"DELETE FROM free_rows WHERE row IN ({placeholders})", chunk)
            # Every slot reuse overwrites an existing vectors.bin offset; bump
            # layout_version inside this transaction so concurrent readers
            # detect ABA/torn/stale-NFS reads deterministically.
            self.bump_layout_version()
        bound = self.row_bound()
        fresh = list(range(bound, bound + count - len(reused)))
        if fresh:
            self.set_config("row_bound", fresh[-1] + 1)
        return reused + fresh

    def contains(self, uid: Any) -> bool:
        with self._checkout_read_conn() as c:
            return c.execute("SELECT 1 FROM entries WHERE uid = ?", (encode(uid),)).fetchone() is not None

    def existing_uids(self, uids: Sequence[Any], *, pre_encoded: bool = False) -> set:
        found = set()
        encoded_list = list(uids) if pre_encoded else [encode(u) for u in uids]
        with self._checkout_read_conn() as c:
            for chunk in _chunks(encoded_list, 512):
                placeholders = ",".join("?" * len(chunk))
                rows = c.execute(f"SELECT uid FROM entries WHERE uid IN ({placeholders})", chunk)
                found.update(r[0] for r in rows)
        return found

    def row_for(self, uid: Any) -> Optional[int]:
        with self._checkout_read_conn() as c:
            row = c.execute("SELECT row FROM entries WHERE uid = ?", (encode(uid),)).fetchone()
            return row[0] if row else None

    @synchronized
    def add(
        self,
        records: Sequence[Tuple[int, Any, Dict[str, Any]]],
        *,
        pre_encoded_uids: Optional[Sequence[str]] = None,
    ) -> None:
        """Insert ``(row, uid, metadata)`` records and index their metadata in bounded chunks."""
        batch_size = 5000
        total = len(records)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            slice_rec = records[start:end]
            if pre_encoded_uids is not None:
                enc_uids = list(pre_encoded_uids[start:end])
                entry_rows = [
                    (row, uid_enc, encode(meta))
                    for (row, _, meta), uid_enc in zip(slice_rec, enc_uids)
                ]
            else:
                enc_uids = [encode(uid) for _, uid, _ in slice_rec]
                entry_rows = [
                    (row, uid_enc, encode(meta))
                    for (row, _, meta), uid_enc in zip(slice_rec, enc_uids)
                ]
            c_start = 0
            max_rows = 300
            try:
                for c_start in range(0, len(entry_rows), max_rows):
                    chunk = entry_rows[c_start : c_start + max_rows]
                    _multi_insert(self.conn, "INSERT INTO entries (row, uid, meta)", 3, chunk)
            except sqlite3.IntegrityError as error:
                failing_uids = enc_uids[c_start : c_start + max_rows]
                prior_uids = (
                    set(pre_encoded_uids[: start + c_start])
                    if pre_encoded_uids is not None
                    else {encode(uid) for _, uid, _ in records[: start + c_start]}
                )
                seen = set(prior_uids)
                dup = None
                for u in failing_uids:
                    if u in seen:
                        dup = u
                        break
                    seen.add(u)
                if dup is not None:
                    raise ValueError(f"Unique ID already exists: {dup}") from error
                clashing = self.existing_uids(failing_uids, pre_encoded=True) - prior_uids
                raise ValueError(
                    f"Unique ID already exists: {sorted(clashing)[0] if clashing else error}"
                ) from error
            index_rows = _index_rows([(row, meta) for row, _, meta in slice_rec])
            if index_rows:
                _multi_insert(
                    self.conn,
                    "INSERT INTO meta_index (key, kind, value, value_ci, num, row)",
                    6,
                    index_rows,
                )

    def metadata_for(self, uid: Any) -> Optional[Dict[str, Any]]:
        with self._checkout_read_conn() as c:
            row = c.execute("SELECT meta FROM entries WHERE uid = ?", (encode(uid),)).fetchone()
            return decode(row[0]) if row else None

    def rows_for(self, uids: Sequence[Any], *, pre_encoded: bool = False) -> Dict[str, int]:
        found: Dict[str, int] = {}
        encoded_list = list(uids) if pre_encoded else [encode(u) for u in uids]
        with self._checkout_read_conn() as c:
            for chunk in _chunks(encoded_list, 512):
                placeholders = ",".join("?" * len(chunk))
                rows = c.execute(f"SELECT uid, row FROM entries WHERE uid IN ({placeholders})", chunk)
                found.update((uid, row) for uid, row in rows)
        return found

    @synchronized
    def replace_metadata(self, records: Sequence[Tuple[int, Dict[str, Any]]]) -> None:
        if not records:
            return
        batch_size = 5000
        total = len(records)
        for start in range(0, total, batch_size):
            slice_rec = records[start : min(start + batch_size, total)]
            rows = [row for row, _ in slice_rec]
            for chunk in _chunks(rows, 512):
                placeholders = ",".join("?" * len(chunk))
                self.conn.execute(f"DELETE FROM meta_index WHERE row IN ({placeholders})", chunk)
            self.conn.executemany(
                "UPDATE entries SET meta = ? WHERE row = ?",
                [(encode(meta), row) for row, meta in slice_rec],
            )
            index_rows = _index_rows(slice_rec)
            if index_rows:
                _multi_insert(
                    self.conn,
                    "INSERT INTO meta_index (key, kind, value, value_ci, num, row)",
                    6,
                    index_rows,
                )

    @synchronized
    def move_rows(self, moves: Sequence[Tuple[int, int]]) -> None:
        if not moves:
            return
        pairs = [(new, old) for old, new in moves]
        self.conn.executemany("UPDATE entries SET row = ? WHERE row = ?", pairs)
        self.conn.executemany("UPDATE meta_index SET row = ? WHERE row = ?", pairs)

    @synchronized
    def relocate(self, moves: Sequence[Tuple[int, int]]) -> None:
        if not moves:
            return
        self.move_rows(moves)
        olds = [old for old, _ in moves]
        for chunk in _chunks(olds, 512):
            ph = ",".join(f"(?, {_NOW_SQL})" for _ in chunk)
            self.conn.execute(
                f"INSERT OR IGNORE INTO free_rows (row, freed_at) VALUES {ph}",
                chunk,
            )

    @synchronized
    def next_compact_batch(self, live: int, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        targets = [
            r[0]
            for r in self.conn.execute(
                "SELECT row FROM free_rows WHERE row < ? ORDER BY row ASC LIMIT ?",
                (live, batch_size),
            )
        ]
        if not targets:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        sources = [
            r[0]
            for r in self.conn.execute(
                "SELECT row FROM entries WHERE row >= ? ORDER BY row DESC LIMIT ?",
                (live, len(targets)),
            )
        ]
        width = min(len(targets), len(sources))
        if width == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        return np.asarray(sources[:width], dtype=np.int64), np.asarray(targets[:width], dtype=np.int64)

    @synchronized
    def apply_compact_batch(self, sources: np.ndarray, targets: np.ndarray) -> None:
        if sources.size == 0:
            return
        pairs = list(zip(targets.tolist(), sources.tolist()))
        self.conn.executemany("UPDATE entries SET row = ? WHERE row = ?", pairs)
        self.conn.executemany("UPDATE meta_index SET row = ? WHERE row = ?", pairs)
        for chunk in _chunks(targets.tolist(), 512):
            placeholders = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM free_rows WHERE row IN ({placeholders})", chunk)

    @synchronized
    def reset_free_rows(self, row_bound: int) -> None:
        self.conn.execute("DELETE FROM free_rows")
        self.set_config("row_bound", row_bound)

    def layout_version(self) -> int:
        return self.get_config("layout_version") or 0

    @synchronized
    def bump_layout_version(self) -> None:
        row = self.conn.execute("SELECT value FROM config WHERE key = 'layout_version'").fetchone()
        current = decode(row[0]) if row else 0
        self.set_config("layout_version", current + 1)

    @synchronized
    def remove(self, uids: Sequence[Any], *, pre_encoded: bool = False) -> List[int]:
        rows: List[int] = []
        encoded_list = list(uids) if pre_encoded else [encode(u) for u in uids]
        for chunk in _chunks(encoded_list, 512):
            placeholders = ",".join("?" * len(chunk))
            rows.extend(
                r[0]
                for r in self.conn.execute(
                    f"SELECT row FROM entries WHERE uid IN ({placeholders})", chunk
                )
            )
            self.conn.execute(f"DELETE FROM entries WHERE uid IN ({placeholders})", chunk)
        for chunk in _chunks(rows, 512):
            placeholders = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM meta_index WHERE row IN ({placeholders})", chunk)
            ph_free = ",".join(f"(?, {_NOW_SQL})" for _ in chunk)
            self.conn.execute(
                f"INSERT OR IGNORE INTO free_rows (row, freed_at) VALUES {ph_free}",
                chunk,
            )
        return rows

    def fetch(self, rows: Sequence[int]) -> Dict[int, Tuple[Any, Dict[str, Any]]]:
        found: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
        with self._checkout_read_conn() as c:
            for chunk in _chunks(list(rows), 512):
                placeholders = ",".join("?" * len(chunk))
                for row, uid, meta in c.execute(
                    f"SELECT row, uid, meta FROM entries WHERE row IN ({placeholders})", chunk
                ):
                    found[row] = (decode(uid), decode(meta))
        return found

    def iter_entries(self, page_size: int = 1000) -> Iterable[Tuple[int, Any, Dict[str, Any]]]:
        last_uid = ""
        while True:
            with self._checkout_read_conn() as c:
                page = c.execute(
                    "SELECT row, uid, meta FROM entries WHERE uid > ? ORDER BY uid LIMIT ?",
                    (last_uid, page_size),
                ).fetchall()
            if not page:
                return
            for row, uid, meta in page:
                yield row, decode(uid), decode(meta)
            last_uid = page[-1][1]

    def has_free_rows(self) -> bool:
        with self._checkout_read_conn() as c:
            return c.execute("SELECT 1 FROM free_rows LIMIT 1").fetchone() is not None

    def free_rows(self) -> np.ndarray:
        with self._checkout_read_conn() as c:
            rows = c.execute("SELECT row FROM free_rows ORDER BY row ASC").fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64)
        return np.fromiter(map(itemgetter(0), rows), dtype=np.int64, count=len(rows))

    def free_rows_in_range(self, start: int, end: int) -> np.ndarray:
        if end <= start:
            return np.empty(0, dtype=np.int64)
        if (end - start) <= _GROUP_CONCAT_MAX_ROWS:
            try:
                with self._checkout_read_conn() as c:
                    csv = c.execute(
                        "SELECT group_concat(row, ',') FROM free_rows WHERE row >= ? AND row < ?",
                        (start, end),
                    ).fetchone()[0]
                if not csv:
                    return np.empty(0, dtype=np.int64)
                return np.fromstring(csv, dtype=np.int64, sep=",")
            except sqlite3.DataError:
                pass
        with self._checkout_read_conn() as c:
            rows = c.execute(
                "SELECT row FROM free_rows WHERE row >= ? AND row < ?",
                (start, end),
            ).fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64)
        return np.fromiter(map(itemgetter(0), rows), dtype=np.int64, count=len(rows))

    def all_rows(self) -> np.ndarray:
        with self._checkout_read_conn() as c:
            rows = c.execute("SELECT row FROM entries ORDER BY row ASC").fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64)
        return np.fromiter(map(itemgetter(0), rows), dtype=np.int64, count=len(rows))

    # -- filtering (bounded memory + v2 covering indexes + CI support) -----

    def _query_bounded(
        self,
        sql: str,
        params: Sequence[Any],
        *,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        if row_range is not None:
            if row_range[1] <= row_range[0]:
                return np.empty(0, dtype=np.int64)
            sql = f"{sql} AND row >= ? AND row < ?"
            params = [*params, row_range[0], row_range[1]]

        # Fast path: aggregate matching row IDs in C inside a single sqlite3_step()
        # so multi-threaded readers avoid per-row GIL release/acquire convoying.
        # Memory is strictly bounded via LIMIT inside the subquery or bounded row_range.
        use_group_concat = (
            (limit is not None and 0 <= limit <= _GROUP_CONCAT_MAX_ROWS)
            or (
                limit is None
                and row_range is not None
                and (row_range[1] - row_range[0]) <= _GROUP_CONCAT_MAX_ROWS
            )
        )
        if use_group_concat:
            if limit is not None:
                agg_sql = f"SELECT COUNT(*), group_concat(row, ',') FROM ({sql} LIMIT ?)"
                agg_params: Sequence[Any] = [*params, limit + 1]
            else:
                agg_sql = f"SELECT COUNT(*), group_concat(row, ',') FROM ({sql})"
                agg_params = params
            try:
                with self._checkout_read_conn() as c:
                    cnt, csv = c.execute(agg_sql, agg_params).fetchone()
                if limit is not None and cnt > limit:
                    raise _OversizedResult()
                if not cnt or not csv:
                    return np.empty(0, dtype=np.int64)
                arr = np.fromstring(csv, dtype=np.int64, sep=",")
                arr.sort()
                return arr
            except sqlite3.DataError:
                pass  # fallback to streaming fetchmany if SQLITE_MAX_LENGTH is customized low

        with self._checkout_read_conn() as c:
            cur = c.execute(sql, params)
            if limit is None:
                rows = cur.fetchall()
                if not rows:
                    return np.empty(0, dtype=np.int64)
                return np.unique(np.fromiter(map(itemgetter(0), rows), dtype=np.int64, count=len(rows)))

            parts: List[np.ndarray] = []
            total = 0
            while True:
                batch = cur.fetchmany(4096)
                if not batch:
                    break
                total += len(batch)
                if total > limit:
                    cur.close()
                    raise _OversizedResult()
                parts.append(np.fromiter(map(itemgetter(0), batch), dtype=np.int64, count=len(batch)))
        if not parts:
            return np.empty(0, dtype=np.int64)
        combined = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return np.unique(combined)

    def _eq_rows(
        self,
        key: str,
        operand: Any,
        *,
        case_sensitive: bool = True,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        if isinstance(operand, str):
            if case_sensitive:
                return self._query_bounded(
                    f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind IN ({KIND_STR_SCALAR}, {KIND_STR_LIST}) AND value = ?",
                    (key, operand),
                    limit=limit,
                    row_range=row_range,
                )
            return self._query_bounded(
                f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind IN ({KIND_STR_SCALAR}, {KIND_STR_LIST}) AND value_ci = ?",
                (key, operand.casefold()),
                limit=limit,
                row_range=row_range,
            )
        return self._query_bounded(
            f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind IN ({KIND_JSON_SCALAR}, {KIND_JSON_LIST}) AND value = ?",
            (key, encode(operand)),
            limit=limit,
            row_range=row_range,
        )

    def _in_rows(
        self,
        key: str,
        operand: Any,
        *,
        case_sensitive: bool = True,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        values = list(operand) if isinstance(operand, (list, tuple, set)) else [operand]
        if not values:
            return np.empty(0, dtype=np.int64)
        str_vals = [v if case_sensitive else v.casefold() for v in values if isinstance(v, str)]
        json_vals = [encode(v) for v in values if not isinstance(v, str)]
        acc = np.empty(0, dtype=np.int64)

        def merge_chunk(chunk_rows: np.ndarray) -> None:
            nonlocal acc
            if chunk_rows.size == 0:
                return
            acc = chunk_rows if acc.size == 0 else np.union1d(acc, chunk_rows)
            if limit is not None and acc.size > limit:
                raise _OversizedResult()

        if str_vals:
            col = "value" if case_sensitive else "value_ci"
            for chunk in _chunks(list(dict.fromkeys(str_vals)), 512):
                ph = ",".join("?" * len(chunk))
                merge_chunk(
                    self._query_bounded(
                        f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind IN ({KIND_STR_SCALAR}, {KIND_STR_LIST}) AND {col} IN ({ph})",
                        [key, *chunk],
                        limit=limit,
                        row_range=row_range,
                    )
                )
        if json_vals:
            for chunk in _chunks(list(dict.fromkeys(json_vals)), 512):
                ph = ",".join("?" * len(chunk))
                merge_chunk(
                    self._query_bounded(
                        f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind IN ({KIND_JSON_SCALAR}, {KIND_JSON_LIST}) AND value IN ({ph})",
                        [key, *chunk],
                        limit=limit,
                        row_range=row_range,
                    )
                )
        return acc

    def _contains_rows(
        self,
        key: str,
        operand: Any,
        *,
        case_sensitive: bool = True,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        if not isinstance(operand, str):
            return self._query_bounded(
                f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind = {KIND_JSON_LIST} AND value = ?",
                (key, encode(operand)),
                limit=limit,
                row_range=row_range,
            )
        substr_from = "meta_index INDEXED BY meta_index_row" if row_range is not None else "meta_index"
        if case_sensitive:
            list_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind = {KIND_STR_LIST} AND value = ?",
                (key, operand),
                limit=limit,
                row_range=row_range,
            )
            str_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM {substr_from} WHERE key = ? AND kind = {KIND_STR_SCALAR} AND instr(value, ?) > 0",
                (key, operand),
                limit=limit,
                row_range=row_range,
            )
        else:
            needle = operand.casefold()
            list_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM meta_index WHERE key = ? AND kind = {KIND_STR_LIST} AND value_ci = ?",
                (key, needle),
                limit=limit,
                row_range=row_range,
            )
            str_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM {substr_from} WHERE key = ? AND kind = {KIND_STR_SCALAR} "
                "AND value_ci IS NOT NULL AND instr(value_ci, ?) > 0",
                (key, needle),
                limit=limit,
                row_range=row_range,
            )
        if list_hits.size == 0:
            return str_hits
        if str_hits.size == 0:
            return list_hits
        merged = np.union1d(list_hits, str_hits)
        if limit is not None and merged.size > limit:
            raise _OversizedResult()
        return merged

    def _range_rows(
        self,
        key: str,
        bounds: List[Tuple[str, Any, bool]],
        *,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Evaluate ordered comparisons ``(cmp_op, operand, case_sensitive)`` on one key.

        Only numbers (including IEEE-754 ``±inf`` natively ordered in SQLite
        ``REAL``) and strings are orderable; ``NaN`` and non-orderable JSON
        types (``None``, ``bool``, ``dict``, ``list``) always match nothing.
        """
        num_bounds: List[Tuple[str, float]] = []
        str_cs_bounds: List[Tuple[str, str]] = []
        str_ci_bounds: List[Tuple[str, str]] = []

        for cmp_op, operand, cs in bounds:
            number = _numeric(operand)
            if number is not None:
                num_bounds.append((cmp_op, number))
            elif isinstance(operand, str):
                if cs:
                    str_cs_bounds.append((cmp_op, operand))
                else:
                    str_ci_bounds.append((cmp_op, operand.casefold()))
            else:
                # NaN, None, bool, dict, list are not orderable -> empty result.
                return np.empty(0, dtype=np.int64)

        range_from = "meta_index INDEXED BY meta_index_row" if row_range is not None else "meta_index"
        results: Optional[np.ndarray] = None

        if num_bounds:
            # 1. Scalar numeric values: single fused covering-index range scan (supports ±inf!).
            scalar_preds = [f"num {op} ?" for op, _ in num_bounds]
            scalar_params: List[Any] = [key, *[val for _, val in num_bounds]]
            scalar_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM {range_from} WHERE key = ? AND kind = {KIND_JSON_SCALAR} "
                f"AND num IS NOT NULL AND " + " AND ".join(scalar_preds),
                scalar_params,
                limit=limit,
                row_range=row_range,
            )

            # 2. List numeric elements: intersect per bound for v1 / split-clause parity.
            list_hits: Optional[np.ndarray] = None
            for op, val in num_bounds:
                part = self._query_bounded(
                    f"SELECT DISTINCT row FROM {range_from} WHERE key = ? AND kind = {KIND_JSON_LIST} AND num IS NOT NULL AND num {op} ?",
                    (key, val),
                    limit=limit,
                    row_range=row_range,
                )
                list_hits = part if list_hits is None else np.intersect1d(list_hits, part, assume_unique=True)
                if list_hits.size == 0:
                    break

            if list_hits is None or list_hits.size == 0:
                num_hits = scalar_hits
            elif scalar_hits.size == 0:
                num_hits = list_hits
            else:
                num_hits = np.union1d(scalar_hits, list_hits)
                if limit is not None and num_hits.size > limit:
                    raise _OversizedResult()
            results = num_hits
            if results.size == 0:
                return results

        for col, kind_filter_extra, str_bounds in (
            ("value", "", str_cs_bounds),
            ("value_ci", " AND value_ci IS NOT NULL", str_ci_bounds),
        ):
            if not str_bounds:
                continue
            preds = [f"{col} {op} ?" for op, _ in str_bounds]
            params = [key, *[v for _, v in str_bounds]]
            scalar_hits = self._query_bounded(
                f"SELECT DISTINCT row FROM {range_from} WHERE key = ? AND kind = {KIND_STR_SCALAR}{kind_filter_extra} AND "
                + " AND ".join(preds),
                params,
                limit=limit,
                row_range=row_range,
            )
            list_hits = None
            for op, v in str_bounds:
                part = self._query_bounded(
                    f"SELECT DISTINCT row FROM {range_from} WHERE key = ? AND kind = {KIND_STR_LIST}{kind_filter_extra} AND {col} {op} ?",
                    (key, v),
                    limit=limit,
                    row_range=row_range,
                )
                list_hits = part if list_hits is None else np.intersect1d(list_hits, part, assume_unique=True)
                if list_hits.size == 0:
                    break
            if list_hits is None or list_hits.size == 0:
                s_hits = scalar_hits
            elif scalar_hits.size == 0:
                s_hits = list_hits
            else:
                s_hits = np.union1d(scalar_hits, list_hits)
                if limit is not None and s_hits.size > limit:
                    raise _OversizedResult()
            results = s_hits if results is None else np.intersect1d(results, s_hits, assume_unique=True)
            if results.size == 0:
                return results

        return results if results is not None else np.empty(0, dtype=np.int64)

    def _condition_set(
        self,
        key: str,
        condition: Any,
        *,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> _RowSet:
        if not isinstance(condition, dict):
            return _RowSet(self._eq_rows(key, condition, case_sensitive=True, limit=limit, row_range=row_range), False)
        if not condition:
            raise ValueError(f"Empty operator document for key {key!r}.")

        case_sensitive = True
        ops: List[Tuple[str, Any]] = []
        for op, operand in condition.items():
            if op == "$case_sensitive":
                if not isinstance(operand, bool):
                    raise ValueError(f"$case_sensitive must be a bool, got {type(operand).__name__}.")
                case_sensitive = operand
            else:
                if op not in OPERATORS:
                    raise ValueError(f"Invalid operator: {op}. Expected one of {', '.join(OPERATORS)}")
                ops.append((op, operand))
        if not ops:
            raise ValueError(f"Empty operator document for key {key!r}.")

        if not case_sensitive:
            ops = [(_CASE_INSENSITIVE_MAP.get(op, op), val) for op, val in ops]

        range_bounds: List[Tuple[str, Any, bool]] = []
        other_ops: List[Tuple[str, Any]] = []
        for op, val in ops:
            if op in _COMPARISONS:
                range_bounds.append((_COMPARISONS[op], val, True))
            elif op in _CI_COMPARISONS:
                range_bounds.append((_CI_COMPARISONS[op], val, False))
            else:
                other_ops.append((op, val))

        matched: Optional[_RowSet] = None

        def combine(rs: _RowSet) -> Optional[_RowSet]:
            nonlocal matched
            matched = rs if matched is None else _intersect_sets(matched, rs, limit=limit)
            if not matched.negated and matched.rows.size == 0:
                return matched
            return None

        if range_bounds:
            early = combine(_RowSet(self._range_rows(key, range_bounds, limit=limit, row_range=row_range), False))
            if early is not None:
                return early

        for op, operand in other_ops:
            rs = self._operator_set(key, op, operand, limit=limit, row_range=row_range)
            early = combine(rs)
            if early is not None:
                return early

        return matched  # type: ignore[return-value]

    def _operator_set(
        self,
        key: str,
        operator: str,
        operand: Any,
        *,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> _RowSet:
        if operator == "$eq":
            return _RowSet(self._eq_rows(key, operand, case_sensitive=True, limit=limit, row_range=row_range), False)
        if operator == "$ieq":
            return _RowSet(self._eq_rows(key, operand, case_sensitive=False, limit=limit, row_range=row_range), False)
        if operator == "$ne":
            return _RowSet(self._eq_rows(key, operand, case_sensitive=True, limit=limit, row_range=row_range), True)
        if operator == "$ine":
            return _RowSet(self._eq_rows(key, operand, case_sensitive=False, limit=limit, row_range=row_range), True)
        if operator == "$in":
            return _RowSet(self._in_rows(key, operand, case_sensitive=True, limit=limit, row_range=row_range), False)
        if operator == "$iin":
            return _RowSet(self._in_rows(key, operand, case_sensitive=False, limit=limit, row_range=row_range), False)
        if operator == "$nin":
            return _RowSet(self._in_rows(key, operand, case_sensitive=True, limit=limit, row_range=row_range), True)
        if operator == "$inin":
            return _RowSet(self._in_rows(key, operand, case_sensitive=False, limit=limit, row_range=row_range), True)
        if operator == "$contains":
            return _RowSet(self._contains_rows(key, operand, case_sensitive=True, limit=limit, row_range=row_range), False)
        if operator == "$icontains":
            return _RowSet(self._contains_rows(key, operand, case_sensitive=False, limit=limit, row_range=row_range), False)
        if operator == "$exists":
            exists_from = "meta_index INDEXED BY meta_index_row" if row_range is not None else "meta_index"
            present = self._query_bounded(
                f"SELECT DISTINCT row FROM {exists_from} WHERE key = ?",
                (key,),
                limit=limit,
                row_range=row_range,
            )
            return _RowSet(present, not bool(operand))
        raise ValueError(f"Invalid operator: {operator}. Expected one of {', '.join(OPERATORS)}")

    def _clause_set(
        self,
        clause: Dict[str, Any],
        *,
        limit: Optional[int] = FILTER_RAM_ROWS,
        row_range: Optional[Tuple[int, int]] = None,
    ) -> Optional[_RowSet]:
        matched: Optional[_RowSet] = None
        for key, condition in clause.items():
            rs = self._condition_set(key, condition, limit=limit, row_range=row_range)
            matched = rs if matched is None else _intersect_sets(matched, rs, limit=limit)
            if not matched.negated and matched.rows.size == 0:
                return matched
        return matched

    def _evaluate_filters(
        self,
        metadata_filter: Any,
        exclude_filter: Any,
        or_filters: Any,
        *,
        limit: Optional[int],
        row_range: Optional[Tuple[int, int]] = None,
    ) -> Optional[_RowSet]:
        matched: Optional[_RowSet] = None

        for clause in _as_clauses(metadata_filter):
            rs = self._clause_set(clause, limit=limit, row_range=row_range)
            if rs is not None:
                matched = rs if matched is None else _intersect_sets(matched, rs, limit=limit)
                if not matched.negated and matched.rows.size == 0:
                    return matched

        or_clauses = _as_clauses(or_filters)
        if or_clauses:
            or_acc: Optional[_RowSet] = None
            for clause in or_clauses:
                rs = self._clause_set(clause, limit=limit, row_range=row_range)
                if rs is not None:
                    or_acc = rs if or_acc is None else _union_sets(or_acc, rs, limit=limit)
            if or_acc is None:
                or_acc = _RowSet(np.empty(0, dtype=np.int64), False)
            matched = or_acc if matched is None else _intersect_sets(matched, or_acc, limit=limit)
            if not matched.negated and matched.rows.size == 0:
                return matched

        for clause in _as_clauses(exclude_filter):
            rs = self._clause_set(clause, limit=limit, row_range=row_range)
            if rs is None or (not rs.negated and rs.rows.size == 0):
                continue
            inverted = _RowSet(rs.rows, not rs.negated)
            matched = inverted if matched is None else _intersect_sets(matched, inverted, limit=limit)
            if not matched.negated and matched.rows.size == 0:
                return matched

        return matched

    def plan_filter(
        self,
        metadata_filter: Any = None,
        exclude_filter: Any = None,
        or_filters: Any = None,
    ) -> FilterPlan:
        """Resolve filters into a bounded-memory ``FilterPlan`` for search."""
        validate_filter_tree(metadata_filter, exclude_filter, or_filters)
        if not (_as_clauses(metadata_filter) or _as_clauses(or_filters) or _as_clauses(exclude_filter)):
            return FilterPlan(mode="all")

        try:
            with self.read_snapshot():
                rs = self._evaluate_filters(
                    metadata_filter, exclude_filter, or_filters, limit=FILTER_RAM_ROWS
                )
        except _OversizedResult:
            def chunk_mask(start: int, end: int) -> np.ndarray:
                length = end - start
                with self.read_snapshot():
                    sub = self._evaluate_filters(
                        metadata_filter,
                        exclude_filter,
                        or_filters,
                        limit=None,
                        row_range=(start, end),
                    )
                if sub is None:
                    return np.ones(length, dtype=bool)
                if sub.negated:
                    mask = np.ones(length, dtype=bool)
                    if sub.rows.size:
                        mask[sub.rows - start] = False
                    return mask
                mask = np.zeros(length, dtype=bool)
                if sub.rows.size:
                    mask[sub.rows - start] = True
                return mask

            return FilterPlan(mode="chunked", chunk_mask=chunk_mask)

        if rs is None:
            return FilterPlan(mode="all")
        if rs.negated:
            if rs.rows.size == 0:
                return FilterPlan(mode="all")
            return FilterPlan(mode="exclude", rows=rs.rows)
        if rs.rows.size == 0:
            return FilterPlan(mode="empty")
        return FilterPlan(mode="include", rows=rs.rows)

    def filter_rows(
        self,
        metadata_filter: Any = None,
        exclude_filter: Any = None,
        or_filters: Any = None,
    ) -> Optional[np.ndarray]:
        """Resolve the three filter kinds to explicit matching row numbers."""
        validate_filter_tree(metadata_filter, exclude_filter, or_filters)
        if not (_as_clauses(metadata_filter) or _as_clauses(or_filters) or _as_clauses(exclude_filter)):
            return None
        with self.read_snapshot():
            rs = self._evaluate_filters(metadata_filter, exclude_filter, or_filters, limit=None)
            if rs is None:
                return None
            if rs.negated:
                return np.setdiff1d(self.all_rows(), rs.rows, assume_unique=True)
            return rs.rows

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self.lock, self._version_lock, self._pool_lock:
            self._closed = True
            _close_pool_and_conns(self._open_connections, self._read_pool)
            self._finalizer.detach()


def _index_rows(
    records: Sequence[Tuple[int, Dict[str, Any]]],
) -> List[Tuple[str, int, Optional[str], Optional[str], Optional[float], int]]:
    """Build v2 ``meta_index`` rows: ``(key, kind, value, value_ci, num, row)``."""
    indexed: List[Tuple[str, int, Optional[str], Optional[str], Optional[float], int]] = []
    for row, meta in records:
        for key, value in meta.items():
            if not isinstance(key, str):
                raise ValueError(f"Metadata keys must be strings, got {type(key).__name__}.")
            if isinstance(value, (list, tuple, set)):
                if not value:
                    indexed.append((key, KIND_JSON_LIST, None, None, None, row))
                    continue
                for item in value:
                    if isinstance(item, str):
                        indexed.append((key, KIND_STR_LIST, item, item.casefold(), None, row))
                    else:
                        indexed.append((key, KIND_JSON_LIST, encode(item), None, _numeric(item), row))
            elif isinstance(value, str):
                indexed.append((key, KIND_STR_SCALAR, value, value.casefold(), None, row))
            else:
                indexed.append((key, KIND_JSON_SCALAR, encode(value), None, _numeric(value), row))
    return indexed


def _chunks(items: List[Any], size: int) -> Iterable[List[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# -- exact in-memory filter evaluator (parity with SQLite v2 index) --------

def _cmp_values(a: Any, op: str, b: Any) -> bool:
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    raise ValueError(f"Unsupported comparison operator: {op!r}")


def _doc_field_rows(value: Any) -> List[Tuple[int, Optional[str], Optional[str], Optional[float]]]:
    """Produce the exact same ``(kind, value, value_ci, num)`` tuples as ``_index_rows``."""
    if isinstance(value, (list, tuple, set)):
        if not value:
            return [(KIND_JSON_LIST, None, None, None)]
        out: List[Tuple[int, Optional[str], Optional[str], Optional[float]]] = []
        for item in value:
            if isinstance(item, str):
                out.append((KIND_STR_LIST, item, item.casefold(), None))
            else:
                out.append((KIND_JSON_LIST, encode(item), None, _numeric(item)))
        return out
    if isinstance(value, str):
        return [(KIND_STR_SCALAR, value, value.casefold(), None)]
    return [(KIND_JSON_SCALAR, encode(value), None, _numeric(value))]


def _match_eq(rows: Sequence[Tuple[int, Optional[str], Optional[str], Optional[float]]], operand: Any, cs: bool) -> bool:
    if isinstance(operand, str):
        if cs:
            return any(k in (KIND_STR_SCALAR, KIND_STR_LIST) and v == operand for k, v, _, _ in rows)
        needle = operand.casefold()
        return any(k in (KIND_STR_SCALAR, KIND_STR_LIST) and vci == needle for k, _, vci, _ in rows)
    enc = encode(operand)
    return any(k in (KIND_JSON_SCALAR, KIND_JSON_LIST) and v == enc for k, v, _, _ in rows)


def _match_in(rows: Sequence[Tuple[int, Optional[str], Optional[str], Optional[float]]], operand: Any, cs: bool) -> bool:
    values = list(operand) if isinstance(operand, (list, tuple, set)) else [operand]
    if not values:
        return False
    str_set = {v if cs else v.casefold() for v in values if isinstance(v, str)}
    json_set = {encode(v) for v in values if not isinstance(v, str)}
    for k, v, vci, _ in rows:
        if k in (KIND_STR_SCALAR, KIND_STR_LIST):
            if str_set and ((v in str_set) if cs else (vci in str_set)):
                return True
        elif json_set and v in json_set:
            return True
    return False


def _match_contains(rows: Sequence[Tuple[int, Optional[str], Optional[str], Optional[float]]], operand: Any, cs: bool) -> bool:
    if not isinstance(operand, str):
        enc = encode(operand)
        return any(k == KIND_JSON_LIST and v == enc for k, v, _, _ in rows)
    if cs:
        return any(
            (k == KIND_STR_LIST and v == operand)
            or (k == KIND_STR_SCALAR and v is not None and operand in v)
            for k, v, _, _ in rows
        )
    needle = operand.casefold()
    return any(
        (k == KIND_STR_LIST and vci == needle)
        or (k == KIND_STR_SCALAR and vci is not None and needle in vci)
        for k, _, vci, _ in rows
    )


def _match_range(
    rows: Sequence[Tuple[int, Optional[str], Optional[str], Optional[float]]],
    bounds: Sequence[Tuple[str, Any, bool]],
) -> bool:
    num_bounds: List[Tuple[str, float]] = []
    str_cs_bounds: List[Tuple[str, str]] = []
    str_ci_bounds: List[Tuple[str, str]] = []
    for cmp_op, operand, cs in bounds:
        number = _numeric(operand)
        if number is not None:
            num_bounds.append((cmp_op, number))
        elif isinstance(operand, str):
            if cs:
                str_cs_bounds.append((cmp_op, operand))
            else:
                str_ci_bounds.append((cmp_op, operand.casefold()))
        else:
            return False

    if num_bounds:
        scalar_ok = any(
            k == KIND_JSON_SCALAR and num is not None and all(_cmp_values(num, op, val) for op, val in num_bounds)
            for k, _, _, num in rows
        )
        list_ok = all(
            any(k == KIND_JSON_LIST and num is not None and _cmp_values(num, op, val) for k, _, _, num in rows)
            for op, val in num_bounds
        )
        if not (scalar_ok or list_ok):
            return False

    if str_cs_bounds:
        scalar_ok = any(
            k == KIND_STR_SCALAR and v is not None and all(_cmp_values(v, op, val) for op, val in str_cs_bounds)
            for k, v, _, _ in rows
        )
        list_ok = all(
            any(k == KIND_STR_LIST and v is not None and _cmp_values(v, op, val) for k, v, _, _ in rows)
            for op, val in str_cs_bounds
        )
        if not (scalar_ok or list_ok):
            return False

    if str_ci_bounds:
        scalar_ok = any(
            k == KIND_STR_SCALAR and vci is not None and all(_cmp_values(vci, op, val) for op, val in str_ci_bounds)
            for k, _, vci, _ in rows
        )
        list_ok = all(
            any(k == KIND_STR_LIST and vci is not None and _cmp_values(vci, op, val) for k, _, vci, _ in rows)
            for op, val in str_ci_bounds
        )
        if not (scalar_ok or list_ok):
            return False

    return True


def _match_condition(meta: Dict[str, Any], key: str, condition: Any) -> bool:
    present = key in meta
    rows = _doc_field_rows(meta[key]) if present else ()

    if not isinstance(condition, dict):
        return present and _match_eq(rows, condition, cs=True)

    case_sensitive = condition.get("$case_sensitive", True)
    ops = [(op, val) for op, val in condition.items() if op != "$case_sensitive"]
    if not case_sensitive:
        ops = [(_CASE_INSENSITIVE_MAP.get(op, op), val) for op, val in ops]

    range_bounds: List[Tuple[str, Any, bool]] = []
    other_ops: List[Tuple[str, Any]] = []
    for op, val in ops:
        if op in _COMPARISONS:
            range_bounds.append((_COMPARISONS[op], val, True))
        elif op in _CI_COMPARISONS:
            range_bounds.append((_CI_COMPARISONS[op], val, False))
        else:
            other_ops.append((op, val))

    if range_bounds and (not present or not _match_range(rows, range_bounds)):
        return False

    for op, operand in other_ops:
        if op == "$eq":
            ok = present and _match_eq(rows, operand, cs=True)
        elif op == "$ieq":
            ok = present and _match_eq(rows, operand, cs=False)
        elif op == "$ne":
            ok = not (present and _match_eq(rows, operand, cs=True))
        elif op == "$ine":
            ok = not (present and _match_eq(rows, operand, cs=False))
        elif op == "$in":
            ok = present and _match_in(rows, operand, cs=True)
        elif op == "$iin":
            ok = present and _match_in(rows, operand, cs=False)
        elif op == "$nin":
            ok = not (present and _match_in(rows, operand, cs=True))
        elif op == "$inin":
            ok = not (present and _match_in(rows, operand, cs=False))
        elif op == "$contains":
            ok = present and _match_contains(rows, operand, cs=True)
        elif op == "$icontains":
            ok = present and _match_contains(rows, operand, cs=False)
        elif op == "$exists":
            ok = present if operand else (not present)
        else:
            raise ValueError(f"Invalid operator: {op}. Expected one of {', '.join(OPERATORS)}")
        if not ok:
            return False
    return True


def _match_clause(meta: Dict[str, Any], clause: Dict[str, Any]) -> bool:
    return all(_match_condition(meta, key, cond) for key, cond in clause.items())


def matches_filter(
    meta: Dict[str, Any],
    metadata_filter: Any = None,
    exclude_filter: Any = None,
    or_filters: Any = None,
) -> bool:
    """Evaluate metadata filters against a single document with exact SQLite v2 parity."""
    for clause in _as_clauses(metadata_filter):
        if not _match_clause(meta, clause):
            return False
    or_clauses = _as_clauses(or_filters)
    if or_clauses and not any(_match_clause(meta, clause) for clause in or_clauses):
        return False
    for clause in _as_clauses(exclude_filter):
        if _match_clause(meta, clause):
            return False
    return True
