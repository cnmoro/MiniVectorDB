"""Tests for v2 auto-migration, case-sensitive/insensitive filtering, OOC bounds,
parallel scanning, RWLock concurrency, and reliability fixes.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from minivectordb import _metadata_store, _vector_store, vector_database
from minivectordb._metadata_store import SCHEMA_VERSION, MetadataStore
from minivectordb._vector_store import DEFAULT_SCAN_THREADS, VectorStore, normalize
from minivectordb.vector_database import VectorDatabase
from tests.conftest import random_vectors


# -- 1. Schema v1 -> v2 auto-migration on open ------------------------------


def _create_v1_database(path: str) -> None:
    """Create a genuine v1 (3.3.0) database on disk with old meta_index schema."""
    os.makedirs(path, exist_ok=True)
    dim = 4
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    with open(os.path.join(path, "vectors.bin"), "wb") as fh:
        fh.write(vecs.tobytes())

    conn = sqlite3.connect(os.path.join(path, "metadata.sqlite3"))
    conn.executescript(
        """
        CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE entries (row INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE, meta TEXT NOT NULL);
        CREATE TABLE meta_index (key TEXT NOT NULL, value TEXT, num REAL, row INTEGER NOT NULL);
        CREATE TABLE free_rows (row INTEGER PRIMARY KEY, freed_at REAL NOT NULL DEFAULT 0);
        CREATE INDEX meta_index_kv ON meta_index (key, value);
        CREATE INDEX meta_index_kn ON meta_index (key, num);
        CREATE INDEX meta_index_row ON meta_index (row);
        """
    )
    conn.executemany(
        "INSERT INTO config (key, value) VALUES (?, ?)",
        [
            ("dtype", '"float32"'),
            ("dimension", "4"),
            ("row_bound", "4"),
            ("shared_storage", "false"),
        ],
    )
    docs = [
        (0, '"d0"', {"name": "Apple", "price": 10, "tags": ["Sweet", "Red"]}),
        (1, '"d1"', {"name": "Ação especial", "price": 20, "tags": ["ação"]}),
        (2, '"d2"', {"name": "hello\nworld", "price": 30, "tags": []}),
        (3, '"d3"', {"obj": {"a": 1}, "price": 40}),
    ]
    conn.executemany(
        "INSERT INTO entries (row, uid, meta) VALUES (?, ?, ?)",
        [(r, uid, json.dumps(m)) for r, uid, m in docs],
    )
    # Populate old v1 meta_index format (JSON-encoded strings without kind/value_ci)
    conn.executemany(
        "INSERT INTO meta_index (key, value, num, row) VALUES (?, ?, ?, ?)",
        [
            ("name", '"Apple"', None, 0),
            ("price", "10", 10.0, 0),
            ("tags", '"Sweet"', None, 0),
            ("tags", '"Red"', None, 0),
            ("name", '"Ação especial"', None, 1),
            ("price", "20", 20.0, 1),
            ("tags", '"ação"', None, 1),
            ("name", '"hello\\nworld"', None, 2),
            ("price", "30", 30.0, 2),
            ("tags", None, None, 2),
            ("obj", '{"a": 1}', None, 3),
            ("price", "40", 40.0, 3),
        ],
    )
    conn.commit()
    conn.close()


def test_v1_database_auto_migrates_on_open(tmp_path):
    path = str(tmp_path / "v1_legacy")
    _create_v1_database(path)

    with VectorDatabase(path) as db:
        assert db.metadata_store.get_config("schema_version") == SCHEMA_VERSION
        cols = {r[1] for r in db.metadata_store.conn.execute("PRAGMA table_info(meta_index)")}
        assert {"kind", "value_ci"}.issubset(cols)
        assert len(db) == 4

        q = [1.0, 0.0, 0.0, 0.0]
        # Case-sensitive & case-insensitive queries both work immediately after migration
        assert db.find_most_similar(q, {"name": "Apple"}, k=5)[0] == ["d0"]
        assert db.find_most_similar(q, {"name": "apple"}, k=5)[0] == []
        assert db.find_most_similar(q, {"name": {"$ieq": "apple"}}, k=5)[0] == ["d0"]
        assert db.find_most_similar(q, {"name": {"$icontains": "AÇÃO"}}, k=5)[0] == ["d1"]
        assert db.find_most_similar(q, {"tags": {"$icontains": "sweet"}}, k=5)[0] == ["d0"]
        assert db.find_most_similar(q, {"name": {"$contains": "n"}}, k=5)[0] == []
        assert db.find_most_similar(q, {"tags": {"$exists": True}}, k=5)[0] == ["d0", "d1", "d2"]
        assert db.find_most_similar(q, {"obj": {"$eq": {"a": 1}}}, k=5)[0] == ["d3"]
        assert sorted(db.find_most_similar(q, {"price": {"$gte": 15, "$lte": 35}}, k=5)[0]) == ["d1", "d2"]


def test_v1_concurrent_multiprocess_open_migrates_safely(tmp_path):
    path = str(tmp_path / "v1_mp")
    _create_v1_database(path)
    worker = (
        "import sys; from minivectordb import VectorDatabase; "
        "db = VectorDatabase(sys.argv[1]); "
        "assert db.find_most_similar([1,0,0,0], {'name': {'$ieq': 'apple'}}, k=5)[0] == ['d0']; "
        "db.close()"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker, path],
            env=dict(os.environ, PYTHONPATH=os.getcwd()),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err or out


# -- 2. Case-sensitive & case-insensitive queries ---------------------------


@pytest.fixture
def ci_db(db):
    docs = [
        ("apple_lower", [1.0, 0.0], {"name": "apple pie", "code": "abc", "tags": ["Sweet", "Red"]}),
        ("apple_upper", [0.9, 0.1], {"name": "APPLE PIE", "code": "ABC", "tags": ["bored", "SWEET"]}),
        ("unicode_pt", [0.8, 0.2], {"name": "Ação Rápida", "code": "ação", "tags": ["AÇÃO"]}),
        ("unicode_de", [0.7, 0.3], {"name": "Große Straße", "code": "straße", "tags": ["STRASSE"]}),
        ("escapes", [0.6, 0.4], {"name": "hello\nworld\t!", "code": "esc", "tags": ["line\nbreak"]}),
        ("dict_doc", [0.5, 0.5], {"obj": {"a": 1, "b": 2}, "code": "num", "price": 5}),
    ]
    db.store_embeddings_batch(
        [uid for uid, _, _ in docs],
        [v for _, v, _ in docs],
        [m for _, _, m in docs],
    )
    return db


def _ids(db, **kwargs):
    return sorted(db.find_most_similar([1.0, 0.0], k=10, **kwargs)[0])


def test_case_sensitive_and_case_insensitive_equality(ci_db):
    assert _ids(ci_db, metadata_filter={"code": "abc"}) == ["apple_lower"]
    assert _ids(ci_db, metadata_filter={"code": {"$eq": "ABC"}}) == ["apple_upper"]
    assert _ids(ci_db, metadata_filter={"code": {"$ieq": "abc"}}) == ["apple_lower", "apple_upper"]
    assert _ids(ci_db, metadata_filter={"code": {"$eq": "abc", "$case_sensitive": False}}) == [
        "apple_lower",
        "apple_upper",
    ]
    # Unicode casefold equality (Portuguese & German eszett)
    assert _ids(ci_db, metadata_filter={"code": {"$ieq": "AÇÃO"}}) == ["unicode_pt"]
    assert _ids(ci_db, metadata_filter={"code": {"$ieq": "STRASSE"}}) == ["unicode_de"]
    assert _ids(ci_db, metadata_filter={"code": {"$eq": "AÇÃO"}}) == []


def test_case_sensitive_and_case_insensitive_ne_in_nin(ci_db):
    assert _ids(ci_db, metadata_filter={"code": {"$ine": "abc"}}) == [
        "dict_doc",
        "escapes",
        "unicode_de",
        "unicode_pt",
    ]
    assert _ids(ci_db, metadata_filter={"code": {"$ne": "abc", "$case_sensitive": False}}) == [
        "dict_doc",
        "escapes",
        "unicode_de",
        "unicode_pt",
    ]
    assert _ids(ci_db, metadata_filter={"code": {"$iin": ["AbC", "AÇÃO"]}}) == [
        "apple_lower",
        "apple_upper",
        "unicode_pt",
    ]
    assert _ids(ci_db, metadata_filter={"code": {"$inin": ["AbC", "AÇÃO", "STRASSE", "esc", "num"]}}) == []


def test_case_sensitive_and_case_insensitive_contains(ci_db):
    # Case-sensitive $contains: exact case on scalar strings, exact element on lists, no escape bugs!
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "apple"}}) == ["apple_lower"]
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "APPLE"}}) == ["apple_upper"]
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "n"}}) == []  # hello\nworld has no 'n'!
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "t"}}) == ["unicode_de"]  # only "Straße", NOT hello\tworld!
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "\n"}}) == ["escapes"]
    assert _ids(ci_db, metadata_filter={"tags": {"$contains": "red"}}) == []  # not in ["bored"] and wrong case for "Red"
    assert _ids(ci_db, metadata_filter={"tags": {"$contains": "Red"}}) == ["apple_lower"]

    # Case-insensitive $icontains and $case_sensitive=False
    assert _ids(ci_db, metadata_filter={"name": {"$icontains": "apple"}}) == ["apple_lower", "apple_upper"]
    assert _ids(ci_db, metadata_filter={"name": {"$contains": "apple", "$case_sensitive": False}}) == [
        "apple_lower",
        "apple_upper",
    ]
    assert _ids(ci_db, metadata_filter={"name": {"$icontains": "ação"}}) == ["unicode_pt"]
    assert _ids(ci_db, metadata_filter={"name": {"$icontains": "STRASSE"}}) == ["unicode_de"]
    assert _ids(ci_db, metadata_filter={"tags": {"$icontains": "sweet"}}) == ["apple_lower", "apple_upper"]
    assert _ids(ci_db, metadata_filter={"tags": {"$icontains": "red"}}) == ["apple_lower"]  # still not "bored"!
    assert _ids(ci_db, metadata_filter={"tags": {"$icontains": "ação"}}) == ["unicode_pt"]
    assert _ids(ci_db, metadata_filter={"tags": {"$icontains": "straße"}}) == ["unicode_de"]


def test_case_insensitive_ordering(ci_db):
    assert _ids(ci_db, metadata_filter={"code": {"$igt": "b", "$ilt": "f"}}) == ["escapes"]
    assert _ids(ci_db, metadata_filter={"code": {"$gt": "b", "$lt": "f", "$case_sensitive": False}}) == ["escapes"]


def test_eq_works_on_dict_metadata(ci_db):
    assert _ids(ci_db, metadata_filter={"obj": {"$eq": {"a": 1, "b": 2}}}) == ["dict_doc"]
    assert _ids(ci_db, metadata_filter={"obj": {"$ne": {"a": 1, "b": 2}}}) == [
        "apple_lower",
        "apple_upper",
        "escapes",
        "unicode_de",
        "unicode_pt",
    ]


# -- 3. Default scan_threads = CPU_CORES // 2 & parallel scan parity --------


def test_default_scan_threads_is_half_cpu_cores():
    expected = max(1, (os.cpu_count() or 1) // 2)
    assert DEFAULT_SCAN_THREADS == expected
    with VectorDatabase() as db:
        assert db.scan_threads == expected
    with VectorDatabase(scan_threads=2) as db2:
        assert db2.scan_threads == 2
    with pytest.raises(ValueError, match="scan_threads"):
        VectorDatabase(scan_threads=0)


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_parallel_and_single_thread_scans_match(tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(_vector_store, "PARALLEL_MIN_BYTES", 1024)
    path = str(tmp_path / f"par_{dtype}")
    vecs = random_vectors(2000, dimension=32, seed=19)
    with VectorDatabase(path, dtype=dtype, scan_threads=1) as db1:
        db1.store_embeddings_batch(list(range(2000)), vecs, [{"b": i % 5} for i in range(2000)])
        db1.delete_embeddings_batch(list(range(0, 200, 3)))
        q = random_vectors(1, dimension=32, seed=77)[0]
        ids1, scores1, _ = db1.find_most_similar(q, k=15)
        f_ids1, f_scores1, _ = db1.find_most_similar(q, exclude_filter={"b": 2}, k=15)

    with VectorDatabase(path, dtype=dtype, scan_threads=4) as db4:
        ids4, scores4, _ = db4.find_most_similar(q, k=15)
        f_ids4, f_scores4, _ = db4.find_most_similar(q, exclude_filter={"b": 2}, k=15)

    assert ids1 == ids4
    assert np.allclose(scores1, scores4, atol=1e-5)
    assert f_ids1 == f_ids4
    assert np.allclose(f_scores1, f_scores4, atol=1e-5)


# -- 4. Out-of-Core bounded-memory execution paths --------------------------


def test_ooc_chunked_filter_and_chunk_local_free_rows(tmp_path, monkeypatch):
    """Force FILTER_RAM_ROWS and ACTIVE_MASK_MAX_ROWS tiny to exercise every OOC path."""
    monkeypatch.setattr(_metadata_store, "FILTER_RAM_ROWS", 20)
    monkeypatch.setattr(vector_database, "ACTIVE_MASK_MAX_ROWS", 20)
    monkeypatch.setattr(_vector_store, "CHUNK_BYTES", 512)

    vecs = random_vectors(200, dimension=8, seed=42)
    metas = [{"cat": f"c{i % 4}", "price": float(i)} for i in range(200)]

    with VectorDatabase(str(tmp_path / "ooc"), auto_compact=0, scan_threads=2) as db:
        db.store_embeddings_batch(list(range(200)), vecs, metas)
        db.delete_embeddings_batch(list(range(0, 60, 2)))  # 30 holes -> triggers chunk-local free_rows!
        assert db._active is None  # did NOT retain O(N) active mask!

        q = vecs[105].copy()
        # Positive oversized filter (> 20 hits) -> chunked mode
        plan = db.metadata_store.plan_filter(metadata_filter={"cat": "c1"})
        assert plan.mode == "chunked"
        ids, scores, _ = db.find_most_similar(q, metadata_filter={"cat": "c1"}, k=10)
        assert ids[0] == 105
        assert all(i % 4 == 1 and not (i < 60 and i % 2 == 0) for i in ids)

        # Oversized exclude filter -> chunked mode
        ids_ex, _, _ = db.find_most_similar(q, exclude_filter={"cat": "c0"}, k=20)
        assert all(i % 4 != 0 and not (i < 60 and i % 2 == 0) for i in ids_ex)

        # Streaming compaction in small batches
        monkeypatch.setattr(vector_database, "MOVE_BATCH", 7)
        moved = db.compact()
        assert moved > 0
        assert db.holes() == 0
        assert len(db) == 170
        assert db.find_most_similar(q, k=1)[0] == [105]


# -- 5. All confirmed reliability & concurrency bug regressions -------------


def test_filtered_search_survives_concurrent_growth():
    """Probe 1 regression: rows inserted between _sync() and filter must not IndexError."""
    with VectorDatabase() as db:
        db.store_embeddings_batch(
            list(range(100)),
            random_vectors(100, dimension=8, seed=1),
            [{"cat": "a"} for _ in range(100)],
        )
        orig_plan = db.metadata_store.plan_filter
        injected = {"done": False}

        def racy_plan(*args, **kwargs):
            if not injected["done"]:
                injected["done"] = True
                with VectorDatabase(db.path) as other:
                    other.store_embeddings_batch(
                        list(range(100, 120)),
                        random_vectors(20, dimension=8, seed=2),
                        [{"cat": "a"} for _ in range(20)],
                    )
            return orig_plan(*args, **kwargs)

        db.metadata_store.plan_filter = racy_plan
        ids, scores, _ = db.find_most_similar(np.ones(8, dtype=np.float32), metadata_filter={"cat": "a"}, k=5)
        assert len(ids) == len(scores) == 5


def test_caller_float32_arrays_are_not_mutated_in_place(db):
    """Probe 2 regression: normalize() must not overwrite caller-owned float32 arrays."""
    x = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    x_orig = x.copy()
    db.store_embeddings_batch([1, 2], x)
    assert np.array_equal(x, x_orig)

    q = np.array([6.0, 8.0], dtype=np.float32)
    q_orig = q.copy()
    db.find_most_similar(q, k=2)
    assert np.array_equal(q, q_orig)


def test_non_finite_embeddings_are_rejected(db):
    """Probe 4 regression: NaN/Inf embeddings and queries must raise ValueError."""
    with pytest.raises(ValueError, match="NaN or infinite"):
        db.store_embedding("bad_nan", [float("nan"), 1.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        db.store_embedding("bad_inf", [float("inf"), 1.0])
    db.store_embedding("ok", [1.0, 0.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        db.find_most_similar([float("nan"), 1.0])


def test_short_reads_and_writes_loop_to_completion(tmp_path):
    """Probe 5 regression: partial reads/writes must never drop or zero-fill bytes."""
    path = str(tmp_path / "short.bin")
    vs = VectorStore(path, dim=4, dtype="float32")
    real_handle = vs._handle

    class ShortIOProxy:
        def __init__(self, f, max_bytes=4):
            self._f = f
            self.max_bytes = max_bytes

        def fileno(self):
            return self._f.fileno()

        def seek(self, off):
            return self._f.seek(off)

        def write(self, data):
            mv = memoryview(data).cast("B")
            return self._f.write(mv[: self.max_bytes])

        def readinto(self, buf):
            mv = memoryview(buf).cast("B")
            return self._f.readinto(mv[: self.max_bytes])

        def flush(self):
            return self._f.flush()

        def close(self):
            return self._f.close()

        @property
        def closed(self):
            return self._f.closed

    try:
        proxy = ShortIOProxy(real_handle, max_bytes=4)
        vec = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
        _vector_store._pwrite_handle(proxy, 0, memoryview(vec).cast("B"))
        out = np.zeros((1, 4), dtype=np.float32)
        _vector_store._pread_handle(proxy, 0, memoryview(out).cast("B"))
        assert np.allclose(out, vec)
    finally:
        vs.close()


def test_concurrent_db_creation_does_not_overwrite_dtype(tmp_path, monkeypatch):
    """Probe 9 regression: racing creator must not overwrite existing dtype with default."""
    path = str(tmp_path / "race_dtype")
    orig_get = MetadataStore.get_config
    injected = {"done": False}

    def racy_get(self, key):
        if key == "dtype" and not injected["done"] and self.path.startswith(path):
            val = orig_get(self, key)
            injected["done"] = True
            with VectorDatabase(path, dtype="int8", dimension=8) as other:
                other.store_embedding("from_int8", np.ones(8, dtype=np.float32))
            return val
        return orig_get(self, key)

    monkeypatch.setattr(MetadataStore, "get_config", racy_get)
    with VectorDatabase(path, dtype="float32") as racer:
        assert racer.dtype == "int8"
        assert racer.metadata_store.get_config("dtype") == "int8"
        assert np.allclose(racer.get_vector("from_int8"), np.full(8, 1.0 / np.sqrt(8)), atol=0.05)


def test_get_vector_detects_slot_reuse_and_exhausted_retries(tmp_path):
    """Probe 10 regression: get_vector must never return another entry's vector."""
    with VectorDatabase(str(tmp_path / "reuse"), auto_compact=0, slot_reuse_delay=0) as db:
        db.store_embedding("a", [1.0, 0.0, 0.0, 0.0])
        orig_row_for = db.metadata_store.row_for
        swapped = {"done": False}

        def racy_row_for(uid):
            r = orig_row_for(uid)
            if uid == "a" and not swapped["done"]:
                swapped["done"] = True
                with VectorDatabase(db.path, auto_compact=0, slot_reuse_delay=0) as other:
                    other.update_embedding("a", [0.0, 1.0, 0.0, 0.0])
                    other.store_embedding("b", [0.0, 0.0, 1.0, 0.0])
            return r

        db.metadata_store.row_for = racy_row_for
        got = db.get_vector("a")
        assert np.allclose(got, [0.0, 1.0, 0.0, 0.0])

        # Exhausted retries must raise instead of returning a wrong vector
        c = {"n": 0}
        db.metadata_store.version = lambda: (c.__setitem__("n", c["n"] + 1) or (1, c["n"]))
        db.metadata_store.layout_version = lambda: c["n"]
        with pytest.raises(RuntimeError, match="moved concurrently"):
            db.get_vector("a")


def test_instance_opened_on_empty_db_works_after_peer_populates(tmp_path):
    """Probe 11 regression: empty instance must auto-open vector_store when peer writes."""
    path = str(tmp_path / "empty_peer")
    with VectorDatabase(path) as db1:
        assert db1.vector_store is None
        with VectorDatabase(path) as db2:
            db2.store_embedding("k1", [1.0, 0.0, 0.0, 0.0], {"v": 1})

        assert np.allclose(db1.get_vector("k1"), [1.0, 0.0, 0.0, 0.0])
        db1.update_embedding("k1", [0.0, 1.0, 0.0, 0.0], {"v": 2})
        assert np.allclose(db1.get_vector("k1"), [0.0, 1.0, 0.0, 0.0])
        db1.upsert_embedding("k1", [0.0, 0.0, 1.0, 0.0], {"v": 3})
        assert np.allclose(db1.get_vector("k1"), [0.0, 0.0, 1.0, 0.0])
        assert db1.compact() == 0


def test_slot_reuse_delay_has_subsecond_precision():
    """Probe 13 regression: millisecond timestamp prevents premature reuse across second boundaries."""
    with VectorDatabase(auto_compact=0, slot_reuse_delay=1.0) as db:
        db.store_embeddings_batch([1, 2], [[1.0, 0.0], [0.0, 1.0]])
        now = time.time()
        sleep_to = int(now) + 0.96 - now
        if sleep_to < 0:
            sleep_to += 1.0
        time.sleep(sleep_to)
        db.delete_embedding(1)
        time.sleep(0.08)  # crosses integer second boundary, but < 1.0s!
        db.store_embedding(3, [0.5, 0.5])
        assert db.metadata_store.row_for(3) == 2  # NOT prematurely reused slot 0!


def test_rwlock_concurrent_reader_threads_and_writers(db):
    """RWLock lets readers run in parallel while staying coherent with concurrent writers."""
    vecs = random_vectors(500, dimension=16, seed=9)
    db.store_embeddings_batch(list(range(500)), vecs, [{"g": i % 5} for i in range(500)])
    errors = []

    def reader(tid):
        rng = np.random.default_rng(tid)
        try:
            for _ in range(30):
                ids, scores, _ = db.find_most_similar(rng.normal(size=16).astype(np.float32), k=5)
                assert len(ids) == len(scores) == len(set(ids))
        except Exception as exc:
            errors.append(exc)

    def writer():
        rng = np.random.default_rng(999)
        try:
            for step in range(15):
                db.store_embedding(f"w-{step}", rng.normal(size=16).astype(np.float32), {"g": step % 5})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(6)]
    threads.append(threading.Thread(target=writer))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len(db) == 515


# -- 6. Round 1 adversarial audit regressions -------------------------------


def test_oversized_or_and_ne_filters_do_not_crash_chunked_or_filter_rows(tmp_path, monkeypatch):
    """R1-C1: _intersect_sets/_union_sets must honor limit=None in chunk_mask & filter_rows."""
    monkeypatch.setattr(_metadata_store, "FILTER_RAM_ROWS", 15)
    monkeypatch.setattr(_vector_store, "CHUNK_BYTES", 8 << 20)  # chunk_rows >> FILTER_RAM_ROWS

    with VectorDatabase(str(tmp_path / "r1c1"), dtype="int8", dimension=4) as db:
        vecs = random_vectors(40, dimension=4, seed=3)
        metas = [{"a": 1 if i < 25 else 0, "b": 1 if i >= 15 else 0} for i in range(40)]
        db.store_embeddings_batch(list(range(40)), vecs, metas)

        ids_or, _, _ = db.find_most_similar(vecs[0], or_filters=[{"a": 1}, {"b": 1}], k=5)
        assert len(ids_or) == 5

        ids_ne, _, _ = db.find_most_similar(vecs[0], metadata_filter={"a": {"$ne": 0}, "b": {"$ne": 0}}, k=10)
        assert set(ids_ne) == set(range(15, 25))

        rows = db.metadata_store.filter_rows(or_filters=[{"a": 1}, {"b": 1}])
        assert rows.size == 40


def test_version_is_consistent_across_threads_no_stale_reads_or_thrashing(tmp_path):
    """R1-C2: single version connection prevents missed peer writes and _sync() thrashing."""
    path = str(tmp_path / "r1c2")
    with VectorDatabase(path) as db:
        db.store_embedding("seed", [1.0, 0.0, 0.0, 0.0])

        # Warm a worker thread
        def read_once():
            return db.find_most_similar([0.0, 1.0, 0.0, 0.0], k=5)[0]

        t1 = threading.Thread(target=read_once)
        t1.start()
        t1.join()

        # Local write on owner, then worker reads, then external process replaces everything
        db.store_embedding("local", [1.0, 0.0, 0.0, 0.0])
        t2 = threading.Thread(target=read_once)
        t2.start()
        t2.join()

        with VectorDatabase(path) as peer:
            peer.delete_embeddings_batch(["seed", "local"])
            peer.store_embedding("ext_secret", [0.0, 1.0, 0.0, 0.0])

        # Owner thread MUST see ext_secret immediately!
        assert db.find_most_similar([0.0, 1.0, 0.0, 0.0], k=5)[0] == ["ext_secret"]

        # Brand-new thread after another peer write MUST also see it immediately!
        with VectorDatabase(path) as peer2:
            peer2.store_embedding("ext_secret_2", [0.0, 0.0, 1.0, 0.0])
        seen = []
        t3 = threading.Thread(target=lambda: seen.append(db.find_most_similar([0.0, 0.0, 1.0, 0.0], k=1)[0]))
        t3.start()
        t3.join()
        assert seen == [["ext_secret_2"]]

        # No _sync() thrashing across alternating threads with zero writes
        orig_free = db.metadata_store.free_rows
        calls = {"n": 0}
        db.metadata_store.free_rows = lambda: (calls.__setitem__("n", calls["n"] + 1) or orig_free())
        for _ in range(5):
            db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=2)
            t = threading.Thread(target=read_once)
            t.start()
            t.join()
        assert calls["n"] == 0


def test_ephemeral_reader_threads_do_not_leak_connections_or_handles(tmp_path):
    """R1-C3: bounded read pools cap FDs/connections across arbitrarily many short-lived threads."""
    with VectorDatabase(str(tmp_path / "r1c3"), dimension=4) as db:
        db.store_embeddings_batch(list(range(20)), random_vectors(20, dimension=4))

        def ephemeral():
            db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=3)
            db.get_vector(0)

        for _ in range(40):
            t = threading.Thread(target=ephemeral)
            t.start()
            t.join()

        assert db.metadata_store._read_pool.qsize() <= _metadata_store.MAX_READ_POOL
        assert db.vector_store._read_pool.qsize() <= db.vector_store._max_read_pool


def test_shared_storage_concurrent_readers_and_reopen_do_not_crash(tmp_path):
    """R1-C4: generation-safe handle checkout prevents I/O on closed file during reopen()."""
    path = str(tmp_path / "r1c4")
    with VectorDatabase(path, shared_storage=False) as db:
        db.store_embeddings_batch(list(range(200)), random_vectors(200, dimension=16))
        errors = []
        stop = threading.Event()

        def reader():
            try:
                while not stop.is_set():
                    ids, _, _ = db.find_most_similar(np.ones(16, dtype=np.float32), k=5)
                    assert len(ids) == 5
            except Exception as exc:
                errors.append(exc)

        def reopener():
            try:
                for _ in range(30):
                    db.vector_store.reopen()
                    time.sleep(0.002)
            except Exception as exc:
                errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(4)]
        rt = threading.Thread(target=reopener)
        for r in readers:
            r.start()
        rt.start()
        rt.join()
        stop.set()
        for r in readers:
            r.join()
        assert not errors, errors


def test_no_dirty_reads_from_uncommitted_worker_transaction(tmp_path):
    """R1-C5: reads use isolated pooled connections and never see uncommitted worker writes."""
    with VectorDatabase(str(tmp_path / "r1c5")) as db:
        db.store_embedding("clean", [1.0, 0.0], {"ok": True})
        entered = threading.Event()
        proceed = threading.Event()

        def worker():
            try:
                with db.metadata_store.transaction():
                    db.metadata_store.add([(1, "UNCOMMITTED", {"dirty": True})])
                    entered.set()
                    proceed.wait(timeout=5)
                    raise RuntimeError("force rollback")
            except RuntimeError:
                pass

        t = threading.Thread(target=worker)
        t.start()
        assert entered.wait(timeout=5)
        try:
            seen_ids = [uid for uid, _ in db.iter_entries()]
            assert "UNCOMMITTED" not in seen_ids
            assert db.metadata_store.contains("UNCOMMITTED") is False
        finally:
            proceed.set()
            t.join()


def test_v1_wal_db_refused_as_shared_without_mutating_schema(tmp_path):
    """R1-C6: shared_storage=True on held v1 WAL DB must fail BEFORE running migration."""
    path = str(tmp_path / "r1c6")
    _create_v1_database(path)
    # Put v1 DB into WAL mode and hold it open
    holder = sqlite3.connect(os.path.join(path, "metadata.sqlite3"))
    holder.execute("PRAGMA journal_mode = WAL")
    holder.execute("SELECT COUNT(*) FROM entries").fetchone()
    try:
        with pytest.raises(RuntimeError, match="write-ahead log"):
            VectorDatabase(path, shared_storage=True)
        # v1 meta_index must still be untouched!
        cols = [r[1] for r in holder.execute("PRAGMA table_info(meta_index)")]
        assert "kind" not in cols
        assert holder.execute("SELECT value FROM config WHERE key = 'schema_version'").fetchone() is None
    finally:
        holder.close()


def test_future_schema_version_refuses_to_downgrade(tmp_path):
    """R1-M6: schema_version > SCHEMA_VERSION raises RuntimeError instead of downgrading."""
    path = str(tmp_path / "r1m6")
    with VectorDatabase(path) as db:
        db.store_embedding(1, [1.0, 0.0])
        db.metadata_store.set_config("schema_version", SCHEMA_VERSION + 5)

    with pytest.raises(RuntimeError, match="newer than supported"):
        VectorDatabase(path)


def test_open_large_row_bound_skips_free_rows_materialization(tmp_path, monkeypatch):
    """R1-C8: opening a DB with row_bound > ACTIVE_MASK_MAX_ROWS never calls free_rows()."""
    path = str(tmp_path / "r1c8")
    with VectorDatabase(path, auto_compact=0) as db:
        db.store_embeddings_batch(list(range(60)), random_vectors(60, dimension=4))
        db.delete_embeddings_batch(list(range(20)))

    monkeypatch.setattr(vector_database, "ACTIVE_MASK_MAX_ROWS", 30)
    called = {"n": 0}
    orig_free = MetadataStore.free_rows
    monkeypatch.setattr(MetadataStore, "free_rows", lambda self: (called.__setitem__("n", called["n"] + 1) or orig_free(self)))
    with VectorDatabase(path, auto_compact=0) as reopened:
        assert called["n"] == 0
        assert reopened._active is None
        assert reopened._has_free_rows is True


def test_copy_rows_handles_multi_batch_overlapping_shifts(tmp_path, monkeypatch):
    """R1-C5 (storage): copy_rows must not corrupt overlapping multi-batch copies."""
    monkeypatch.setattr(_vector_store, "CHUNK_BYTES", 4 * (16 + 4))  # chunk_rows = 4 for 4d f32
    vs = VectorStore(str(tmp_path / "overlap.bin"), dim=4, dtype="float32")
    try:
        data = np.arange(36, dtype=np.float32).reshape(9, 4)
        vs.write(np.arange(9, dtype=np.int64), data)
        vs.copy_rows(np.arange(9, dtype=np.int64), np.arange(1, 10, dtype=np.int64))
        out = vs.read(np.arange(1, 10, dtype=np.int64))
        assert np.allclose(out, data)
    finally:
        vs.close()


def test_normalize_handles_extreme_float32_magnitudes(db):
    """R1-H8: extreme valid float32 magnitudes must not overflow to zero or underflow."""
    db.store_embedding("huge", [1e20, 1e20])
    db.store_embedding("tiny", [1e-25, 1e-25])
    expected = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float32)
    assert np.allclose(db.get_vector("huge"), expected, atol=1e-5)
    assert np.allclose(db.get_vector("tiny"), expected, atol=1e-5)


def test_rwlock_rejects_upgrade_and_supports_acquire_release(db):
    """R1-H5/L5: read->write upgrade raises RuntimeError; acquire/release work."""
    with db._rwlock.read_lock():
        with pytest.raises(RuntimeError, match="upgrade"):
            with db._rwlock.write_lock():
                pass
    assert db.lock.acquire() is True
    db.lock.release()


def test_failed_first_write_does_not_poison_dimension(tmp_path):
    """R1-H6: rolled-back first write must leave dimension=None and vector_store=None."""
    with VectorDatabase(str(tmp_path / "r1h6")) as db:
        with pytest.raises(ValueError, match="JSON-encodable"):
            db.store_embedding("bad", [1.0, 0.0], {"x": {1, 2}})
        assert db.dimension is None
        assert db.vector_store is None
        db.store_embedding("good", [1.0, 0.0, 0.0, 0.0], {"ok": 1})
        assert db.dimension == 4
        assert np.allclose(db.get_vector("good"), [1.0, 0.0, 0.0, 0.0])


def test_filter_edge_cases_and_validation(db):
    """R1-H4/M1/M2/M4/M5/L1: list ranges, non-string $contains, eager validation, non-finite, -0.0, big int."""
    db.store_embeddings_batch(
        ["list_nums", "scalar_num", "big"],
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
        [
            {"nums": [5, 50], "price": 5, "zero": float(np.float64(-0.0))},
            {"nums": 25, "price": 5, "big": 10**400},
            {"nums": [20], "price": 10},
        ],
    )
    q = [1.0, 0.0]
    # List range matches v1 semantics & CS/CI consistency
    assert sorted(db.find_most_similar(q, {"nums": {"$gt": 10, "$lt": 40}}, k=10)[0]) == [
        "big",
        "list_nums",
        "scalar_num",
    ]
    assert sorted(db.find_most_similar(q, {"nums": {"$gt": 10, "$ilt": 40}}, k=10)[0]) == [
        "big",
        "list_nums",
        "scalar_num",
    ]
    # Non-string $contains matches lists only, not scalar fields
    assert db.find_most_similar(q, {"nums": {"$contains": 5}}, k=10)[0] == ["list_nums"]
    assert db.find_most_similar(q, {"price": {"$contains": 5}}, k=10)[0] == []
    # Eager validation catches invalid operators even after empty short-circuit
    with pytest.raises(ValueError, match="Invalid operator"):
        db.find_most_similar(q, {"missing": "x", "price": {"$bogus": 1}})
    # Non-finite float range bounds follow IEEE 754
    assert db.find_most_similar(q, {"price": {"$gte": float("nan")}}, k=10)[0] == []
    assert len(db.find_most_similar(q, {"price": {"$lt": float("inf")}}, k=10)[0]) == 3
    assert len(db.find_most_similar(q, {"price": {"$gt": float("-inf")}}, k=10)[0]) == 3
    # Float subclass -0.0 normalization
    assert _metadata_store.encode(np.float64(-0.0)) == "0.0"


def test_batch_query_path_and_rerank_validations(db):
    """R1-M5/M6/L1/L2/L3/L4: empty batches, query shape/dim, empty path, rerank & encoder guards."""
    from minivectordb.embedding_model import EmbeddingModel
    from minivectordb.rerank import hash_features

    # Empty batches
    db.store_embeddings_batch([], [])
    db.upsert_embeddings_batch([], [])
    db.update_embeddings_batch([], [])
    with pytest.raises(ValueError, match="Metadata dictionaries"):
        db.store_embeddings_batch([1], [[1.0, 0.0]], [])

    db.store_embedding(1, [1.0, 0.0])
    # Query shape / dim validation
    with pytest.raises(ValueError, match="1-D"):
        db.find_most_similar([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="2-dimensional"):
        db.find_most_similar([1.0, 0.0, 0.0])

    # Empty path rejected
    with pytest.raises(ValueError, match="cannot be empty"):
        VectorDatabase("")

    # Rerank validation & surrogate safety
    with pytest.raises(ValueError, match="n_features"):
        hash_features("abc", n_features=0)
    with pytest.raises(ValueError, match="ngram_range"):
        hash_features("abc", ngram_range=(0, 2))
    assert hash_features("a\ud800b").shape == (64,)

    # Encoder rejects bare string in batch method
    model = EmbeddingModel()
    with pytest.raises(TypeError, match="sequence of strings"):
        model.extract_embeddings_batch("hello")


# -- 7. Round 2 adversarial audit regressions -------------------------------


def test_upsert_rollback_does_not_corrupt_committed_vectors(tmp_path):
    """R2-C1: upsert must insert fresh rows BEFORE _overwrite frees committed slots."""
    path = str(tmp_path / "r2c1")
    with VectorDatabase(path, auto_compact=0, slot_reuse_delay=0.0) as db:
        db.store_embedding("a", [1.0, 0.0, 0.0, 0.0], {"v": 1})
        orig_replace = db.metadata_store.replace_metadata

        def failing_replace(records):
            raise RuntimeError("simulated mid-upsert failure")

        db.metadata_store.replace_metadata = failing_replace
        with pytest.raises(RuntimeError, match="simulated"):
            db.upsert_embeddings_batch(
                ["a", "b"],
                [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                [{"v": 2}, {"v": 1}],
            )
        db.metadata_store.replace_metadata = orig_replace
        assert "b" not in db
        assert db.get_metadata("a") == {"v": 1}
        assert np.allclose(db.get_vector("a"), [1.0, 0.0, 0.0, 0.0])

    # Reopen from disk to confirm vectors.bin itself was never overwritten
    with VectorDatabase(path) as reopened:
        assert np.allclose(reopened.get_vector("a"), [1.0, 0.0, 0.0, 0.0])


def test_repeated_vector_store_close_does_not_double_release_refhandle(tmp_path):
    """R2-C2: calling close() multiple times must not release an active reader's _RefHandle."""
    vs = VectorStore(str(tmp_path / "r2c2.bin"), dim=4, dtype="float32")
    ref = vs._ref_handle
    assert ref.acquire() is True  # simulate active reader holding ref
    vs.close()
    assert not ref.handle.closed
    vs.close()  # 2nd close must be a no-op, NOT drop active reader's ref!
    assert not ref.handle.closed
    ref.release()
    assert ref.handle.closed


def test_filtered_search_never_returns_doc_violating_filter_on_concurrent_update(tmp_path):
    """R2-H1: concurrent metadata update violating filter must trigger re-verification/retry."""
    with VectorDatabase(str(tmp_path / "r2h1")) as db:
        db.store_embedding("doc_secret", [1.0, 0.0, 0.0, 0.0], {"tenant": "A"})
        orig_search = db.vector_store.search
        mutated = {"done": False}

        def racy_search(*args, **kwargs):
            res = orig_search(*args, **kwargs)
            if not mutated["done"]:
                mutated["done"] = True
                with VectorDatabase(db.path) as other:
                    other.update_embedding("doc_secret", metadata={"tenant": "B"})
            return res

        db.vector_store.search = racy_search
        ids, _, metas = db.find_most_similar([1.0, 0.0, 0.0, 0.0], metadata_filter={"tenant": "A"}, k=5)
        assert ids == [] and metas == []


def test_read_only_v2_database_opens_and_searches_cleanly(tmp_path):
    """R2-Query-H1: read-only files (chmod 0444) must open and serve queries without PermissionError."""
    import stat

    # 1. Single-file VectorStore read-only fallback on chmod 0444
    vec_path = str(tmp_path / "ro.bin")
    vs = VectorStore(vec_path, dim=2, dtype="float32")
    vs.write(np.array([0, 1], dtype=np.int64), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), normalize_rows=True)
    vs.sync()
    vs.close()
    os.chmod(vec_path, stat.S_IREAD)
    try:
        ro_vs = VectorStore(vec_path, dim=2, dtype="float32")
        try:
            assert ro_vs._read_only is True
            assert np.allclose(ro_vs.read(np.array([1], dtype=np.int64))[0], [0.0, 1.0])
            with pytest.raises(PermissionError):
                ro_vs.write(np.array([0], dtype=np.int64), np.array([[1.0, 0.0]], dtype=np.float32))
        finally:
            ro_vs.close()
    finally:
        os.chmod(vec_path, stat.S_IWRITE | stat.S_IREAD)

    # 2. Shared immutable-segment DB on read-only files opens and searches cleanly (ROX)
    path = str(tmp_path / "r2ro")
    with VectorDatabase(path, shared_storage=True) as db:
        db.store_embeddings_batch(["a", "b"], [[1.0, 0.0], [0.0, 1.0]], [{"k": "A"}, {"k": "B"}])
        db.compact()

    all_files = []
    for root, _, names in os.walk(path):
        for name in names:
            fp = os.path.join(root, name)
            all_files.append(fp)
            os.chmod(fp, stat.S_IREAD)
    try:
        with VectorDatabase(path, shared_storage=True) as ro_db:
            assert ro_db.find_most_similar([1.0, 0.0], {"k": {"$ieq": "a"}}, k=1)[0] == ["a"]
            assert np.allclose(ro_db.get_vector("b"), [0.0, 1.0])
            ro_db._segment_store._read_only = True
            with pytest.raises(PermissionError):
                ro_db.store_embedding("c", [1.0, 1.0])
    finally:
        for fp in all_files:
            os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)


def test_range_queries_handle_infinities_overflowing_ints_and_non_orderables(db):
    """R2-Query-H2: IEEE-754 ±inf, overflowing big ints, and non-orderable types."""
    db.store_embeddings_batch(
        ["neg_inf", "neg_big", "mid", "pos_big", "pos_inf", "none_v", "bool_v", "dict_v"],
        [[1.0, 0.0]] * 8,
        [
            {"n": float("-inf")},
            {"n": -(10**400)},
            {"n": 42},
            {"n": 10**400},
            {"n": float("inf")},
            {"n": None},
            {"n": False},
            {"n": {"a": 1}},
        ],
    )
    q = [1.0, 0.0]
    assert sorted(db.find_most_similar(q, {"n": {"$gte": float("inf"), "$lte": float("inf")}}, k=10)[0]) == [
        "pos_big",
        "pos_inf",
    ]
    assert sorted(db.find_most_similar(q, {"n": {"$gte": float("-inf"), "$lte": float("-inf")}}, k=10)[0]) == [
        "neg_big",
        "neg_inf",
    ]
    assert sorted(db.find_most_similar(q, {"n": {"$gt": 10}}, k=10)[0]) == ["mid", "pos_big", "pos_inf"]
    assert db.find_most_similar(q, {"n": {"$gt": float("inf")}}, k=10)[0] == []
    # Non-orderable types match nothing
    assert db.find_most_similar(q, {"n": {"$gte": None}}, k=10)[0] == []
    assert db.find_most_similar(q, {"n": {"$gte": False}}, k=10)[0] == []
    assert db.find_most_similar(q, {"n": {"$gt": {"a": 0}}}, k=10)[0] == []


def test_over_2m_include_filter_still_uses_gather_without_free_row_scan(tmp_path, monkeypatch):
    """R2-H3: plan.mode == 'include' on >ACTIVE_MASK_MAX_ROWS must NOT bypass _search_gather."""
    monkeypatch.setattr(vector_database, "ACTIVE_MASK_MAX_ROWS", 20)
    with VectorDatabase(str(tmp_path / "r2h3"), auto_compact=0) as db:
        db.store_embeddings_batch(
            list(range(100)),
            random_vectors(100, dimension=8, seed=5),
            [{"rare": i == 77} for i in range(100)],
        )
        db.delete_embedding(0)  # 1 hole, row_bound=100 > ACTIVE_MASK_MAX_ROWS=20!

        gather_calls = {"n": 0}
        free_calls = {"n": 0}
        orig_gather = db.vector_store._search_gather
        orig_free_range = db.metadata_store.free_rows_in_range
        monkeypatch.setattr(
            db.vector_store, "_search_gather", lambda *a, **kw: (gather_calls.__setitem__("n", gather_calls["n"] + 1) or orig_gather(*a, **kw))
        )
        monkeypatch.setattr(
            db.metadata_store,
            "free_rows_in_range",
            lambda *a, **kw: (free_calls.__setitem__("n", free_calls["n"] + 1) or orig_free_range(*a, **kw)),
        )

        ids, _, _ = db.find_most_similar(np.ones(8, dtype=np.float32), metadata_filter={"rare": True}, k=5)
        assert ids == [77]
        assert gather_calls["n"] == 1
        assert free_calls["n"] == 0


def test_filtered_search_retries_when_matching_row_relocates_past_row_bound(tmp_path):
    """R2-H5: relocating a matching doc past row_bound between _sync and plan_filter must not return empty."""
    with VectorDatabase(str(tmp_path / "r2h5"), auto_compact=0) as db:
        db.store_embedding("vip", [1.0, 0.0, 0.0, 0.0], {"tier": "vip"})
        orig_plan = db.metadata_store.plan_filter
        relocated = {"done": False}

        def racy_plan(*args, **kwargs):
            if not relocated["done"]:
                relocated["done"] = True
                with VectorDatabase(db.path, auto_compact=0) as other:
                    other.update_embedding("vip", [0.0, 1.0, 0.0, 0.0], {"tier": "vip"})
            return orig_plan(*args, **kwargs)

        db.metadata_store.plan_filter = racy_plan
        ids, scores, _ = db.find_most_similar([0.0, 1.0, 0.0, 0.0], metadata_filter={"tier": "vip"}, k=1)
        assert ids == ["vip"] and scores[0] == pytest.approx(1.0, abs=1e-5)


def test_metadata_keys_and_malformed_filters_are_strictly_validated(db):
    """R2-M1/M2: non-string metadata keys, malformed filter containers, and empty-DB filter checks."""
    # Empty DB still validates filters
    with pytest.raises(ValueError, match="dictionary"):
        db.find_most_similar([1.0, 0.0], metadata_filter="bad")
    with pytest.raises(ValueError, match="Invalid operator"):
        db.find_most_similar([1.0, 0.0], metadata_filter={"x": {"$bogus": 1}})

    # Non-string metadata keys rejected before writing anything
    with pytest.raises(ValueError, match="Metadata keys must be strings"):
        db.store_embedding("k1", [1.0, 0.0], {None: "a"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="Metadata keys must be strings"):
        db.store_embedding("k2", [1.0, 0.0], {True: "yes"})  # type: ignore[dict-item]
    assert len(db) == 0

    db.store_embedding("ok", [1.0, 0.0], {"x": 1})
    for bad in ("bad", 123, [123], [{"x": 1}, "bad"]):
        with pytest.raises(ValueError):
            db.find_most_similar([1.0, 0.0], metadata_filter=bad)
    with pytest.raises(ValueError, match="bool"):
        db.find_most_similar([1.0, 0.0], metadata_filter={"x": {"$exists": "nope"}})
    with pytest.raises(ValueError, match="JSON-encodable"):
        db.find_most_similar([1.0, 0.0], metadata_filter={"missing": 1, "x": {"$eq": b"bytes"}})


def test_init_failure_cleans_up_temporary_directory(monkeypatch):
    """R2-M3: failure inside VectorDatabase(path=None) must clean up its temp dir immediately."""
    created_paths = []
    orig_mkdtemp = vector_database.tempfile.mkdtemp

    def track_mkdtemp(*a, **kw):
        p = orig_mkdtemp(*a, **kw)
        created_paths.append(p)
        return p

    monkeypatch.setattr(vector_database.tempfile, "mkdtemp", track_mkdtemp)
    monkeypatch.setattr(MetadataStore, "transaction", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        VectorDatabase(dimension=4)
    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0])


def test_free_rows_freed_at_index_and_high_dim_quant_tile_bounds(tmp_path):
    """R2-M1/M4/L1: free_rows uses index; quant tile <= 256 KiB; high-dim reserve <= MAX_GROWTH_BYTES."""
    with VectorDatabase(str(tmp_path / "r2m4")) as db:
        db.store_embedding(1, [1.0, 0.0])
        plan = db.metadata_store.conn.execute(
            "EXPLAIN QUERY PLAN SELECT row FROM free_rows WHERE freed_at <= 100.0 ORDER BY freed_at ASC, row ASC LIMIT 1"
        ).fetchall()
        assert any("free_rows_freed_at" in str(row) for row in plan), plan

    vs = VectorStore(str(tmp_path / "r2m1.bin"), dim=16384, dtype="int8")
    try:
        assert vs._quant_tile_rows(512) * 16384 * 4 <= _vector_store.QUANT_TILE_MAX_BYTES
        vs.write(np.array([0], dtype=np.int64), np.ones((1, 16384), dtype=np.float32), normalize_rows=True)
        assert vs.file_bytes <= _vector_store.MAX_GROWTH_BYTES
    finally:
        vs.close()


def test_python39_type_hints_and_savepoint_rollback(tmp_path):
    """R2-L2 & SAVEPOINT: get_type_hints works cleanly; nested savepoint isolates inner rollback."""
    import typing
    from minivectordb.embedding_model import EmbeddingModel

    hints = typing.get_type_hints(EmbeddingModel.__init__)
    assert "threads" in hints

    ms = MetadataStore(str(tmp_path / "sp.sqlite3"))
    try:
        with ms.transaction():
            ms.set_config("outer", "kept")
            try:
                with ms.transaction():
                    ms.set_config("inner", "rolled_back")
                    raise ValueError("abort inner")
            except ValueError:
                pass
        assert ms.get_config("outer") == "kept"
        assert ms.get_config("inner") is None
    finally:
        ms.close()


# -- 8. Concurrency optimizations & Round 3 adversarial regressions --------


def test_post_fork_active_scans_never_underflows(tmp_path):
    """Post-fork reset in _search_full must run before _active_scans += 1 (no ZeroDivisionError)."""
    with VectorDatabase(str(tmp_path / "fork_scans"), dimension=8) as db:
        vecs = random_vectors(100, dimension=8, seed=11)
        db.store_embeddings_batch([f"id{i}" for i in range(100)], vecs)
        # Simulate inherited _pid mismatch after os.fork()
        db.metadata_store._pid = os.getpid() + 99999
        db.vector_store._pid = os.getpid() + 99999

        ids1, _, _ = db.find_most_similar(vecs[0], k=3)
        assert ids1[0] == "id0"
        assert db.vector_store._active_scans == 0

        ids2, _, _ = db.find_most_similar(vecs[1], k=3)
        assert ids2[0] == "id1"
        assert db.vector_store._active_scans == 0


def test_blas_single_thread_no_cross_thread_pinning_and_fork_reset(monkeypatch):
    """Overlapping threads with OpenBLASController restore true baseline & clear owner."""
    import threadpoolctl

    state = {"threads": 8}
    has_controlling_thread = hasattr(threadpoolctl.OpenBLASController, "clear_controlling_thread")

    if has_controlling_thread:
        class SimOpenBLAS(threadpoolctl.OpenBLASController):
            def __init__(self):
                self.threading_layer = "pthreads"

            def get_num_threads(self):
                return state["threads"]

            def _real_set_num_threads(self, num_threads):
                state["threads"] = num_threads

        threadpoolctl.OpenBLASController.clear_controlling_thread(force=True)
    else:
        class SimOpenBLAS(threadpoolctl.OpenBLASController):
            def __init__(self):
                self.threading_layer = "pthreads"

            def get_num_threads(self):
                return state["threads"]

            def set_num_threads(self, num_threads):
                state["threads"] = num_threads

    lib = SimOpenBLAS()

    class FakeCtrl:
        lib_controllers = [lib]

    monkeypatch.setattr(_vector_store, "_BLAS_CTRL", FakeCtrl())
    monkeypatch.setattr(_vector_store, "_BLAS_PID", os.getpid())
    monkeypatch.setattr(_vector_store, "_BLAS_ACTIVE_COUNT", 0)
    monkeypatch.setattr(_vector_store, "_BLAS_SAVED_ORIG", [])

    ev_a_in = threading.Event()
    ev_b_in = threading.Event()
    ev_a_out = threading.Event()
    observed = {}

    def worker_a():
        with _vector_store._blas_single_thread():
            observed["a_in"] = state["threads"]
            ev_a_in.set()
            ev_b_in.wait(timeout=5)
        observed["a_out"] = state["threads"]
        ev_a_out.set()

    def worker_b():
        ev_a_in.wait(timeout=5)
        with _vector_store._blas_single_thread():
            observed["b_in"] = state["threads"]
            ev_b_in.set()
            ev_a_out.wait(timeout=5)
            observed["b_after_a_out"] = state["threads"]
        observed["b_out"] = state["threads"]

    ta = threading.Thread(target=worker_a)
    tb = threading.Thread(target=worker_b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()

    # OpenBLAS must stay at 1 while EITHER thread is active, then restore 8 and clear controlling_thread!
    assert observed == {"a_in": 1, "b_in": 1, "a_out": 1, "b_after_a_out": 1, "b_out": 8}, observed
    assert state["threads"] == 8
    if has_controlling_thread:
        assert threadpoolctl.OpenBLASController._SHARED_STATE.controlling_thread is None

    # Fork reset clears cached controller & refcount cleanly.
    _vector_store._reset_blas_after_fork()
    assert _vector_store._BLAS_CTRL is None
    assert _vector_store._BLAS_ACTIVE_COUNT == 0


def test_filter_reverify_runs_when_plan_mode_is_all(tmp_path):
    """Concurrent metadata update must not violate exclude_filter / $ne / or_filters when plan.mode=='all'."""
    with VectorDatabase(str(tmp_path / "filt_all"), dimension=4) as db:
        db.store_embeddings_batch(
            ["doc1", "doc2"],
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            [{"tag": "ok"}, {"tag": "ok"}],
        )

        for label, kwargs in [
            ("exclude", {"exclude_filter": {"tag": "banned"}}),
            ("ne", {"metadata_filter": {"tag": {"$ne": "banned"}}}),
            ("or", {"or_filters": [{"tag": {"$ne": "banned"}}, {"tag": "special"}]}),
        ]:
            # Reset doc1 to ok
            db.update_embedding("doc1", metadata={"tag": "ok"})
            orig_plan = db.metadata_store.plan_filter
            triggered = {"done": False}

            def racy_plan(*args, **kw):
                plan = orig_plan(*args, **kw)
                if not triggered["done"]:
                    assert plan.mode == "all", f"{label}: expected plan.mode=='all', got {plan.mode}"
                    triggered["done"] = True
                    db.update_embedding("doc1", metadata={"tag": "banned"})
                return plan

            db.metadata_store.plan_filter = racy_plan
            try:
                ids, _, metas = db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=2, **kwargs)
            finally:
                db.metadata_store.plan_filter = orig_plan
            assert "doc1" not in ids, f"{label} returned banned doc1: {ids} {metas}"
            assert ids == ["doc2"]


def test_slot_reuse_bumps_layout_version_preventing_aba_vector_corruption(tmp_path):
    """allocate_rows() bumps layout_version on slot reuse so ABA/torn reads are always rejected."""
    with VectorDatabase(str(tmp_path / "aba"), dimension=2, auto_compact=0, slot_reuse_delay=0) as db:
        db.store_embedding("A", [1.0, 0.0], {"k": 1})
        lv0 = db.metadata_store.layout_version()
        db.delete_embedding("A")
        db.store_embedding("B", [0.0, 1.0], {"k": 2})
        lv1 = db.metadata_store.layout_version()
        assert lv1 > lv0

        # Deterministic ABA race during get_vector("A"):
        db.delete_embedding("B")
        db.store_embedding("A", [1.0, 0.0], {"k": 1})
        orig_read = db.vector_store.read
        raced = {"done": False}

        def racy_read(rows):
            if not raced["done"]:
                raced["done"] = True
                # Slot 0 freed -> overwritten with B=[0,1] -> read returns B -> A reinserted at slot 0!
                db.delete_embedding("A")
                db.store_embedding("B", [0.0, 1.0], {"k": 2})
                wrong = orig_read(rows)
                db.delete_embedding("B")
                db.store_embedding("A", [1.0, 0.0], {"k": 1})
                return wrong
            return orig_read(rows)

        db.vector_store.read = racy_read
        try:
            got = db.get_vector("A")
        finally:
            db.vector_store.read = orig_read
        assert np.allclose(got, [1.0, 0.0], atol=1e-6), f"ABA corruption returned {got}"


def test_shared_storage_concurrent_reads_and_writes_no_spurious_runtime_error(tmp_path):
    """shared_storage=True: concurrent intra-process writes must never cause spurious get_vector errors."""
    with VectorDatabase(str(tmp_path / "nfs_mt"), dimension=4, shared_storage=True) as db:
        db.store_embedding("target", [1.0, 0.0, 0.0, 0.0], {"role": "target"})
        stop = threading.Event()
        errors = []

        def reader():
            try:
                while not stop.is_set():
                    v = db.get_vector("target")
                    assert np.allclose(v, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
                    ids, _, _ = db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=1)
                    assert ids == ["target"]
            except Exception as exc:
                errors.append(exc)

        def writer():
            try:
                for i in range(40):
                    db.store_embedding(f"other_{i}", [0.0, 1.0, 0.0, 0.0], {"i": i})
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        rt = [threading.Thread(target=reader) for _ in range(3)]
        wt = threading.Thread(target=writer)
        for t in rt:
            t.start()
        wt.start()
        wt.join()
        for t in rt:
            t.join()
        assert not errors, errors


def test_relocated_live_row_not_dropped_under_include_or_chunked_plan(tmp_path, monkeypatch):
    """Relocating a live row into a previously free slot or past row_bound must not drop it."""
    # Variant 5a: plan.mode == "include", row relocated into previously-free slot < state.row_bound.
    with VectorDatabase(str(tmp_path / "reloc_inc"), dimension=2, auto_compact=0, slot_reuse_delay=0) as db:
        db.store_embeddings_batch(
            ["d0", "d1", "d2"],
            [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]],
            [{"tag": "x"}, {"tag": "match"}, {"tag": "match"}],
        )
        db.delete_embedding("d0")  # slot 0 is now free -> state.active[0] == False
        db._sync()

        orig_plan = db.metadata_store.plan_filter
        raced = {"done": False}

        def racy_plan(*args, **kw):
            if not raced["done"]:
                raced["done"] = True
                # Relocate d1 into slot 0 (which was False in stale state.active!)
                db.update_embedding("d1", [1.0, 0.0], {"tag": "match"})
            return orig_plan(*args, **kw)

        db.metadata_store.plan_filter = racy_plan
        try:
            ids, _, _ = db.find_most_similar([1.0, 0.0], metadata_filter={"tag": "match"}, k=1)
        finally:
            db.metadata_store.plan_filter = orig_plan
        assert ids == ["d1"]

    # Variant 5b: plan.mode == "chunked", row relocated from < row_bound to >= row_bound.
    monkeypatch.setattr(_metadata_store, "FILTER_RAM_ROWS", 2)
    with VectorDatabase(str(tmp_path / "reloc_chunk"), dimension=2, auto_compact=0, slot_reuse_delay=300) as db:
        db.store_embeddings_batch(
            ["c0", "c1", "c2", "c3"],
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            [{"g": "m"}, {"g": "m"}, {"g": "m"}, {"g": "m"}],
        )
        db._sync()
        orig_search = db.vector_store.search
        raced = {"done": False}

        def racy_search(*args, **kw):
            if not raced["done"]:
                raced["done"] = True
                # Relocate c0 past state.row_bound before chunk_mask runs
                db.update_embedding("c0", [1.0, 0.0], {"g": "m"})
            return orig_search(*args, **kw)

        db.vector_store.search = racy_search
        try:
            ids, _, _ = db.find_most_similar([1.0, 0.0], metadata_filter={"g": "m"}, k=1)
        finally:
            db.vector_store.search = orig_search
        assert ids == ["c0"]


def test_multithreaded_heavy_writers_do_not_starve_readers(tmp_path):
    """WAL lock-free intra-process reads must keep making progress alongside 4 tight-loop writers."""
    with VectorDatabase(str(tmp_path / "no_starve"), dimension=16, auto_compact=0) as db:
        vecs = random_vectors(2000, dimension=16, seed=7)
        db.store_embeddings_batch([f"base_{i}" for i in range(2000)], vecs, [{"g": i % 10} for i in range(2000)])
        stop = threading.Event()
        read_counts = [0] * 4
        write_counts = [0] * 4
        errors = []
        q = vecs[0]

        def reader(idx):
            try:
                while not stop.is_set():
                    ids, scores, metas = db.find_most_similar(q, metadata_filter={"g": 0}, k=5)
                    assert len(ids) == len(scores) == len(metas)
                    assert all(m.get("g") == 0 for m in metas)
                    read_counts[idx] += 1
            except Exception as exc:
                errors.append(exc)

        def writer(idx):
            rng = np.random.default_rng(100 + idx)
            batch_vecs = rng.standard_normal((25, 16)).astype(np.float32)
            step = 0
            try:
                while not stop.is_set():
                    uids = [f"w_{idx}_{step}_{j}" for j in range(25)]
                    metas = [{"g": j % 10} for j in range(25)]
                    db.store_embeddings_batch(uids, batch_vecs, metas)
                    step += 1
                    write_counts[idx] = step
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=reader, args=(i,)) for i in range(4)] + [
            threading.Thread(target=writer, args=(i,)) for i in range(4)
        ]
        for t in threads:
            t.start()
        time.sleep(0.8)
        stop.set()
        for t in threads:
            t.join()

        assert not errors, errors
        assert all(c > 0 for c in read_counts), f"Reader starved: {read_counts}"
        assert sum(read_counts) >= 20, f"Low reader progress under writes: {read_counts}"
        assert sum(write_counts) >= 4, f"Low writer progress: {write_counts}"


def test_multi_insert_integrity_error_reports_true_clash_and_group_concat_edges(tmp_path):
    """add() reports the true clashing UID across multi-row chunks; group_concat handles edge cases."""
    ms = MetadataStore(str(tmp_path / "mi.sqlite3"))
    try:
        with ms.transaction():
            ms.add([(0, "existing_uid", {"k": 1})])

        # Insert 350 rows where row 340 clashes with "existing_uid" (2nd _multi_insert chunk).
        recs = [(i + 1, f"new_{i:04d}", {"k": i}) for i in range(340)]
        recs.append((341, "existing_uid", {"k": 340}))
        with pytest.raises(ValueError, match='existing_uid'):
            with ms.transaction():
                ms.add(recs)

        # Verify rollback left only the original row.
        assert ms.count() == 1

        # Verify chunked replace_metadata across > 5000 rows (smoke with 6000 rows).
        big_recs = [(i + 1, f"b_{i}", {"v": i}) for i in range(6000)]
        with ms.transaction():
            ms.add(big_recs)
        with ms.transaction():
            ms.replace_metadata([(i + 1, {"v": i + 10000}) for i in range(6000)])
        assert ms.metadata_for("b_5999") == {"v": 15999}

        # Verify _query_bounded group_concat edge cases: limit=0, inverted row_range, empty free_rows_in_range.
        assert ms.free_rows_in_range(10, 5).size == 0
        assert ms._query_bounded("SELECT DISTINCT row FROM meta_index WHERE key = ?", ("v",), limit=None, row_range=(10, 5)).size == 0
        with pytest.raises(_metadata_store._OversizedResult):
            ms._query_bounded("SELECT DISTINCT row FROM meta_index WHERE key = ?", ("v",), limit=0)
    finally:
        ms.close()


def test_uncommitted_first_write_dimension_not_leaked_in_check_vectors(tmp_path):
    """_check_vectors must read only committed dimension, never an uncommitted failing first write."""
    with VectorDatabase(str(tmp_path / "dim_leak")) as db:
        orig_add = db.metadata_store.add
        entered = threading.Event()
        proceed = threading.Event()
        other_err = []

        def failing_add(records, **kw):
            entered.set()
            proceed.wait(timeout=5)
            raise RuntimeError("boom before commit")

        def writer1():
            try:
                db.store_embedding("a", [1.0, 0.0, 0.0])  # dim 3, will roll back
            except RuntimeError:
                pass

        def writer2():
            entered.wait(timeout=5)
            # Release writer1 shortly after writer2 enters _check_vectors (which blocks on read_lock
            # instead of observing uncommitted self.dimension=3!).
            threading.Timer(0.05, proceed.set).start()
            try:
                vecs = db._check_vectors([[1.0, 0.0, 0.0, 0.0]], 1)
                assert vecs.shape == (1, 4)
            except Exception as exc:
                other_err.append(exc)

        db.metadata_store.add = failing_add
        try:
            t1 = threading.Thread(target=writer1)
            t2 = threading.Thread(target=writer2)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
        finally:
            db.metadata_store.add = orig_add

        assert not other_err, other_err
        assert db.dimension is None
        db.store_embedding("ok", [1.0, 0.0, 0.0, 0.0])
        assert db.dimension == 4


def test_plan_filter_atomic_snapshot_prevents_phantom_miss_on_concurrent_relocation(tmp_path):
    """plan_filter() runs inside read_snapshot() so multi-clause queries never lose a relocated doc."""
    with VectorDatabase(str(tmp_path / "pf_snap"), dimension=2, auto_compact=0, slot_reuse_delay=300) as db:
        db.store_embeddings_batch(
            ["doc1", "doc2"],
            [[1.0, 0.0], [0.0, 1.0]],
            [{"a": 1, "b": 1}, {"a": 1, "b": 1}],
        )
        orig_eq = db.metadata_store._eq_rows
        calls = [0]

        def racy_eq(key, *args, **kw):
            res = orig_eq(key, *args, **kw)
            calls[0] += 1
            if calls[0] == 1:
                # Relocate doc1 from row 0 -> row 2 between key 'a' and key 'b' subqueries!
                t = threading.Thread(
                    target=lambda: db.update_embedding("doc1", [1.0, 0.0], {"a": 1, "b": 1})
                )
                t.start()
                t.join()
            return res

        db.metadata_store._eq_rows = racy_eq
        try:
            ids, scores, _ = db.find_most_similar([1.0, 0.0], metadata_filter={"a": 1, "b": 1}, k=1)
        finally:
            db.metadata_store._eq_rows = orig_eq
        assert ids == ["doc1"] and np.isclose(scores[0], 1.0)


def test_get_vector_slow_path_uses_single_read_snapshot(tmp_path):
    """get_vector() slow path reads layout_version and row_for atomically under read_snapshot()."""
    with VectorDatabase(str(tmp_path / "gv_snap"), dimension=4, auto_compact=0, slot_reuse_delay=0) as db:
        db.store_embedding("a", [1.0, 0.0, 0.0, 0.0])
        orig_lv = db.metadata_store.layout_version
        orig_read = db.vector_store.read
        step = [0]

        def racy_read(rows):
            if step[0] == 0:
                step[0] = -1  # suppress racy_lv during helper writes below
                # Delete "a", write garbage into slot 0 via failing tx, roll back (layout_version still 0).
                db.delete_embedding("a")
                orig_add = db.metadata_store.add
                db.metadata_store.add = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fail"))
                try:
                    db.store_embedding("garbage", [0.0, 1.0, 0.0, 0.0])
                except RuntimeError:
                    pass
                finally:
                    db.metadata_store.add = orig_add
                res = orig_read(rows)  # returns garbage [0,1,0,0]
                step[0] = 1  # arm racy_lv for get_vector()'s slow path
                return res
            return orig_read(rows)

        def racy_lv():
            lv = orig_lv()
            if step[0] == 1:
                step[0] = 2
                # Commit new "a" reusing slot 0 (bumps layout_version to 1) BETWEEN lv() and row_for()!
                t = threading.Thread(target=lambda: db.store_embedding("a", [0.0, 0.0, 1.0, 0.0]))
                t.start()
                t.join()
            return lv

        db.vector_store.read = racy_read
        db.metadata_store.layout_version = racy_lv
        try:
            got = db.get_vector("a")
        finally:
            db.vector_store.read = orig_read
            db.metadata_store.layout_version = orig_lv
        assert np.allclose(got, [0.0, 0.0, 1.0, 0.0], atol=1e-6), f"Returned uncommitted garbage {got}"
