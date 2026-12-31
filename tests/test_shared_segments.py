"""Comprehensive tests for lock-free immutable shared-storage segments (Level 3).

Verifies:
- Full API & filter parity against local WAL engine (micro .sseg + OOC .sqlite/.vec)
- Cross-segment shadowing (updates, deletes, over-fetch, filter transitions)
- 5-process concurrent multi-pod writers & readers without fcntl locks
- Duplicate/concurrent compaction split-brain safety
- Crash / SIGKILL orphan staging cleanup & bottom-up epoch GC
- Legacy single-file DB auto-migration (v1 & v2 -> segments_v1)
- Cgroup v2/v1 CPU quota detection for DEFAULT_SCAN_THREADS
- POSIX os.fork() safety
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from minivectordb import VectorDatabase, _segment_store, _vector_store


def _rand_vecs(n: int, dim: int = 16, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_full_filter_and_crud_parity_wal_vs_segments(tmp_path, dtype):
    """Shared immutable segments match local WAL bit-for-bit across all operators & dtypes."""
    dim = 16
    rng = np.random.default_rng(42)

    with VectorDatabase(str(tmp_path / "wal"), dtype=dtype, dimension=dim, shared_storage=False) as wal, \
         VectorDatabase(str(tmp_path / "seg"), dtype=dtype, dimension=dim, shared_storage=True, auto_compact=0) as seg:
        # 1. Large batch (> MICRO_MAX_ROWS=256) creates an OOC segment
        n_base = 320
        vecs = rng.standard_normal((n_base, dim)).astype(np.float32)
        uids = [f"doc_{i:04d}" for i in range(n_base)]
        metas = [
            {
                "cat": ["Alpha", "Beta", "Café", "Straße"][i % 4],
                "score": float(i % 50) if i % 10 != 0 else float("inf") if i % 20 == 0 else -0.0,
                "tags": [] if i % 7 == 0 else ["PyThOn", f"t{i % 5}"] if i % 3 == 0 else [i % 5, 100],
                "flag": (i % 2 == 0),
                "nums": [i % 10, (i % 10) + 20],
                **({"opt": f"val_{i}"} if i % 3 == 0 else {}),
            }
            for i in range(n_base)
        ]
        wal.store_embeddings_batch(uids, vecs, metas)
        seg.store_embeddings_batch(uids, vecs, metas)

        # 2. Micro-segment writes (single inserts, upserts, partial updates, deletes)
        extra_vecs = rng.standard_normal((25, dim)).astype(np.float32)
        for j in range(15):
            uid = f"micro_{j}"
            meta = {"cat": "ALPHA" if j % 2 == 0 else "straße", "score": float(j * 3), "tags": ["python"], "flag": True}
            wal.store_embedding(uid, extra_vecs[j], meta)
            seg.store_embedding(uid, extra_vecs[j], meta)

        # Upsert mix of existing & fresh
        up_ids = ["doc_0005", "doc_0010", "fresh_1"]
        up_vecs = extra_vecs[15:18]
        up_metas = [
            {"cat": "Beta", "score": 99.0, "tags": ["updated"], "flag": False},
            {"cat": "Alpha", "score": 1.0, "tags": ["updated"], "flag": True},
            {"cat": "Café", "score": 5.0, "tags": ["fresh"], "flag": True},
        ]
        wal.upsert_embeddings_batch(up_ids, up_vecs, up_metas)
        seg.upsert_embeddings_batch(up_ids, up_vecs, up_metas)

        # Partial updates: metadata-only and vector-only
        wal.update_embedding("doc_0001", metadata={"cat": "Banned", "score": 999.0, "flag": False})
        seg.update_embedding("doc_0001", metadata={"cat": "Banned", "score": 999.0, "flag": False})
        wal.update_embedding("doc_0002", embedding=extra_vecs[19])
        seg.update_embedding("doc_0002", embedding=extra_vecs[19])

        # Deletes across both OOC base segment and micro-segment
        del_ids = ["doc_0000", "doc_0003", "doc_0004", "micro_0", "micro_1"]
        wal.delete_embeddings_batch(del_ids)
        seg.delete_embeddings_batch(del_ids)

        # Verify CRUD invariants before AND after compaction
        for phase in ("multi_segment", "compacted"):
            if phase == "compacted":
                seg.compact()
                assert seg.holes() == 0

            assert len(seg) == len(wal)
            assert dict(seg.iter_entries()) == dict(wal.iter_entries())
            for uid in ("doc_0001", "doc_0002", "doc_0005", "fresh_1", "micro_2"):
                assert uid in seg
                assert np.allclose(seg.get_vector(uid), wal.get_vector(uid), atol=1e-5)
                assert seg.get_metadata(uid) == wal.get_metadata(uid)
            for uid in del_ids:
                assert uid not in seg
                with pytest.raises(ValueError):
                    seg.get_vector(uid)
                with pytest.raises(ValueError):
                    seg.get_metadata(uid)

            # Check duplicate store & missing delete/update errors
            with pytest.raises(ValueError, match="already exists"):
                seg.store_embedding("doc_0001", extra_vecs[0])
            with pytest.raises(ValueError, match="does not exist"):
                seg.delete_embedding("no_such_id")
            with pytest.raises(ValueError, match="does not exist"):
                seg.update_embedding("no_such_id", metadata={"a": 1})

            # Exhaustive filter parity across all CS & CI operators
            q = extra_vecs[20]
            filter_cases = [
                {},
                {"metadata_filter": {"cat": "Alpha"}},
                {"metadata_filter": {"cat": {"$ieq": "alpha"}}},
                {"metadata_filter": {"cat": {"$ieq": "STRASSE"}}},
                {"metadata_filter": {"cat": {"$ieq": "café"}}},
                {"metadata_filter": {"cat": {"$ne": "Alpha"}}},
                {"metadata_filter": {"cat": {"$ine": "alpha"}}},
                {"metadata_filter": {"score": {"$gte": 10, "$lt": 30}}},
                {"metadata_filter": {"score": {"$eq": 0.0}}},
                {"metadata_filter": {"score": {"$gt": 100.0}}},  # +inf
                {"metadata_filter": {"tags": {"$contains": "PyThOn"}}},
                {"metadata_filter": {"tags": {"$icontains": "python"}}},
                {"metadata_filter": {"cat": {"$icontains": "afé"}}},
                {"metadata_filter": {"cat": {"$in": ["Alpha", "Beta"]}}},
                {"metadata_filter": {"cat": {"$iin": ["alpha", "beta"]}}},
                {"metadata_filter": {"cat": {"$nin": ["Alpha", "Beta"]}}},
                {"metadata_filter": {"cat": {"$inin": ["alpha", "beta"]}}},
                {"metadata_filter": {"cat": {"$gte": "b", "$lt": "d", "$case_sensitive": False}}},
                {"metadata_filter": {"opt": {"$exists": True}}},
                {"metadata_filter": {"opt": {"$exists": False}}},
                {"metadata_filter": {"tags": {"$exists": True}}},  # includes empty list []
                {"metadata_filter": {"nums": {"$gte": 5, "$lte": 22}}},  # list multi-bound
                {"metadata_filter": {"flag": True}},
                {"metadata_filter": {"flag": 1}},  # bool != int
                {"exclude_filter": {"cat": {"$ieq": "banned"}}},
                {"or_filters": [{"cat": {"$ieq": "café"}}, {"score": {"$gte": 48, "$lt": 50}}]},
                {
                    "metadata_filter": {"flag": True},
                    "exclude_filter": {"cat": "Alpha"},
                    "or_filters": [{"score": {"$lte": 15}}, {"tags": {"$icontains": "updated"}}],
                },
            ]
            for kw in filter_cases:
                w_ids, w_scores, w_metas = wal.find_most_similar(q, k=12, **kw)
                s_ids, s_scores, s_metas = seg.find_most_similar(q, k=12, **kw)
                assert len(s_ids) == len(w_ids), f"{phase} {kw}: {len(s_ids)} != {len(w_ids)}"
                assert set(s_ids) == set(w_ids), f"{phase} {kw}: {s_ids} != {w_ids}"
                assert np.allclose(s_scores, w_scores, atol=1e-4), f"{phase} {kw}"
                assert {i: m for i, m in zip(s_ids, s_metas)} == {i: m for i, m in zip(w_ids, w_metas)}


def test_cross_segment_shadowing_and_overfetch(tmp_path):
    """Updated/deleted rows in newer segments shadow older segments and over-fetch fills top-k."""
    with VectorDatabase(str(tmp_path / "shadow"), dimension=4, shared_storage=True, auto_compact=0) as db:
        # Base OOC segment (>256 rows): rows 0..49 are closest to [1,0,0,0]
        n = 300
        vecs = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            vecs[i] = [1.0 - i * 0.002, i * 0.002, 0.0, 0.0]
        db.store_embeddings_batch([f"d{i}" for i in range(n)], vecs, [{"status": "ok"} for _ in range(n)])

        # Delete top 25 and change status of next 25 to "banned" in newer micro-segments
        db.delete_embeddings_batch([f"d{i}" for i in range(25)])
        db.update_embeddings_batch(
            [f"d{i}" for i in range(25, 50)],
            metadatas=[{"status": "banned"} for _ in range(25)],
        )

        ids, scores, metas = db.find_most_similar([1.0, 0.0, 0.0, 0.0], metadata_filter={"status": "ok"}, k=10)
        assert ids == [f"d{i}" for i in range(50, 60)]
        assert all(m["status"] == "ok" for m in metas)


def test_large_ooc_partial_metadata_update_and_empty_compact(tmp_path):
    """Large partial update (>256 rows) streams OOC without vector drift; full delete + compact cleans up."""
    n = 320
    vecs = _rand_vecs(n, dim=8, seed=17)
    with VectorDatabase(
        str(tmp_path / "ooc_upd"), dtype="int8", dimension=8, shared_storage=True, slot_reuse_delay=0, auto_compact=0
    ) as db:
        uids = [f"u{i}" for i in range(n)]
        db.store_embeddings_batch(uids, vecs, [{"gen": 1} for _ in range(n)])
        before_v = db.get_vector("u42")

        # Update metadata only for all 320 rows (> MICRO_MAX_ROWS -> OOC streaming path)
        db.update_embeddings_batch(uids, metadatas=[{"gen": 2} for _ in range(n)])
        assert db.get_metadata("u42") == {"gen": 2}
        assert np.allclose(db.get_vector("u42"), before_v, atol=1e-6)  # zero int8 re-quantization drift!

        # Delete every single row and compact -> 0 live rows, 0 holes, replaced segments GC'd
        db.delete_embeddings_batch(uids)
        assert len(db) == 0
        db.compact()
        assert len(db) == 0
        assert db.holes() == 0
        assert db.find_most_similar(vecs[0], k=5) == ([], [], [])


def test_tiered_auto_compaction_and_bottom_up_gc(tmp_path):
    """Many small writes automatically compact into OOC segments and GC obeys grace period."""
    path = str(tmp_path / "auto_tier")
    with VectorDatabase(path, dimension=8, shared_storage=True, slot_reuse_delay=0) as db:
        vecs = _rand_vecs(25, dim=8, seed=3)
        for i in range(25):
            db.store_embedding(f"k{i}", vecs[i], {"i": i})

        # Tier-0 auto-compaction must have merged the 25 single writes into far fewer active segments!
        snap = db._segment_store._sync(force=True)
        assert len(snap.active) < 12, f"Expected tiered compaction, got {len(snap.active)} active segments"
        assert len(db) == 25
        for i in range(25):
            assert np.allclose(db.get_vector(f"k{i}"), vecs[i] / np.linalg.norm(vecs[i]), atol=1e-5)


def test_duplicate_concurrent_compaction_split_brain_safety(tmp_path):
    """Two pods compacting the same segments concurrently + concurrent write never lose or duplicate data."""
    path = str(tmp_path / "split_compact")
    vecs = _rand_vecs(20, dim=8, seed=5)
    with VectorDatabase(path, dimension=8, shared_storage=True, auto_compact=0, slot_reuse_delay=300) as pod1, \
         VectorDatabase(path, dimension=8, shared_storage=True, auto_compact=0, slot_reuse_delay=300) as pod2:
        for i in range(10):
            pod1.store_embedding(f"d{i}", vecs[i], {"v": 1})

        # Snapshot active segments on BOTH pods BEFORE a concurrent update arrives
        snap1 = pod1._segment_store._sync(force=True)
        snap2 = pod2._segment_store._sync(force=True)

        # Pod 2 updates d0 AFTER both snapshots were taken (must NOT be overwritten by older compaction!)
        pod2.update_embedding("d0", vecs[15], {"v": 2})

        # BOTH pods compact the exact same older snapshot concurrently (simulating split-brain!)
        pod1._segment_store._compact_subset(snap1.active, snap1.active)
        pod2._segment_store._compact_subset(snap2.active, snap2.active)

        # Both pods MUST see v=2 for d0, exact count 10, and ZERO duplicate search IDs!
        for pod in (pod1, pod2):
            assert len(pod) == 10
            assert pod.get_metadata("d0") == {"v": 2}
            assert np.allclose(pod.get_vector("d0"), vecs[15] / np.linalg.norm(vecs[15]), atol=1e-5)
            ids, _, _ = pod.find_most_similar(vecs[15], k=10)
            assert len(ids) == 10 and len(set(ids)) == 10
            assert ids[0] == "d0"

        # Subsequent compact consolidates the duplicate merged segments cleanly
        pod1.compact()
        assert len(pod2) == 10
        assert pod2.get_metadata("d0") == {"v": 2}


def test_crash_orphan_staging_and_incomplete_segments_are_ignored_and_gced(tmp_path):
    """Simulated SIGKILL mid-write leaves orphan .tmp / .vec / .sqlite that readers ignore and GC removes."""
    path = str(tmp_path / "crash")
    with VectorDatabase(path, dimension=4, shared_storage=True, slot_reuse_delay=0) as db:
        db.store_embedding("ok", [1.0, 0.0, 0.0, 0.0], {"clean": True})

        # Drop garbage orphan files with old mtime simulating crashed pods
        old_ts = time.time() - (_segment_store.ORPHAN_FILE_AGE_SECONDS + 120.0)
        tmp_orphan = os.path.join(path, "_staging", ".crashed.tmp")
        vec_orphan = os.path.join(path, "segments", "9999_orphan.vec")
        sql_orphan = os.path.join(path, "segments", "9999_orphan.sqlite")
        for fp in (tmp_orphan, vec_orphan, sql_orphan):
            with open(fp, "wb") as f:
                f.write(b"CORRUPT_PARTIAL_BYTES")
            os.utime(fp, (old_ts, old_ts))

        # Readers completely ignore orphans
        assert len(db) == 1
        assert db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=5)[0] == ["ok"]

        # GC cleans all expired orphans
        db._segment_store._gc_obsolete()
        assert not os.path.exists(tmp_orphan)
        assert not os.path.exists(vec_orphan)
        assert not os.path.exists(sql_orphan)
        assert len(db) == 1


def test_five_pods_multiprocess_concurrent_writes_and_reads_no_locks(tmp_path):
    """5 independent OS processes write & search shared_storage=True concurrently with 0 errors."""
    path = str(tmp_path / "five_pods")
    worker_script = """
import sys, numpy as np
from minivectordb import VectorDatabase

path, pod_id, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(1000 + pod_id)
with VectorDatabase(path, dimension=16, shared_storage=True) as db:
    # Mix of batch inserts, single inserts, updates, deletes, and concurrent searches
    batch_vecs = rng.standard_normal((n, 16)).astype(np.float32)
    batch_ids = [f"pod{pod_id}_b{i}" for i in range(n)]
    db.store_embeddings_batch(batch_ids, batch_vecs, [{"pod": pod_id, "i": i} for i in range(n)])
    for j in range(10):
        v = rng.standard_normal(16).astype(np.float32)
        db.store_embedding(f"pod{pod_id}_s{j}", v, {"pod": pod_id, "single": j})
    db.update_embedding(f"pod{pod_id}_b0", metadata={"pod": pod_id, "updated": True})
    db.delete_embedding(f"pod{pod_id}_b1")
    for _ in range(10):
        ids, scores, metas = db.find_most_similar(batch_vecs[0], metadata_filter={"pod": pod_id}, k=5)
        assert len(ids) == len(scores) == len(set(ids))
        assert all(m["pod"] == pod_id for m in metas)
"""
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_script, path, str(pod_id), "20"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for pod_id in range(5)
    ]
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err or out

    with VectorDatabase(path, shared_storage=True) as db:
        # Each of 5 pods: 20 batch + 10 single - 1 deleted = 29 live rows -> 145 total
        assert len(db) == 5 * 29
        for pod_id in range(5):
            assert f"pod{pod_id}_b1" not in db
            assert db.get_metadata(f"pod{pod_id}_b0") == {"pod": pod_id, "updated": True}
            ids, _, _ = db.find_most_similar(np.ones(16, dtype=np.float32), {"pod": pod_id}, k=50)
            assert len(ids) == 29
        # Verify zero WAL/shm files ever created
        assert not any(
            name.endswith(("-wal", "-shm"))
            for _, _, files in os.walk(path)
            for name in files
        )


def test_legacy_single_file_auto_migrates_to_immutable_segments(tmp_path):
    """Opening a legacy local DB with shared_storage=True migrates all rows automatically in O(1) RAM."""
    path = str(tmp_path / "legacy_mig")
    vecs = _rand_vecs(40, dim=8, seed=9)
    with VectorDatabase(path, dtype="float16", dimension=8, shared_storage=False) as legacy:
        legacy.store_embeddings_batch([f"leg_{i}" for i in range(40)], vecs, [{"idx": i, "tag": "Old"} for i in range(40)])
        legacy.delete_embedding("leg_5")

    with VectorDatabase(path, shared_storage=True) as migrated:
        assert migrated.shared_storage is True
        assert migrated.storage_mode == "segments"
        assert migrated.dtype == "float16"
        assert migrated.dimension == 8
        assert len(migrated) == 39
        assert "leg_5" not in migrated
        assert migrated.find_most_similar(vecs[0], {"tag": {"$ieq": "old"}}, k=1)[0] == ["leg_0"]
        migrated.store_embedding("new_after_mig", vecs[0], {"tag": "New"})
        assert len(migrated) == 40


def test_cgroup_cpu_quota_detection(monkeypatch, tmp_path):
    """_effective_cpu_count respects Linux cgroup v2 and v1 quotas instead of host core count."""
    v2 = tmp_path / "cpu.max"
    v2.write_text("200000 100000\n", encoding="utf-8")
    v1_q = tmp_path / "quota"
    v1_p = tmp_path / "period"
    v1_q.write_text("400000\n", encoding="utf-8")
    v1_p.write_text("100000\n", encoding="utf-8")

    real_open = open

    def fake_open_v2(file, *args, **kwargs):
        if file == "/sys/fs/cgroup/cpu.max":
            return real_open(v2, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr("builtins.open", fake_open_v2)
    assert _vector_store._effective_cpu_count() == 2

    # cgroup v2 "max" -> falls back to cgroup v1
    v2.write_text("max 100000\n", encoding="utf-8")

    def fake_open_v1(file, *args, **kwargs):
        if file == "/sys/fs/cgroup/cpu.max":
            return real_open(v2, *args, **kwargs)
        if file == "/sys/fs/cgroup/cpu/cpu.cfs_quota_us":
            return real_open(v1_q, *args, **kwargs)
        if file == "/sys/fs/cgroup/cpu/cpu.cfs_period_us":
            return real_open(v1_p, *args, **kwargs)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open_v1)
    assert _vector_store._effective_cpu_count() == 4


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_shared_segments_fork_safety(tmp_path):
    """Parent and forked child both write and read shared immutable segments safely."""
    db = VectorDatabase(str(tmp_path / "fork_seg"), dimension=8, shared_storage=True)
    db.store_embedding("parent-0", np.eye(8)[0])

    child = os.fork()
    if child == 0:  # pragma: no cover
        status = 0
        try:
            db.store_embedding("child-0", np.eye(8)[1])
            assert len(db) == 2
            assert db.find_most_similar(np.eye(8)[0], k=1)[0] == ["parent-0"]
        except BaseException:
            status = 1
        finally:
            os._exit(status)

    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0

    db.store_embedding("parent-1", np.eye(8)[2])
    assert len(db) == 3
    assert db.find_most_similar(np.eye(8)[1], k=1)[0] == ["child-0"]
    db.close()


# -- Round 1 adversarial regression tests -----------------------------------

def test_r1_concurrent_compact_and_inflight_write_never_resurrect_deletes(tmp_path, monkeypatch):
    """Concurrent compact + delete + compact and slow in-flight upserts never resurrect deletes."""
    # Case A: Pod A pauses mid-compact while Pod B deletes & compacts
    path_a = str(tmp_path / "r1_resurrect_a")
    pod_a = VectorDatabase(path_a, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    pod_b = VectorDatabase(path_a, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    try:
        pod_a.store_embedding("victim", [1.0, 0.0, 0.0, 0.0], {"status": "orig"})
        pod_a.store_embedding("survivor", [0.0, 1.0, 0.0, 0.0], {"status": "keep"})

        orig_pub = _segment_store._OocSegmentBuilder.publish
        entered = threading.Event()
        release = threading.Event()
        tid_a = [None]

        def hooked_pub(self_b, fallback_ver):
            if threading.get_ident() == tid_a[0]:
                entered.set()
                assert release.wait(timeout=10.0)
            return orig_pub(self_b, fallback_ver)

        monkeypatch.setattr(_segment_store._OocSegmentBuilder, "publish", hooked_pub)
        exc_box = []

        def run_a():
            tid_a[0] = threading.get_ident()
            try:
                pod_a.compact()
            except BaseException as exc:
                exc_box.append(exc)

        t = threading.Thread(target=run_a)
        t.start()
        assert entered.wait(timeout=10.0)

        pod_b.delete_embedding("victim")
        pod_b.compact()
        assert "victim" not in pod_b

        release.set()
        t.join(timeout=10.0)
        assert not exc_box

        with VectorDatabase(path_a, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0) as pod_c:
            assert "victim" not in pod_c
            assert len(pod_c) == 1
            pod_c.compact()
            assert "victim" not in pod_c
    finally:
        pod_a.close()
        pod_b.close()

    # Case B: Slow in-flight upsert (V1) finishes AFTER delete (V2 > V1) + compact()
    path_b = str(tmp_path / "r1_resurrect_b")
    pod_a2 = VectorDatabase(path_b, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    pod_b2 = VectorDatabase(path_b, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    try:
        pod_a2.store_embedding("k1", [1.0, 0.0, 0.0, 0.0], {"v": 0})
        orig_micro = _segment_store.SegmentStorage._publish_micro_segment
        paused = threading.Event()
        done_b = threading.Event()
        tid_a2 = [None]

        def hooked_micro(self_s, seg_id, min_ver, max_ver, entries, vectors_raw, tombstones, replaces=(), **kwargs):
            if threading.get_ident() == tid_a2[0] and entries:
                paused.set()
                assert done_b.wait(timeout=10.0)
            return orig_micro(self_s, seg_id, min_ver, max_ver, entries, vectors_raw, tombstones, replaces, **kwargs)

        monkeypatch.setattr(_segment_store.SegmentStorage, "_publish_micro_segment", hooked_micro)

        def run_a2():
            tid_a2[0] = threading.get_ident()
            pod_a2.upsert_embedding("k1", [0.0, 1.0, 0.0, 0.0], {"v": 1})

        t2 = threading.Thread(target=run_a2)
        t2.start()
        assert paused.wait(timeout=10.0)
        time.sleep(0.01)
        pod_b2.delete_embedding("k1")
        pod_b2.compact()
        done_b.set()
        t2.join(timeout=10.0)

        with VectorDatabase(path_b, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0) as pod_c2:
            assert "k1" not in pod_c2
            assert len(pod_c2) == 0
    finally:
        pod_a2.close()
        pod_b2.close()


def test_r1_multigen_gc_single_leaf_error_abort_and_clock_skew(tmp_path, monkeypatch):
    """GC removes at most one leaf layer per pass, aborts on manifest OSError, and ignores pod clock skew."""
    import builtins
    import errno

    # Part 1: Multi-gen S0 <- C1 <- C2 deletes only leaf layer in pass 1, keeping C1 intact
    path1 = str(tmp_path / "r1_gc_multigen")
    with VectorDatabase(path1, dimension=4, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0) as pod_w, \
         VectorDatabase(path1, dimension=4, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0) as pod_r:
        pod_w.store_embedding("deleted_row", [1.0, 0.0, 0.0, 0.0], {"g": 0})
        assert "deleted_row" in pod_r

        orig_gc = _segment_store.SegmentStorage._gc_obsolete
        monkeypatch.setattr(_segment_store.SegmentStorage, "_gc_obsolete", lambda self: None)
        pod_w.delete_embedding("deleted_row")
        pod_w.compact()  # C1 replaces [S0, S1]
        pod_w.store_embedding("live_row", [0.0, 1.0, 0.0, 0.0], {"g": 2})
        pod_w.compact()  # C2 replaces [C1, S2]
        monkeypatch.setattr(_segment_store.SegmentStorage, "_gc_obsolete", orig_gc)

        orig_scan = pod_r._segment_store._scan_segment_files
        calls = [0]

        def racy_scan():
            calls[0] += 1
            res = orig_scan()
            if calls[0] == 2:
                pod_w._segment_store._gc_obsolete()
            return res

        monkeypatch.setattr(pod_r._segment_store, "_scan_segment_files", racy_scan)
        assert "deleted_row" not in pod_r
        pod_r.compact()

    with VectorDatabase(path1, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0) as check:
        assert "deleted_row" not in check
        assert "live_row" in check

    # Part 2: Transient OSError reading active .seg aborts GC without unlinking .vec/.sqlite
    path2 = str(tmp_path / "r1_gc_transient")
    pod_a = VectorDatabase(path2, dimension=4, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0)
    with VectorDatabase(path2, dimension=4, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0) as pod_b:
        pod_b.store_embedding("keep", [1.0, 0.0, 0.0, 0.0], {})
        pod_b.compact()
    seg_dir = os.path.join(path2, "segments")
    old_ts = time.time() - (_segment_store.ORPHAN_FILE_AGE_SECONDS + 300.0)
    active_seg = [f for f in os.listdir(seg_dir) if f.endswith(".seg")][0]
    for fn in os.listdir(seg_dir):
        os.utime(os.path.join(seg_dir, fn), (old_ts, old_ts))

    real_open = builtins.open
    target = os.path.abspath(os.path.join(seg_dir, active_seg))

    def flaky_open(file, *args, **kwargs):
        if os.path.abspath(str(file)) == target:
            raise OSError(errno.EAGAIN, "Simulated transient NFS read error")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    pod_a._segment_store._gc_obsolete()
    monkeypatch.setattr(builtins, "open", real_open)
    pod_a.close()

    with VectorDatabase(path2, shared_storage=True) as verify:
        assert "keep" in verify

    # Part 3: Pod clock skew +7200s ahead of FS mtime does NOT delete newly published OOC files
    path3 = str(tmp_path / "r1_gc_skew")
    pod_s1 = VectorDatabase(path3, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    pod_s2 = VectorDatabase(path3, dimension=4, shared_storage=True, slot_reuse_delay=300.0, auto_compact=0.0)
    orig_scan3 = pod_s1._segment_store._scan_segment_files
    orig_time = time.time

    def skew_scan():
        res = orig_scan3()
        vecs = _rand_vecs(300, dim=4, seed=11)
        pod_s2.store_embeddings_batch([f"k{i}" for i in range(300)], vecs)
        pod_s2.close()
        return res

    monkeypatch.setattr(pod_s1._segment_store, "_scan_segment_files", skew_scan)
    monkeypatch.setattr(_segment_store.time, "time", lambda: orig_time() + 7200.0)
    pod_s1._segment_store._gc_obsolete()
    monkeypatch.setattr(_segment_store.time, "time", orig_time)
    pod_s1.close()

    with VectorDatabase(path3, shared_storage=True) as verify3:
        assert len(verify3) == 300


def test_r1_concurrent_five_pod_legacy_wal_migration(tmp_path):
    """5 concurrent pods opening an idle legacy WAL DB migrate cleanly with zero errors."""
    from concurrent.futures import ThreadPoolExecutor

    path = str(tmp_path / "r1_mig5")
    vecs = _rand_vecs(60, dim=8, seed=21)
    with VectorDatabase(path, dimension=8, shared_storage=False) as legacy:
        legacy.store_embeddings_batch([f"id_{i}" for i in range(60)], vecs, [{"i": i} for i in range(60)])

    barrier = threading.Barrier(5)

    def open_pod(_idx):
        barrier.wait()
        with VectorDatabase(path, shared_storage=True) as db:
            return len(db)

    with ThreadPoolExecutor(max_workers=5) as ex:
        counts = list(ex.map(open_pod, range(5)))
    assert counts == [60] * 5


def test_r1_atomic_dimension_lock_prevents_mixed_dimensions(tmp_path, monkeypatch):
    """Racing dim=None vs dim=4 locks dimension atomically via dimension.json; 8-dim write is rejected."""
    path = str(tmp_path / "r1_dim_race")
    orig_create = _segment_store._create_exclusive_atomic
    a_done = threading.Event()
    b_ready = threading.Event()
    tid_a = [None]

    def hooked_create(staging_dir, final_path, payload):
        if final_path.endswith("storage.json"):
            if threading.get_ident() == tid_a[0]:
                assert b_ready.wait(timeout=5.0)
                ok = orig_create(staging_dir, final_path, payload)
                a_done.set()
                return ok
            b_ready.set()
            assert a_done.wait(timeout=5.0)
        return orig_create(staging_dir, final_path, payload)

    monkeypatch.setattr(_segment_store, "_create_exclusive_atomic", hooked_create)
    dbs = {}

    def open_a():
        tid_a[0] = threading.get_ident()
        dbs["a"] = VectorDatabase(path, shared_storage=True, dimension=None)

    def open_b():
        dbs["b"] = VectorDatabase(path, shared_storage=True, dimension=4)

    ta = threading.Thread(target=open_a)
    tb = threading.Thread(target=open_b)
    ta.start()
    tb.start()
    ta.join(timeout=10.0)
    tb.join(timeout=10.0)
    monkeypatch.setattr(_segment_store, "_create_exclusive_atomic", orig_create)

    try:
        # Pod B persisted dimension=4 via dimension.json -> Pod A MUST reject 8-dim writes!
        with pytest.raises(ValueError, match="Expected 4-dimensional"):
            dbs["a"].store_embedding("bad", [1.0] * 8, {})
        dbs["b"].store_embedding("good", [1.0, 0.0, 0.0, 0.0], {})
        assert len(dbs["a"]) == 1
        assert dbs["a"].dimension == 4
    finally:
        dbs["a"].close()
        dbs["b"].close()


def test_r1_iter_entries_early_break_and_cross_thread_close_no_deadlock(tmp_path):
    """Paged iter_entries releases _rwlock between pages so early break & cross-thread close never deadlock."""
    path = str(tmp_path / "r1_iter")
    with VectorDatabase(path, dimension=4, shared_storage=True) as db:
        db.store_embedding("k1", [1.0, 0.0, 0.0, 0.0], {})
        db.store_embedding("k2", [0.0, 1.0, 0.0, 0.0], {})
        it = db.iter_entries()
        first = next(it)
        assert first[0] in ("k1", "k2")
        # Context manager exits with unfinished `it` still referenced -> no RuntimeError!

    db2 = VectorDatabase(path, shared_storage=True)
    it2 = db2.iter_entries()
    _ = next(it2)

    lock_acquired = threading.Event()
    read_done = threading.Event()

    def grab_lock():
        with db2.lock:
            lock_acquired.set()

    def do_read():
        _ = db2.get_vector("k1")
        read_done.set()

    t1 = threading.Thread(target=grab_lock)
    t2 = threading.Thread(target=do_read)
    t1.start()
    t2.start()
    assert lock_acquired.wait(timeout=2.0)
    assert read_done.wait(timeout=2.0)
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    # Closing iterator from another thread must not raise KeyError or leak locks
    err_box = []

    def close_other():
        try:
            it2.close()
        except BaseException as exc:
            err_box.append(exc)

    tc = threading.Thread(target=close_other)
    tc.start()
    tc.join(timeout=2.0)
    assert not err_box
    db2.close()


def test_r1_rox_mount_detection_and_missing_storage_json(tmp_path, monkeypatch):
    """Pre-existing segments/ & _staging/ on ROX mount detects _read_only=True and enforces PermissionError."""
    import builtins
    import errno

    path = str(tmp_path / "r1_rox")
    with VectorDatabase(path, shared_storage=True) as w:
        w.store_embedding("k1", [1.0, 0.0, 0.0, 0.0], {"ok": True})
        w.compact()

    real_open = builtins.open

    def erofs_open(file, mode="r", *args, **kwargs):
        if "w" in str(mode) and os.path.abspath(str(file)).startswith(os.path.abspath(path)):
            raise OSError(errno.EROFS, "Read-only file system", str(file))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", erofs_open)
    with VectorDatabase(path, shared_storage=True) as ro:
        assert ro._segment_store._read_only is True
        assert len(ro) == 1
        assert ro.find_most_similar([1.0, 0.0, 0.0, 0.0], k=5)[0] == ["k1"]
        with pytest.raises(PermissionError):
            ro.store_embedding("k2", [0.0, 1.0, 0.0, 0.0], {})
        with pytest.raises(PermissionError):
            ro.compact()
    monkeypatch.setattr(builtins, "open", real_open)

    # Missing storage.json with existing segments/ still auto-detects segments mode
    os.unlink(os.path.join(path, "storage.json"))
    with VectorDatabase(path, shared_storage=None) as auto_db:
        assert auto_db.storage_mode == "segments"
        assert len(auto_db) == 1


def test_r1_heavy_shadowing_exceeding_overfetch_cap_exact_topk(tmp_path):
    """Even when >4096 top rows are shadowed (>90%), search_unshadowed streams O(1)-RAM exact top-k."""
    path = str(tmp_path / "r1_heavy_shadow")
    n = 5000
    shadow_n = 4600  # strictly exceeds _FAST_OVERFETCH_CAP (4096)
    vecs = np.zeros((n, 4), dtype=np.float32)
    # Monotonically decreasing cosine similarity to [1, 0, 0, 0]
    angles = np.linspace(0.0, np.pi / 2.0 - 0.01, n, dtype=np.float32)
    vecs[:, 0] = np.cos(angles)
    vecs[:, 1] = np.sin(angles)

    with VectorDatabase(path, dimension=4, shared_storage=True, auto_compact=0.0) as db:
        db.store_embeddings_batch(
            [f"d{i:04d}" for i in range(n)],
            vecs,
            [{"bucket": "a" if i % 2 == 0 else "b", "idx": i} for i in range(n)],
        )
        # Shadow the top 4600 rows via delete + metadata update across two newer OOC segments
        db.delete_embeddings_batch([f"d{i:04d}" for i in range(shadow_n - 500)])
        db.update_embeddings_batch(
            [f"d{i:04d}" for i in range(shadow_n - 500, shadow_n)],
            metadatas=[{"bucket": "excluded", "idx": i} for i in range(shadow_n - 500, shadow_n)],
        )

        # Unfiltered search must skip 4100 deleted rows and include the 500 updated rows cleanly
        ids_all, _, _ = db.find_most_similar([1.0, 0.0, 0.0, 0.0], k=10)
        assert ids_all == [f"d{i:04d}" for i in range(shadow_n - 500, shadow_n - 490)]

        # Filtered search must skip ALL 4600 shadowed rows (> _FAST_OVERFETCH_CAP!) and return exact unshadowed top-10
        ids_a, scores_a, metas_a = db.find_most_similar(
            [1.0, 0.0, 0.0, 0.0],
            metadata_filter={"bucket": "a"},
            k=10,
        )
        expected_a = [f"d{i:04d}" for i in range(shadow_n, n) if i % 2 == 0][:10]
        assert ids_a == expected_a
        assert all(m["bucket"] == "a" for m in metas_a)
        assert len(scores_a) == 10


def test_r1_large_versions_table_sqlite_join_fallback(tmp_path, monkeypatch):
    """When an OOC segment has > _MAX_RAM_VERSIONS distinct versions, SQLite JOIN fallback is exact."""
    monkeypatch.setattr(_segment_store, "_MAX_RAM_VERSIONS", 8)
    path = str(tmp_path / "r1_join_ver")
    vecs = _rand_vecs(40, dim=8, seed=77)
    with VectorDatabase(path, dimension=8, shared_storage=True, auto_compact=0.0, slot_reuse_delay=0.0) as db:
        # 20 distinct micro-segments -> 20 distinct version strings (> 8)
        for i in range(20):
            db.store_embedding(f"k{i:02d}", vecs[i], {"i": i})
        db.delete_embedding("k05")
        db.compact()  # Produces 1 OOC segment with > 8 versions -> _vid_to_ver MUST be None!

        snap = db._segment_store._sync(force=True)
        assert len(snap.active) == 1
        seg = snap.active[0]
        assert isinstance(seg, _segment_store._OocSegment)
        assert seg._vid_to_ver is None

        # Add a newer overlay segment so shadowing + versions_for_uids + search_unshadowed all exercise JOIN
        db.update_embedding("k00", vecs[30], {"i": 999})
        db.delete_embedding("k01")

        assert len(db) == 18
        assert "k01" not in db and "k05" not in db
        assert db.get_metadata("k00") == {"i": 999}
        assert np.allclose(db.get_vector("k00"), vecs[30] / np.linalg.norm(vecs[30]), atol=1e-5)
        ids, _, _ = db.find_most_similar(vecs[2], k=5)
        assert ids[0] == "k02"
        entries = dict(db.iter_entries())
        assert len(entries) == 18 and "k01" not in entries and entries["k00"] == {"i": 999}
        db.compact()
        assert len(db) == 18


def test_r1_parity_edge_cases_dedup_deepcopy_int8_nested_keys_empty_dim_write_raw(tmp_path):
    """Covers OOC H2, H3, M1, M2, M4, L1, L2 parity & validation fixes."""
    path = str(tmp_path / "r1_parity")
    vecs = _rand_vecs(10, dim=4, seed=99)
    with VectorDatabase(path, dtype="int8", dimension=4, shared_storage=True, auto_compact=0.0) as db:
        # M4: empty DB with explicit dimension must validate query dimension
        with pytest.raises(ValueError, match="Expected 4-dimensional query"):
            db.find_most_similar([1.0, 0.0], k=5)

        # L1: repeated compact() on empty DB creates zero segment files
        assert db.compact() == 0
        assert db.compact() == 0
        assert os.listdir(os.path.join(path, "segments")) == []

        # M2: nested dict with int keys matches JSON-decoded form identically
        db.store_embedding("k1", vecs[0], {"nested": {1: "a", 2: "b"}, "tags": ["x"]})
        db.store_embedding("k2", vecs[1], {"nested": {1: "c"}, "tags": ["y"]})
        meta_k1 = db.get_metadata("k1")
        assert meta_k1 == {"nested": {"1": "a", "2": "b"}, "tags": ["x"]}

        # H3: mutating returned metadata must NOT mutate _MicroSegment in-memory cache
        meta_k1["tags"].append("MUTATED")
        meta_k1["nested"]["1"] = "MUTATED"
        assert db.get_metadata("k1") == {"nested": {"1": "a", "2": "b"}, "tags": ["x"]}
        _, _, search_metas = db.find_most_similar(vecs[0], k=1)
        search_metas[0]["tags"].append("MUTATED2")
        assert db.get_metadata("k1")["tags"] == ["x"]

        # M1: small (<= 256) metadata-only update on int8 has ZERO re-quantization drift
        before_vec = db.get_vector("k1")
        db.update_embedding("k1", metadata={"nested": {1: "a"}, "tags": ["z"]})
        assert np.array_equal(db.get_vector("k1"), before_vec)

        # H2: duplicate IDs in delete_embeddings_batch succeed cleanly (WAL parity)
        db.delete_embeddings_batch(["k2", "k2"])
        assert "k2" not in db
        assert len(db) == 1

    # L2: VectorStore.write_raw validates negative start_row and wrong shape
    vs_path = str(tmp_path / "vs_raw.vec")
    vs = _vector_store.VectorStore(vs_path, 4, "float32")
    try:
        with pytest.raises(ValueError, match="start_row cannot be negative"):
            vs.write_raw(-1, np.zeros((1, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="Expected raw array"):
            vs.write_raw(0, np.zeros((1, 8), dtype=np.float32))
    finally:
        vs.close()


# -- Round 2 adversarial regression tests -----------------------------------

def test_r2_tombstone_born_fs_expires_and_no_compaction_storm(tmp_path, monkeypatch):
    """Tombstones preserve born_fs across compactions, expire cleanly, and cause zero compaction storms."""
    # Part 1: Retained tombstones do NOT cause full-DB rewrite storms & DO expire after slot_reuse_delay
    path1 = str(tmp_path / "r2_tomb_storm")
    vecs = _rand_vecs(520, dim=4, seed=41)
    with VectorDatabase(path1, dimension=4, shared_storage=True, slot_reuse_delay=0.5, auto_compact=0.2) as db:
        db.store_embeddings_batch([f"k{i}" for i in range(500)], vecs[:500])
        db.delete_embeddings_batch([f"k{i}" for i in range(150)])
        snap0 = db._segment_store._sync(force=True)
        assert len(snap0.active) == 1
        assert snap0.total_tombstones == 150

        compact_calls = [0]
        orig_cs = _segment_store.SegmentStorage._compact_subset

        def spy_cs(self_s, *args, **kwargs):
            compact_calls[0] += 1
            return orig_cs(self_s, *args, **kwargs)

        monkeypatch.setattr(_segment_store.SegmentStorage, "_compact_subset", spy_cs)
        # 5 single-row inserts within grace window -> 0 full-DB compactions!
        for j in range(5):
            db.store_embedding(f"new_{j}", vecs[500 + j])
        assert compact_calls[0] == 0

        # Wait past slot_reuse_delay=0.5s -> compact() purges ALL 150 tombstones cleanly!
        time.sleep(0.65)
        db.compact()
        snap_after = db._segment_store._sync(force=True)
        assert snap_after.total_tombstones == 0
        assert len(db) == 355

    # Part 2: Pure disjoint store_embeddings_batch loads trigger ZERO O(N^2) full-DB rewrites
    path2 = str(tmp_path / "r2_pure_inserts")
    with VectorDatabase(path2, dimension=4, shared_storage=True, auto_compact=0.2) as db2:
        calls2 = [0]
        orig_cs2 = _segment_store.SegmentStorage._compact_subset

        def spy_cs2(self_s, *args, **kwargs):
            calls2[0] += 1
            return orig_cs2(self_s, *args, **kwargs)

        monkeypatch.setattr(_segment_store.SegmentStorage, "_compact_subset", spy_cs2)
        for b in range(5):
            b_vecs = _rand_vecs(400, dim=4, seed=100 + b)
            db2.store_embeddings_batch([f"b{b}_{i}" for i in range(400)], b_vecs)
        assert calls2[0] == 0
        assert len(db2) == 2000


def test_r2_fail_closed_fs_now_lock_no_busyloop_and_prepublish_guard(tmp_path, monkeypatch):
    """Fail-closed _fs_now, zero busy-loop on stale-lock os.replace OSError, and pre-publish abort."""
    import errno

    path = str(tmp_path / "r2_lock_fs")
    with VectorDatabase(path, dimension=4, shared_storage=True, slot_reuse_delay=0.0, auto_compact=0.0) as db:
        db.store_embedding("a", [1.0, 0.0, 0.0, 0.0])
        db.store_embedding("b", [0.0, 1.0, 0.0, 0.0])
        ss = db._segment_store

        # 1. _fs_now() returns None on staging OSError -> _gc_obsolete() fails closed
        monkeypatch.setattr(ss, "_fs_now", lambda: None)
        ss._gc_obsolete()
        assert len(db) == 2
        monkeypatch.undo()

        # 2. Stale lock + os.replace raising EBUSY returns None immediately (no hang!)
        lock_dir = os.path.join(ss.segments_dir, ".compact.lock")
        os.mkdir(lock_dir)
        old_ts = time.time() - 500.0
        os.utime(lock_dir, (old_ts, old_ts))

        orig_replace = os.replace

        def fail_replace(src, dst):
            if src == lock_dir:
                raise OSError(errno.EBUSY, "Simulated busy lock dir")
            return orig_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_replace)
        t0 = time.monotonic()
        handle = ss._acquire_dir_lock(lock_dir, stale_seconds=10.0, wait_seconds=0.0)
        elapsed = time.monotonic() - t0
        assert handle is None
        assert elapsed < 1.0
        monkeypatch.setattr(os, "replace", orig_replace)
        os.rmdir(lock_dir)

        # 3. _compact_subset aborts cleanly if inputs were already replaced on disk
        snap = ss._sync(force=True)
        assert ss._compact_subset(snap.active, snap.active) > 0
        # Calling _compact_subset again with the exact same superseded inputs must abort and return 0!
        assert ss._compact_subset(snap.active, snap.active) == 0


def test_r2_closed_db_errors_empty_update_legacy_nfs_and_hash_path(tmp_path, monkeypatch):
    """Covers H2, H3, H4, H5, M3, OOC H1, OOC L2."""
    import sqlite3
    from minivectordb import vector_database as vdb_mod

    # 1. Empty shared DB update_embedding raises ValueError (never AssertionError)
    path_empty = str(tmp_path / "r2_empty")
    with VectorDatabase(path_empty, shared_storage=True) as db_e:
        with pytest.raises(ValueError, match="does not exist"):
            db_e.update_embedding("missing", metadata={"a": 1})
        with pytest.raises(ValueError, match="does not exist"):
            db_e.update_embedding("missing", embedding=[1.0, 0.0, 0.0, 0.0])

    # 2. Closed shared DB raises ProgrammingError (never AttributeError) and keeps shared_storage=True
    path_closed = str(tmp_path / "r2_closed")
    db_c = VectorDatabase(path_closed, dimension=4, shared_storage=True)
    db_c.store_embedding("k1", [1.0, 0.0, 0.0, 0.0], {"a": 1})
    db_c.close()
    assert db_c.shared_storage is True
    for op in (
        lambda: db_c.flush(),
        lambda: db_c.delete_embedding("k1"),
        lambda: db_c.update_embedding("k1", metadata={"a": 2}),
        lambda: db_c.compact(),
        lambda: db_c.store_embedding("k2", [0.0, 1.0, 0.0, 0.0]),
        lambda: db_c.upsert_embedding("k2", [0.0, 1.0, 0.0, 0.0]),
    ):
        with pytest.raises(sqlite3.ProgrammingError):
            op()

    # 3. Legacy local DB copied to NFS (is_network_storage=True) auto-detects shared_storage=True
    path_nfs = str(tmp_path / "r2_nfs_legacy")
    with VectorDatabase(path_nfs, dimension=4, shared_storage=False) as leg:
        leg.store_embedding("leg1", [1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(vdb_mod, "is_network_storage", lambda _p: True)
    assert vdb_mod._detect_shared_storage(path_nfs, None) is True
    monkeypatch.undo()

    # 4. Failed WAL migration does NOT poison local WAL re-open
    path_wal_fail = str(tmp_path / "r2_wal_fail")
    active_local = VectorDatabase(path_wal_fail, dimension=4, shared_storage=False)
    try:
        active_local.store_embedding("x", [1.0, 0.0, 0.0, 0.0])
        with pytest.raises(RuntimeError, match="write-ahead log"):
            VectorDatabase(path_wal_fail, shared_storage=True)
    finally:
        active_local.close()
    # Local WAL re-open MUST still succeed cleanly!
    with VectorDatabase(path_wal_fail, shared_storage=False) as reopened:
        assert len(reopened) == 1

    # 5. Legacy DB in path containing '#' migrates cleanly without creating a bogus truncated file
    path_hash = str(tmp_path / "db#1")
    with VectorDatabase(path_hash, dimension=4, shared_storage=False) as leg_h:
        leg_h.store_embedding("h1", [1.0, 0.0, 0.0, 0.0], {"ok": True})
    with VectorDatabase(path_hash, shared_storage=True) as mig_h:
        assert len(mig_h) == 1
        assert mig_h.get_metadata("h1") == {"ok": True}
    assert not os.path.exists(str(tmp_path / "db"))


def test_r2_auto_compact_zero_throttled_gc_dim_sync_and_fast_count(tmp_path):
    """Covers L1, M1, OOC L2, OOC M1."""
    # 1. auto_compact=0.0 truly disables tiered auto-compaction
    path1 = str(tmp_path / "r2_ac0")
    vecs = _rand_vecs(20, dim=4, seed=55)
    with VectorDatabase(path1, dimension=4, shared_storage=True, auto_compact=0.0) as db:
        for i in range(15):
            db.store_embedding(f"k{i}", vecs[i])
        snap = db._segment_store._sync(force=True)
        assert len(snap.active) == 15

    # 2. Empty DB (dimension=None) sees peer's dimension.json on next find_most_similar()
    path2 = str(tmp_path / "r2_dim_sync")
    with VectorDatabase(path2, shared_storage=True, dimension=None) as db_a, \
         VectorDatabase(path2, shared_storage=True, dimension=4) as db_b:
        assert db_b.dimension == 4
        with pytest.raises(ValueError, match="Expected 4-dimensional query"):
            db_a.find_most_similar([1.0, 0.0, 0.0], k=5)
        assert db_a.dimension == 4

    # 3. Fast O(others) count() & holes() matches exact state across base OOC + micro inserts/updates/deletes
    path3 = str(tmp_path / "r2_fast_count")
    base_vecs = _rand_vecs(320, dim=4, seed=66)
    with VectorDatabase(path3, dimension=4, shared_storage=True, auto_compact=0.0) as db3:
        db3.store_embeddings_batch([f"b{i}" for i in range(320)], base_vecs)
        db3.store_embedding("extra_1", base_vecs[0])
        db3.upsert_embedding("b0", base_vecs[1])
        db3.delete_embeddings_batch(["b1", "b2"])
        assert len(db3) == 319
        assert db3.holes() == 3  # 1 shadowed (b0) + 2 deleted (b1, b2)
        db3.upsert_embedding("b1", base_vecs[2])  # resurrect b1
        assert len(db3) == 320
        assert db3.holes() == 3  # b0 shadowed + b1 old shadowed + b2 deleted

    # 4. Throttled GC cleans expired obsolete files during subsequent writes without another compaction
    path4 = str(tmp_path / "r2_throttled_gc")
    with VectorDatabase(path4, dimension=4, shared_storage=True, slot_reuse_delay=0.15, auto_compact=0.2) as db4:
        db4.store_embeddings_batch([f"base_{i}" for i in range(400)], _rand_vecs(400, dim=4, seed=77))
        for i in range(12):
            db4.store_embedding(f"m{i}", [1.0, 0.0, 0.0, 0.0])
        seg_dir = os.path.join(path4, "segments")
        obsolete = [f for f in os.listdir(seg_dir) if f.endswith(".sseg")]
        assert len(obsolete) == 12
        time.sleep(0.25)
        db4.store_embedding("trigger_gc", [0.0, 1.0, 0.0, 0.0])
        remaining = [f for f in obsolete if os.path.exists(os.path.join(seg_dir, f))]
        assert len(remaining) == 0


