"""SQLite connections must be closed after each store operation.

Regression test for the unclosed-connection bug: a bare
``with sqlite3.connect(path) as conn`` commits/rolls back but does not close
the connection, which leaks file descriptors and blocks cleanup on Windows.
"""

from __future__ import annotations

import gc
import sqlite3
import warnings

from fnd.audit import AuditStore
from fnd.brain.sessions import SessionStore


def _live_sqlite_connections() -> int:
    gc.collect()
    return sum(1 for obj in gc.get_objects() if isinstance(obj, sqlite3.Connection))


def test_audit_store_closes_connections(tmp_path):
    path = tmp_path / "audit.db"
    before = _live_sqlite_connections()

    store = AuditStore(str(path))
    store.save({"id": "r1", "created_at": "2024-01-01T00:00:00Z"})
    assert store.get("r1") is not None
    assert store.list() != []
    del store

    assert _live_sqlite_connections() <= before


def test_session_store_closes_connections(tmp_path):
    path = tmp_path / "sessions.db"
    before = _live_sqlite_connections()

    store = SessionStore(str(path))
    store.ensure_session("s1", "title")
    store.save_message("s1", "user", "hello")
    assert store.load("s1") != []
    assert store.list_sessions() != []
    store.delete("s1")
    del store

    assert _live_sqlite_connections() <= before


def test_audit_store_operations_emit_no_resource_warning(tmp_path):
    path = tmp_path / "audit.db"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        store = AuditStore(str(path))
        store.save({"id": "r1"})
        store.get("r1")
        store.list()
        del store
        gc.collect()

    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
