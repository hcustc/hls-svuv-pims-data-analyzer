import sqlite3
from contextlib import closing

import pytest

from bl03u_masstool.core import db_migration


@pytest.mark.parametrize("failure", ["statement", "version_stamp"])
def test_failed_migration_preserves_last_completed_version(tmp_path, monkeypatch, failure):
    path = tmp_path / "species.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version = 1")
    monkeypatch.setitem(db_migration._MIGRATIONS, 2, "CREATE TABLE log (message TEXT);")
    sql = "INSERT INTO log VALUES ('testing; rollback'); CREATE TABLE partial (id INTEGER);"
    if failure == "statement":
        sql += " INSERT INTO missing_table VALUES (1);"
    else:
        stamp = db_migration.set_user_version

        def fail_after_stamp(conn, version):
            stamp(conn, version)
            if version == 3:
                raise sqlite3.OperationalError("injected stamp failure")

        monkeypatch.setattr(db_migration, "set_user_version", fail_after_stamp)
    monkeypatch.setitem(db_migration._MIGRATIONS, 3, sql)

    opened = []
    connect = sqlite3.connect

    def track_connection(*args, **kwargs):
        conn = connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    with pytest.raises(sqlite3.OperationalError):
        db_migration.ensure_database_up_to_date(path)

    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    with closing(connect(path)) as conn:
        assert db_migration.get_user_version(conn) == 2
        assert conn.execute("SELECT * FROM log").fetchall() == []
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'partial'").fetchone()
