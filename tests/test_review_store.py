import psycopg

from src import review_store

URL = "postgresql://user:secret@db.example/claims"


class FakeCursor:
    description = [("packet",)]

    def fetchall(self):
        return []


class FakeConnection:
    def __init__(self):
        self.dropped = False

    def execute(self, query, params):
        if self.dropped:
            raise psycopg.OperationalError("SSL error: unexpected eof while reading")
        return FakeCursor()


def test_dropped_postgres_connection_reconnects_with_password(monkeypatch):
    connections = []

    def connect(url, **kwargs):
        assert url == URL
        connections.append(FakeConnection())
        return connections[-1]

    monkeypatch.setattr(review_store.psycopg, "connect", connect)
    store = review_store.ReviewStore("", URL)
    connections[0].dropped = True

    assert store.list() == []
    assert len(connections) == 2
