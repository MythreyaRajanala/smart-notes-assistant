"""Run with:  pytest

Each test uses a fresh, empty notes file in a temporary folder.
"""
import pytest
from fastapi.testclient import TestClient

LABELS = {"Study", "Money", "Travel", "Shopping"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTES_PATH", str(tmp_path / "notes.json"))
    from app.main import app
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------- /classify
def test_classify_returns_valid_category_and_flag(client):
    r = client.post("/classify", json={"text": "Pay my electricity bill tomorrow."})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in LABELS
    assert isinstance(body["uncertain"], bool)
    assert body["category"] == "Money"


def test_classify_is_repeatable(client):
    a = client.post("/classify", json={"text": "Book a train to Pune."}).json()
    b = client.post("/classify", json={"text": "Book a train to Pune."}).json()
    assert a == b


def test_classify_long_and_non_ascii_text(client):
    assert client.post("/classify", json={"text": "Pay the rent. " * 70}).status_code == 200
    assert client.post("/classify", json={"text": "Move ₹2,000 into savings."}).status_code == 200


def test_out_of_scope_note_is_flagged(client):
    assert client.post("/classify", json={"text": "Call grandma this weekend."}).json()["uncertain"] is True


@pytest.mark.parametrize("body", [
    b'{"text": ""}', b'{"text": "   "}', b'{"note": "Pay rent"}',
    b'{"text": 42}', b'{"text": null}', b'{"text": ', b'"just a string"',
])
def test_classify_rejects_invalid_input_with_4xx(client, body):
    r = client.post("/classify", content=body, headers={"Content-Type": "application/json"})
    assert 400 <= r.status_code < 500
    # the server keeps working afterwards
    assert client.post("/classify", json={"text": "Buy shoes."}).status_code == 200


# ------------------------------------------------------------ notes + store
def test_empty_note_gets_clear_error(client):
    r = client.post("/notes", json={"text": "  "})
    assert r.status_code == 422
    assert "non-whitespace" in r.json()["error"]


def test_saved_note_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTES_PATH", str(tmp_path / "notes.json"))
    from app.main import app
    with TestClient(app) as c:
        saved = c.post("/notes", json={"text": "Call grandma this weekend."}).json()
    with TestClient(app) as c:  # a new startup reads the file again
        notes = c.get("/notes").json()
    assert notes == [saved]
    assert saved["id"] == "U0001" and saved["uncertain"] is True


def test_starter_notes_load_once_and_ids_are_not_reused(client):
    first = client.post("/notes/load-starter").json()
    second = client.post("/notes/load-starter").json()
    assert len(first["added"]) == 12 and second["added"] == []
    assert len(client.get("/notes").json()) == 12
    new = client.post("/notes", json={"text": "Buy a phone charger."}).json()
    assert new["id"] == "U0001"


def test_filter_by_category(client):
    client.post("/notes/load-starter")
    travel = client.get("/notes", params={"category": "Travel"}).json()
    assert travel and all(n["category"] == "Travel" for n in travel)
    assert client.get("/notes", params={"category": "Food"}).status_code == 400


# ------------------------------------------------------------------ search
def test_search_finds_saved_note(client):
    client.post("/notes/load-starter")
    results = client.get("/search", params={"q": "hotel"}).json()["results"]
    assert results[0]["id"] == "N007"


def test_search_by_meaning_without_shared_words(client):
    client.post("/notes/load-starter")
    top3 = [r["id"] for r in client.get("/search", params={"q": "money transfer"}).json()["results"][:3]]
    assert "N006" in top3


def test_search_says_when_nothing_matches(client):
    client.post("/notes/load-starter")
    body = client.get("/search", params={"q": "doctor appointment"}).json()
    assert body["results"] == [] and body["message"] == "No good matches."
