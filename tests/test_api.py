import pytest
from fastapi.testclient import TestClient

from api import app
from rag import llm, store

client = TestClient(app)


def test_upload_list_and_delete():
    upload = {"file": ("note.txt", b"The door code is 4471.")}
    first = client.post("/files", files=upload)
    again = client.post("/files", files=upload)
    assert (first.status_code, again.status_code) == (201, 200)
    file_id = first.json()["id"]
    assert [f["id"] for f in client.get("/files").json()] == [file_id]
    assert "4471" in client.get(f"/files/{file_id}/chunks").json()[0]["text"]
    assert client.delete(f"/files/{file_id}").status_code == 204
    assert client.delete(f"/files/{file_id}").status_code == 404
    assert client.get("/files").json() == []


def test_unreadable_file_is_415():
    assert client.post("/files", files={"file": ("a.zip", b"x")}).status_code == 415


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "x", "mode": "magic"}])
def test_bad_questions_are_422(body):
    assert client.post("/ask", json=body).status_code == 422


def test_sources_without_an_ai_model(library):
    reply = client.post("/ask", json={"question": "invoice INV-2044"}).json()
    assert reply["answer"] is None and reply["sources"][0]["file"] == "invoice_scan.png"
    only = client.post("/ask", json={"question": "invoice", "file_ids": [library["stock.xlsx"]]}).json()
    assert {s["file"] for s in only["sources"]} <= {"stock.xlsx"}
    assert client.post("/ask", json={"question": "invoice", "file_ids": []}).json()["sources"] == []


def test_answer_sql_and_stream(library, monkeypatch):
    sheet = store.get_sheets([library["sales_2026.csv"]])[0]["table_name"]
    monkeypatch.setattr(llm, "enabled", lambda: True)
    monkeypatch.setattr(llm, "complete", lambda s, p: f"SELECT COUNT(*) AS n, NULL AS empty FROM {sheet}")
    monkeypatch.setattr(llm, "stream", lambda s, m: iter(["240 ", "orders"]))
    reply = client.post("/ask", json={"question": "How many orders?"}).json()
    assert reply["answer"] == "240 orders" and reply["sql_rows"] == [{"n": 240, "empty": None}]
    assert client.post("/ask/stream", json={"question": "How many orders?"}).text == "240 orders"


def test_model_problem_is_reported(library, monkeypatch):
    def broken(system, messages):
        raise llm.LLMError("Ollama isn't running.")
        yield
    monkeypatch.setattr(llm, "enabled", lambda: True)
    monkeypatch.setattr(llm, "complete", lambda s, p: "NONE")
    monkeypatch.setattr(llm, "stream", broken)
    reply = client.post("/ask", json={"question": "leave"}).json()
    assert reply["answer"] is None and "Ollama" in reply["problem"] and reply["sources"]
    assert "Ollama" in client.post("/ask/stream", json={"question": "leave"}).text
