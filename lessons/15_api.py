"""LESSON 15 - A WEB API WITH FASTAPI.   Code: api.py

Streamlit mixes the screen and the logic in one Python process. That is quick to build, but a phone
app or a React website can't use it. An API separates them: any program sends a request over HTTP
and gets JSON back.

This lesson calls the API without starting a server, with FastAPI's test client. To see it for real:
    uvicorn api:app --reload        then open http://localhost:8000/docs

READ api.py IN THIS ORDER
  1. @app.get("/files")       a URL is connected to a Python function
  2. class Question           what a request must look like; wrong input gets a 422 automatically
  3. add_file()               uploads and status codes (201, 200, 413, 415)
  4. ask_stream()             sending the answer piece by piece

TRY IT
  1. In /docs, send a question with mode "magic". Who wrote that error message?
  2. Add GET /files/{file_id} that returns one file. Use _find().
  3. Add "rerank: bool = False" to Question and pass it on to pipeline.retrieve().
  4. Bigger: write a small HTML page that calls /ask/stream with fetch().

INTERVIEW: "When do you write async def, and when def?" (Hint: the comment above list_files.)
"""
from _setup import SAMPLES, title

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def show(response):
    print(response.status_code, response.request.method, response.request.url.path)
    return response.json() if response.content else None


title("Upload a file, twice")
handbook = SAMPLES / "employee_handbook.pdf"
for _ in range(2):
    info = show(client.post("/files", files={"file": (handbook.name, handbook.read_bytes())}))
print(info)

title("Ask a question")
reply = show(client.post("/ask", json={"question": "How many days of annual leave do I get?",
                                       "file_ids": [info["id"]]}))
print("answer: ", reply["answer"])
print("problem:", reply["problem"])
for source in reply["sources"]:
    print(f"[{source['number']}] {source['file']}, {source['location']}")

title("Mistakes get a clear status code")
print(show(client.post("/ask", json={"question": "Hi", "mode": "magic"}))["detail"][0]["msg"])
print(show(client.get("/files/999999/chunks"))["detail"])
print(show(client.post("/files", files={"file": ("song.mp3", b"...")}))["detail"])
