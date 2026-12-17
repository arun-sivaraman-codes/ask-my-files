"""The web API. Run it with:  uvicorn api:app --reload
Then open http://localhost:8000/docs and try every endpoint in the browser.

app.py (Streamlit) is a screen for people. This file is a door for other programs: a React website,
a phone app, a Slack bot. Both use the same code in rag/, so there is no RAG logic here.
"""
from typing import Literal

from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag import llm, pipeline, readers, store

MAX_UPLOAD = 200 * 1024 * 1024  # bytes

app = FastAPI(title="Ask my files")


# ==================== The shape of the data ====================
# FastAPI checks every request against these classes, and builds the /docs page from them.
class FileInfo(BaseModel):
    id: int
    name: str
    kind: str
    n_chunks: int
    notes: list[str]


class Chunk(BaseModel):
    location: str
    text: str


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["How many days of annual leave do I get?"])
    file_ids: list[int] | None = Field(None, description="Search only in these files. Leave out for all files.")
    mode: Literal["hybrid", "meaning", "keyword"] = "hybrid"


class Source(BaseModel):
    number: int
    file: str
    location: str
    text: str


class Answer(BaseModel):
    answer: str | None  # None when there is no AI model. The sources are still useful then.
    problem: str | None = None
    sources: list[Source]
    sql: str | None = None
    sql_rows: list[dict] | None = None


# ==================== Files ====================
# These are normal functions ("def"), not "async def". Reading files and searching keeps the computer
# busy, and FastAPI runs a normal function in its own thread, so other requests don't have to wait.
@app.get("/files")
def list_files() -> list[FileInfo]:
    return [FileInfo(**d) for d in store.list_documents()]


@app.post("/files", status_code=201)
def add_file(file: UploadFile, response: Response) -> FileInfo:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 200 MB.")
    try:
        doc_id, is_new = pipeline.ingest(file.filename or "file", data)
    except readers.UnsupportedFile as e:
        raise HTTPException(415, str(e))
    if not is_new:
        response.status_code = 200  # 201 means "created", and nothing was created
    return FileInfo(**_find(doc_id))


@app.get("/files/{file_id}/chunks")
def list_chunks(file_id: int) -> list[Chunk]:
    _find(file_id)
    return [Chunk(**c) for c in store.get_chunks(file_id)]


@app.delete("/files/{file_id}", status_code=204)
def delete_file(file_id: int) -> None:
    _find(file_id)
    pipeline.delete(file_id)


def _find(file_id: int) -> dict:
    for doc in store.list_documents():
        if doc["id"] == file_id:
            return doc
    raise HTTPException(404, "There is no file with this id.")


# ==================== Questions ====================
@app.post("/ask")
def ask(body: Question) -> Answer:
    """The whole answer at once, with its sources. Easy for other programs to use."""
    found = _retrieve(body)
    text, problem = None, found.error
    if llm.enabled() and not problem:
        try:
            text = "".join(pipeline.answer(found))
        except llm.LLMError as e:
            problem = str(e)
    return Answer(
        answer=text, problem=problem, sql=found.sql,
        sources=[Source(number=i, file=h.name, location=h.location, text=h.text)
                 for i, h in enumerate(found.hits, start=1)],
        sql_rows=None if found.sql_result is None else found.sql_result.astype(object).to_dict("records"))


@app.post("/ask/stream")
def ask_stream(body: Question) -> StreamingResponse:
    """The answer word by word, as plain text. Feels much faster to a person who is waiting."""
    found = _retrieve(body)

    def pieces():
        try:
            if found.error:
                raise llm.LLMError(found.error)
            yield from pipeline.answer(found)
        except llm.LLMError as e:  # too late for an error code: the 200 has already been sent
            yield f"\n[{e}]"

    return StreamingResponse(pieces(), media_type="text/plain; charset=utf-8")


def _retrieve(body: Question) -> pipeline.Retrieval:
    ids = body.file_ids if body.file_ids is not None else [d["id"] for d in store.list_documents()]
    return pipeline.retrieve(body.question, [], ids, body.mode)
