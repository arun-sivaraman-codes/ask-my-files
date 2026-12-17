# Ask my files

A small RAG (Retrieval-Augmented Generation) app in Python. Upload PDFs, images, spreadsheets, Word and PowerPoint files, web pages, text or code, and ask questions about them. Answers cite their sources.

It's built for learning. The RAG steps are written out in plain Python, without LangChain or a vector database, and there is a lesson for every step.

## How it works

```mermaid
flowchart LR
    F[File] --> R[Read<br>text, OCR] --> C[Chunk] --> E[Embed] --> S[(SQLite<br>chunks + vectors)]
    F -- spreadsheets --> T[(SQL tables)]
    Q[Question] --> H[Hybrid search] --> P[Prompt with sources] --> M[AI model] --> A[Answer with citations]
    S --> H
    Q -- model writes SQL --> T --> P
```

## Set up

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Then choose an AI model in `.env`:

| Option | Cost | What to do |
|---|---|---|
| Ollama (default) | Free, files stay on your computer | Install it from https://ollama.com and run `ollama pull qwen3-vl:4b-instruct` (3.3 GB, also understands images) |
| Claude or OpenAI | Pay per use | Set the provider, model and API key in `.env`. The passages that search finds, and the images you upload, are sent to that company |
| None | Free | Set `LLM_PROVIDER=none`. You see what search finds, without a written answer |

Start the app:

```bash
streamlit run app.py
```

Or start the web API, and try it at http://localhost:8000/docs:

```bash
uvicorn api:app --reload
```

Add the files from `samples/` first. The first upload downloads the embedding model (about 70 MB).

## Learn it step by step

Do one lesson at a time: read the lesson, run it, read the code it points to, then do the TRY IT tasks. Answer the last question aloud, as you would in an interview.

| Lesson | You learn | Needs an AI model |
|---|---|---|
| **Basics** | | |
| `1_read.py` | Any file to text, OCR for scans | |
| `2_chunk.py` | Chunk size and overlap | |
| `3_embed.py` | Meaning as numbers | |
| `4_store.py` | What a vector store really is | |
| `5_search.py` | Meaning, keyword and hybrid search | |
| `6_answer.py` | Building the prompt, citations, "I don't know" | Yes |
| `7_tables.py` | Why totals need SQL instead of RAG | Second half |
| `8_measure.py` | Measuring search: hit@k | |
| **Advanced** | | |
| `9_rerank.py` | Two-stage retrieval with a cross-encoder | |
| `10_better_queries.py` | Multi-query and HyDE | Yes |
| `11_vector_index.py` | Approximate search: speed against recall | |
| `12_evaluate_answers.py` | MRR, correctness, faithfulness | Yes |
| `13_agent.py` | Agentic RAG: a search loop from scratch | Yes |
| `14_security.py` | Prompt injection and permissions | One part |
| **Build on it** | | |
| `15_api.py` | A web API with FastAPI | |

Run a lesson with `python lessons/1_read.py`. Then practise with [INTERVIEW.md](INTERVIEW.md).

In the app, open **How this answer was made** under any answer. It shows the search ranks, the SQL and the exact prompt.

## Where to find things

| File | Job |
|---|---|
| `rag/pipeline.py` | The whole flow. Start reading here |
| `app.py` | The web UI (Streamlit) |
| `api.py` | The web API (FastAPI) |
| `rag/readers.py`, `chunker.py`, `embedder.py`, `store.py`, `search.py` | Steps 1 to 5 |
| `rag/tables.py` | Spreadsheets with SQL |
| `rag/llm.py` | Talking to Ollama, Claude or OpenAI |
| `rag/advanced.py` | Lessons 9 to 14 |
| `rag/config.py` | Settings to experiment with |
| `tests/` | Run with `pytest`. They use fake models, so they work offline |

## Limits

- Audio, video, archives and the old `.doc` and `.ppt` formats aren't supported. The app tells you what to do.
- Pictures inside a PDF or Word file are skipped. Upload them as images.
- OCR is for printed text, mostly English. Handwriting is unreliable.
- For files in other languages, choose the multilingual `EMBED_MODEL` in `.env` and re-index.
- Anyone who can open the app or the API can see all files. It only listens on your own computer. Don't put it online without adding sign-in.

## Ideas for next versions

1. **Audio and video:** make a transcript with `faster-whisper`, with timestamps as the location.
2. **Small-to-big:** search small chunks, but give the model the text around them.
3. **A real vector database:** move `store.py` to pgvector or Qdrant and compare with lesson 11.
4. **Rebuild it in LangChain or LlamaIndex:** many job descriptions ask for them, and now you can see what they hide.
5. **Sign-in and private files per user.**
6. **Deploy it** with Docker, and log the cost and time of every question.
