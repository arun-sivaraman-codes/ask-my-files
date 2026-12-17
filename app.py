"""The web UI. Run it with:  streamlit run app.py

Streamlit runs this whole file again from the top after every click.
Anything that must survive a click lives in st.session_state.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import config, llm, pipeline, readers, store, tables

st.set_page_config(page_title="Ask my files", page_icon=":material/search:", layout="wide")


def plain(text: str) -> str:
    """Streamlit reads $...$ as a formula. Show a dollar sign as a dollar sign."""
    return text.replace("$", r"\$")


# ==================== Page 1: ask ====================
def ask_page():
    st.title("Ask my files")
    documents = store.list_documents()
    if not documents:
        st.info("Add your first file on the Files page. Then come back and ask about it.")
        return

    names = {d["id"]: d["name"] for d in documents}
    with st.sidebar:
        chosen = st.multiselect("Search only in", list(names), format_func=names.get, placeholder="All files")
        mode = st.radio("Search method", ["hybrid", "meaning", "keyword"], format_func=str.capitalize,
                        help="Ask the same question with each method and compare what it finds.")
        rerank = st.toggle("Rerank results", help="A second model reads the question and each passage together. "
                                                  "More accurate, but slower. See lesson 9.")
        if st.button("New conversation", width="stretch"):
            st.session_state.chat = []
        st.caption(f"AI model: {config.LLM_MODEL} ({config.LLM_PROVIDER})" if llm.enabled() else "AI model: none")

    chat = st.session_state.setdefault("chat", [])
    for message in chat:
        with st.chat_message(message["role"]):
            st.markdown(plain(message["content"]))
            if "trace" in message:
                show_trace(message["trace"])

    question = st.chat_input("Ask about your files")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(plain(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your files"):
                trace = pipeline.retrieve(question, chat, chosen or list(names), mode, rerank)
        except Exception as e:
            st.error(f"The search failed. {e}")
            return
        text = write_answer(trace)
        show_trace(trace, open_sources=not llm.enabled() or bool(trace.error))
    chat += [{"role": "user", "content": question}, {"role": "assistant", "content": text, "trace": trace}]


def write_answer(trace: pipeline.Retrieval) -> str:
    if not llm.enabled():
        text = "No AI model is set up, so here are the passages that search found."
        st.markdown(text)
        return text
    box, text = st.empty(), ""
    if not trace.error:
        try:
            for piece in pipeline.answer(trace):
                text += piece
                box.markdown(plain(text))
            text = text or "The AI model returned an empty answer. Try again."
            box.markdown(plain(text))
            return text
        except llm.LLMError as e:
            trace.error = str(e)
    text = f"{text}\n\n{trace.error} These are the passages that search found.".strip()
    box.warning(plain(text))
    return text


def show_trace(trace: pipeline.Retrieval, open_sources: bool = False):
    with st.expander(f"Sources ({len(trace.hits) + (trace.sql_result is not None)})", expanded=open_sources):
        for i, hit in enumerate(trace.hits, start=1):
            st.markdown(f"**[{i}] {plain(hit.name)}**, {plain(hit.location)}")
            st.text(hit.text)
        if trace.sql_result is not None:
            st.markdown(f"**[{len(trace.hits) + 1}] SQL result from the spreadsheets**")
            st.dataframe(trace.sql_result, hide_index=True)

    with st.expander("How this answer was made"):
        if trace.search_question != trace.question:
            st.markdown("**Question, rewritten for search**")
            st.text(trace.search_question)
        st.markdown("**What search found**")
        found = pd.DataFrame([{
            "Source": f"[{i}]", "File": h.name, "Where": h.location, "Meaning rank": h.meaning_rank,
            "Similarity": h.similarity, "Keyword rank": h.keyword_rank, "Combined score": h.score,
            "Rerank score": h.rerank_score,
        } for i, h in enumerate(trace.hits, start=1)]).dropna(axis=1, how="all")
        st.dataframe(found, hide_index=True,
                     column_config={"Similarity": st.column_config.NumberColumn(format="%.3f"),
                                    "Combined score": st.column_config.NumberColumn(format="%.4f")})
        if trace.sql:
            st.markdown("**SQL written by the model**")
            st.code(trace.sql, language="sql", wrap_lines=True)
            if trace.sql_error:
                st.error(trace.sql_error)
        st.markdown("**The exact prompt sent to the model**")
        st.code(trace.prompt, language=None, wrap_lines=True, height=300)


# ==================== Page 2: files ====================
def files_page():
    st.title("Files")
    for level, text in st.session_state.pop("messages", []):
        getattr(st, level)(text)

    with st.form("upload", clear_on_submit=True):
        uploads = st.file_uploader("Add files: PDF, images, Excel, CSV, Word, PowerPoint, web pages, text or code",
                                   accept_multiple_files=True)
        if st.form_submit_button("Add files", type="primary") and uploads:
            add_files(uploads)
            st.rerun()

    documents = store.list_documents()
    if not documents:
        st.info("No files yet. The samples folder has a few files to try.")
        return

    st.dataframe(pd.DataFrame([{
        "Name": d["name"], "Type": d["kind"], "Chunks": d["n_chunks"], "Size (KB)": round(d["size"] / 1024, 1),
        "Added": d["added_at"].replace("T", " ")} for d in documents]), hide_index=True, width="stretch")

    if any(d["embed_model"] != config.EMBED_MODEL for d in documents):
        st.warning("Some files were indexed with another embedding model, so meaning search skips them. "
                   "Re-index to fix this.")
    if st.button("Re-index all files", help="Needed after you change the chunk size or the embedding model."):
        with st.spinner("Re-indexing"):
            problems = pipeline.reindex_all()
        st.session_state.messages = [("error", p) for p in problems] or [("success", "All files are re-indexed.")]
        st.rerun()

    st.subheader("View a file")
    by_id = {d["id"]: d for d in documents}
    doc = by_id[st.selectbox("File", list(by_id), format_func=lambda i: by_id[i]["name"])]
    view_file(doc)


def add_files(uploads):
    messages, ready = [], []
    with st.status("Reading files", expanded=True) as status:
        for upload in uploads:
            status.update(label=f"Reading {upload.name}")
            try:
                _, is_new = pipeline.ingest(upload.name, upload.getvalue())
                if is_new:
                    ready.append(upload.name)
                else:
                    messages.append(("info", f"{upload.name} was already added."))
            except readers.UnsupportedFile as e:
                messages.append(("warning", f"{upload.name} wasn't added. {e}"))
            except Exception as e:
                messages.append(("error", f"{upload.name} wasn't added. {e}"))
    if ready:
        messages.insert(0, ("success", f"Ready to search: {', '.join(ready)}"))
    st.session_state.messages = messages


def view_file(doc: dict):
    path = Path(doc["path"])
    for note in doc["notes"]:
        st.caption(note)
    original, chunks = st.tabs(["Original", f"Chunks ({doc['n_chunks']})"])
    with original:
        if not path.exists():
            st.error("The original file is missing from the data folder.")
        elif doc["kind"] == "pdf":
            show_pdf(path, doc["id"])
        elif doc["kind"] == "image":
            st.image(str(path))
        elif doc["kind"] == "spreadsheet":
            for sheet in store.get_sheets([doc["id"]]):
                st.markdown(f"**{plain(sheet['sheet'])}**, {sheet['n_rows']} rows")
                st.dataframe(tables.load(sheet["table_name"]), hide_index=True)
                if sheet["n_rows"] > 1000:
                    st.caption("Showing the first 1,000 rows.")
        else:
            st.text("\n\n".join(s.text for s in readers.read_file(path).sections)[:50_000])
    with chunks:
        st.caption("This is what search sees. If something is missing or garbled here, no model can answer it.")
        for number, chunk in enumerate(store.get_chunks(doc["id"])[:200], start=1):
            with st.container(border=True):
                st.caption(f"Chunk {number}, {chunk['location']}, {len(chunk['text'])} characters")
                st.text(chunk["text"])

    left, right, _ = st.columns([1, 1, 3])
    if path.exists():
        left.download_button("Download", path.read_bytes(), file_name=doc["name"], width="stretch")
    with right.popover("Delete", width="stretch"):
        st.write("Delete this file from the app?")
        if st.button("Delete file", type="primary", key=f"delete{doc['id']}"):
            pipeline.delete(doc["id"])
            st.session_state.messages = [("success", f"{doc['name']} is deleted.")]
            st.rerun()


def show_pdf(path: Path, doc_id: int):
    page = st.session_state.get(f"page{doc_id}", 1)
    image, pages = readers.render_pdf_page(path, page)
    if pages > 1:
        st.number_input(f"Page (of {pages})", 1, pages, key=f"page{doc_id}", width=160)
    st.image(image)


st.navigation([
    st.Page(ask_page, title="Ask", icon=":material/chat:", default=True),
    st.Page(files_page, title="Files", icon=":material/folder:"),
]).run()
