"""Streamlit UI for the document chatbot. Run with: streamlit run app.py"""

import streamlit as st

from rag.chat import cited_sources, retrieve, source_label, stream_answer
from rag.common import RagError, has_api_key
from rag.ingest import SUPPORTED_TYPES, index_file
from rag.store import VectorStore

st.set_page_config(page_title="Document Chatbot", page_icon="📄")


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore()


def escape(text: str) -> str:
    """Stop Streamlit from rendering dollar amounts as LaTeX math."""
    return text.replace("$", "\\$")


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(f"**[{source['number']}] {escape(source['label'])}**")
            st.text(source["text"])


def process_files(files, store: VectorStore) -> None:
    """Index the uploaded files. One bad file does not stop the others."""
    bar = st.progress(0.0)
    for position, file in enumerate(files):

        def update(fraction: float) -> None:
            label = f"Processing {file.name} (may pause for free-tier rate limits)"
            bar.progress((position + fraction) / len(files), text=label)

        update(0.0)
        try:
            if index_file(file.name, file.getvalue(), store, update):
                st.success(f"{file.name}: indexed")
            else:
                st.info(f"{file.name}: already indexed, skipped")
        except RagError as exc:
            st.error(str(exc))
    bar.empty()


def sidebar(store: VectorStore) -> None:
    with st.sidebar:
        st.header("Documents")
        files = st.file_uploader(
            "Upload PDF, DOCX or TXT files", type=SUPPORTED_TYPES, accept_multiple_files=True
        )
        if st.button("Process documents", type="primary", disabled=not (files and has_api_key())):
            process_files(files, store)

        st.subheader("Indexed files")
        indexed = store.list_files().values()
        for entry in indexed:
            if entry.complete:
                st.text(f"{entry.filename} ({entry.chunks} chunks)")
            else:
                st.text(f"{entry.filename} (incomplete: {entry.chunks}/{entry.total_chunks})")
        if not indexed:
            st.caption("Nothing indexed yet.")

        if st.button("Clear database", help="Removes all indexed files and the chat history"):
            store.clear()
            st.session_state.messages = []
            st.rerun()


def answer(question: str, store: VectorStore) -> None:
    """Answer one question and save the exchange in the chat history."""
    messages = st.session_state.messages
    # Failed exchanges stay on screen but are not sent to the model.
    history = [m for m in messages if not m.get("failed")]
    user_message = {"role": "user", "content": question}
    messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(escape(question))

    with st.chat_message("assistant"):
        pieces: list[str] = []

        def stream():
            for piece in stream_answer(question, chunks, history):
                pieces.append(piece)
                yield escape(piece)

        try:
            with st.spinner("Searching documents..."):
                chunks = retrieve(question, store)
            st.write_stream(stream)
        except RagError as exc:
            st.error(str(exc))
            user_message["failed"] = True
            messages.append({"role": "assistant", "content": str(exc), "failed": True})
            return

        text = "".join(pieces)
        sources = [
            {"number": number, "label": source_label(chunk), "text": chunk.text}
            for number, chunk in cited_sources(text, chunks)
        ]
        show_sources(sources)
    messages.append({"role": "assistant", "content": text, "sources": sources})


st.title("📄 Document Chatbot")
st.session_state.setdefault("messages", [])
store = get_store()

if not has_api_key():
    st.error(
        "GEMINI_API_KEY is missing. Get a free key at https://aistudio.google.com/apikey, "
        "add it to a .env file (see .env.example), then restart the app."
    )

sidebar(store)

if not st.session_state.messages and store.is_empty():
    st.info("Upload documents in the sidebar and click **Process documents** to begin.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("failed"):
            st.error(message["content"])
        else:
            st.markdown(escape(message["content"]))
            show_sources(message.get("sources", []))

if prompt := st.chat_input("Ask about your documents", disabled=not has_api_key()):
    answer(prompt, store)
