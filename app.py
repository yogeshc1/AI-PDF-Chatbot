"""Streamlit app: upload a PDF, then ask questions about it with RAG."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
load_dotenv(Path(__file__).resolve().parent / ".env")

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="wide",
)

MISSING_PACKAGES = []
try:
    import pymupdf  # noqa: F401
except ImportError:
    MISSING_PACKAGES.append("pymupdf")
try:
    import faiss  # noqa: F401
except ImportError:
    MISSING_PACKAGES.append("faiss-cpu")
try:
    import numpy  # noqa: F401
except ImportError:
    MISSING_PACKAGES.append("numpy")
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    MISSING_PACKAGES.append("sentence-transformers")
try:
    from google import genai  # noqa: F401
except ImportError:
    MISSING_PACKAGES.append("google-genai")

from chatbot import api_key_instructions, answer_question, get_api_key
from chatbot import ChatbotError, NOT_FOUND_MESSAGE
from pdf_processor import PDFProcessingError, chunk_pages, extract_pages
from vector_store import EMBEDDING_MODEL_NAME, VectorStore, VectorStoreError


def format_size(num_bytes):
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def snippet(text, limit=300):
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "..."


@st.cache_resource(show_spinner="Loading the embedding model. The first run can take a minute...")
def load_embedding_model():
    if SentenceTransformer is None:
        raise VectorStoreError("sentence-transformers is not installed.")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "doc_info" not in st.session_state:
        st.session_state.doc_info = None


def show_sources(sources):
    with st.expander("Sources"):
        for number, source in enumerate(sources, start=1):
            st.markdown(
                f"**{number}. {source['filename']} — Page {source['page_number']}**"
            )
            st.write(snippet(source["text"]))


def process_pdf(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    with st.status("Processing PDF...", expanded=True) as status:
        status.write("Extracting text page by page...")
        pages = extract_pages(file_bytes)
        text_pages = sum(1 for page in pages if page["text"])
        status.write(f"Extracted text from {text_pages} of {len(pages)} pages.")

        status.write("Splitting text into chunks (about 700 characters, 100 overlap)...")
        chunks = chunk_pages(pages, uploaded_file.name)
        status.write(f"Created {len(chunks)} chunks.")

        status.write("Creating embeddings and building the FAISS index...")
        model = load_embedding_model()
        store = VectorStore(model)
        store.build(chunks)

        st.session_state.vector_store = store
        st.session_state.doc_info = {
            "filename": uploaded_file.name,
            "size": format_size(uploaded_file.size),
            "pages": len(pages),
            "text_pages": text_pages,
            "chunks": len(chunks),
        }
        status.update(label="PDF processed. You can ask questions now.", state="complete")


def main():
    init_state()

    st.title("AI PDF Chatbot using RAG")
    st.caption("College Project 76 — Ask questions about one uploaded PDF.")

    if MISSING_PACKAGES:
        st.error(
            "Some required packages are missing: "
            + ", ".join(MISSING_PACKAGES)
            + ".\n\nInstall them with:\n\npip install -r requirements.txt"
        )
        st.stop()

    if not get_api_key():
        st.warning(api_key_instructions())

    with st.sidebar:
        st.header("Document")
        uploaded_file = st.file_uploader("Upload one PDF", type=["pdf"])

        if uploaded_file is not None:
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**File size:** {format_size(uploaded_file.size)}")
        else:
            st.info("Upload a PDF, then click Process PDF.")

        if st.button("Process PDF", type="primary", use_container_width=True):
            if uploaded_file is None:
                st.error("Upload a PDF before processing.")
            else:
                try:
                    process_pdf(uploaded_file)
                except PDFProcessingError as exc:
                    st.error(str(exc))
                except VectorStoreError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Something went wrong while processing the PDF: {exc}")

        info = st.session_state.doc_info
        if info:
            st.subheader("Document information")
            st.write(f"**Active file:** {info['filename']}")
            st.write(f"**Size:** {info['size']}")
            st.write(f"**Pages:** {info['pages']}")
            st.write(f"**Pages with text:** {info['text_pages']}")
            st.write(f"**Chunks:** {info['chunks']}")
            st.write(f"**Embedding model:** {EMBEDDING_MODEL_NAME}")

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.caption(
            "Answers use only the top 3 matching chunks from the processed PDF."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])

    question = st.chat_input("Ask a question about the PDF")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            reply = "Please upload a PDF and click Process PDF before asking a question."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            return

        sources = []
        try:
            with st.spinner("Searching the PDF and asking Gemini..."):
                sources = st.session_state.vector_store.search(question, top_k=3)
                reply = answer_question(question, sources)
        except (VectorStoreError, ChatbotError) as exc:
            st.error(str(exc))
            reply = str(exc)
        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")
            reply = f"Could not answer the question: {exc}"

        st.markdown(reply)
        if sources:
            show_sources(sources)
        elif reply == NOT_FOUND_MESSAGE:
            st.caption("No matching excerpts were retrieved.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "sources": sources,
        }
    )


if __name__ == "__main__":
    main()
