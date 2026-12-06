"""
AI Document Assistant - RAG Based Chatbot (single file)
Streamlit + LangChain + FAISS + HuggingFace embeddings + Ollama (fully local)

Install:  pip install streamlit langchain-community langchain-text-splitters langchain-huggingface langchain-ollama sentence-transformers faiss-cpu pypdf docx2txt
Model:    ollama pull gemma2:2b
Run:      streamlit run app.py
"""
import shutil
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------- Config ----------------
DATA_DIR = Path("data")
INDEX_DIR = Path("faiss_index")
SUPPORTED = {".pdf", ".txt", ".docx"}
EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM = "gemma2:2b"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4
HISTORY_TURNS = 4
SUMMARY_MAX_CHARS = 6000

DATA_DIR.mkdir(exist_ok=True)

QA_TEMPLATE = """You are an AI Document Assistant. Answer the question using only the context below.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."
Be clear and concise.

Context:
{context}

Conversation so far:
{history}

Question: {question}

Answer:"""

SUMMARY_TEMPLATE = """Summarize the following document.
Give a short overview (2-3 sentences) followed by 5 key points as bullets.

Document:
{text}

Summary:"""

st.set_page_config(page_title="AI Document Assistant", page_icon="📄")
st.title("📄 AI Document Assistant")
st.caption("Chat with your PDF, DOCX and TXT files. Runs locally with Ollama.")


# ---------------- Loading & indexing ----------------
def list_files():
    return sorted(p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)


def load_file(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif suffix == ".docx":
        docs = Docx2txtLoader(str(path)).load()
    else:
        docs = TextLoader(str(path), encoding="utf-8").load()
    for d in docs:
        d.metadata["source"] = path.name
    return docs


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_index():
    docs = []
    for path in list_files():
        try:
            docs += load_file(path)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    if not docs:
        shutil.rmtree(INDEX_DIR, ignore_errors=True)
        return None
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(docs)
    db = FAISS.from_documents(chunks, get_embeddings())
    db.save_local(str(INDEX_DIR))
    return db


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_db():
    if INDEX_DIR.exists():
        return FAISS.load_local(
            str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
        )
    return build_index()


@st.cache_resource
def get_llm(model_name: str):
    return OllamaLLM(model=model_name, temperature=0.2)


def rebuild():
    with st.spinner("Indexing documents..."):
        build_index()
        get_db.clear()


# ---------------- RAG helpers ----------------
def retrieve(db, question, k, sources):
    return db.similarity_search(
        question, k=k, fetch_k=max(20, k * 5),
        filter=lambda meta: meta.get("source") in sources,
    )


def build_prompt(question, docs, messages):
    context = "\n\n".join(d.page_content for d in docs)
    history = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in messages[-HISTORY_TURNS:]
    )
    return QA_TEMPLATE.format(context=context, history=history or "(none)", question=question)


def format_sources(docs):
    seen, out = set(), []
    for d in docs:
        name, page = d.metadata.get("source", "unknown"), d.metadata.get("page")
        label = f"{name} (page {page + 1})" if isinstance(page, int) else name
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def build_summary_prompt(path: Path):
    text = "\n".join(d.page_content for d in load_file(path))
    return SUMMARY_TEMPLATE.format(text=text[:SUMMARY_MAX_CHARS])


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.text_input("Ollama model", value=DEFAULT_LLM)
    top_k = st.slider("Chunks to retrieve (k)", 1, 8, DEFAULT_TOP_K)
    mode = st.radio("Mode", ["💬 Chat", "📝 Summarize"], horizontal=True)

    st.header("📁 Documents")
    uploads = st.file_uploader("Upload files", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Process uploaded files", use_container_width=True, disabled=not uploads):
        for f in uploads:
            (DATA_DIR / f.name).write_bytes(f.getbuffer())
        rebuild()
        st.rerun()

    names = [p.name for p in list_files()]
    selected = st.multiselect("Search in", names, default=names)

    to_delete = st.multiselect("Delete files", names)
    if st.button("Delete selected", use_container_width=True, disabled=not to_delete):
        for n in to_delete:
            (DATA_DIR / n).unlink(missing_ok=True)
        rebuild()
        st.rerun()

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

llm = get_llm(model_name)

if not names:
    st.info("👈 Upload a PDF, DOCX or TXT file from the sidebar to get started.")
    st.stop()

# ---------------- Summarize mode ----------------
if mode.endswith("Summarize"):
    st.subheader("Summarize a document")
    choice = st.selectbox("Choose a file", names)
    if st.button("Generate summary"):
        with st.spinner("Reading document..."):
            prompt = build_summary_prompt(DATA_DIR / choice)
        try:
            st.write_stream(llm.stream(prompt))
        except Exception as e:
            st.error(f"Could not reach `{model_name}`. Is Ollama running?\n\n{e}")
    st.stop()

# ---------------- Chat mode ----------------
db = get_db()
if db is None:
    st.warning("No readable text found in the uploaded documents.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write("•", s)

if question := st.chat_input("Ask a question about your documents..."):
    if not selected:
        st.warning("Select at least one document in the sidebar.")
        st.stop()

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    docs = retrieve(db, question, top_k, selected)
    sources = format_sources(docs)

    with st.chat_message("assistant"):
        if not docs:
            answer = "I couldn't find anything relevant in the selected documents."
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(llm.stream(build_prompt(question, docs, history)))
            except Exception as e:
                answer = f"Could not reach `{model_name}`. Is Ollama running and the model pulled?\n\n`{e}`"
                st.error(answer)
            with st.expander("Sources"):
                for s in sources:
                    st.write("•", s)
                for i, d in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}** ({d.metadata.get('source')})")
                    st.write(d.page_content)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
