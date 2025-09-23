import os
import tempfile
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

load_dotenv()
os.environ.setdefault(CHROMA_TELEMETRY_ENABLED, false)

os.environ.setdefault(HF_HUB_DISABLE_TELEMETRY, 1)

PERSIST_DIR = str(Path.cwd() / "chroma_db")

# Defaults can be overridden via env vars or sidebar
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma:2b")


def load_documents(file_paths: List[str]):
	"""Load PDFs and Word docs into LangChain Documents."""
	docs = []
	for path in file_paths:
		suffix = Path(path).suffix.lower()
		if suffix == ".pdf":
			loader = PyPDFLoader(path)
		elif suffix in (".docx", ".doc"):
			loader = Docx2txtLoader(path)
		else:
			continue
		docs.extend(loader.load())
	return docs


def get_embeddings():
	return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_vectorstore():
	embed = get_embeddings()
	vec = Chroma(
		collection_name="rag_docs",
		embedding_function=embed,
		persist_directory=PERSIST_DIR,
	)
	return vec


def build_chain(vectorstore: Chroma):
	retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
	llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
	memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, input_key="question", output_key="answer")
	chain = ConversationalRetrievalChain.from_llm(
		llm=llm,
		retriever=retriever,
		memory=memory,
		return_source_documents=True,
		verbose=False,
	)
	return chain


def chunk_documents(documents):
	splitter = RecursiveCharacterTextSplitter(
		chunk_size=900,
		chunk_overlap=150,
		separators=["\n\n", "\n", ". ", ".", " "]
	)
	return splitter.split_documents(documents)


def add_to_vectorstore(files: List[st.runtime.uploaded_file_manager.UploadedFile]):
	temp_paths = []
	for f in files:
		suffix = Path(f.name).suffix.lower()
		if suffix not in (".pdf", ".docx", ".doc"):
			continue
		with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
			tmp.write(f.read())
			temp_paths.append(tmp.name)

	raw_docs = load_documents(temp_paths)
	if not raw_docs:
		return 0

	chunks = chunk_documents(raw_docs)

	vectorstore = get_vectorstore()
	vectorstore.add_documents(chunks)
	# ChromaDB automatically persists when using persist_directory

	for p in temp_paths:
		try:
			os.remove(p)
		except OSError:
			pass

	return len(chunks)


def reset_vectorstore():
	if os.path.isdir(PERSIST_DIR):
		for root, dirs, files in os.walk(PERSIST_DIR, topdown=False):
			for name in files:
				os.remove(os.path.join(root, name))
			for name in dirs:
				os.rmdir(os.path.join(root, name))
		os.rmdir(PERSIST_DIR)


st.set_page_config(page_title="Local PDF/DOC RAG (Ollama · Chroma)", page_icon="📄", layout="wide")

st.title("📄 Local RAG over PDFs & Word Docs")
st.caption("Embeddings: HuggingFace · Vector DB: Chroma · LLM: Ollama gemma:2b")

with st.sidebar:
	st.markdown("**Ingest documents**")
	uploaded = st.file_uploader(
		"Upload PDF or DOCX",
		type=["pdf", "docx", "doc"],
		accept_multiple_files=True,
	)
	if st.button("Add to knowledge base", use_container_width=True) and uploaded:
		with st.spinner("Embedding and indexing..."):
			count = add_to_vectorstore(uploaded)
		st.success(f"Added {count} chunks to Chroma.")

	if st.button("Reset vector DB", use_container_width=True):
		reset_vectorstore()
		st.warning("Chroma store cleared.")

	st.divider()
	EMBEDDING_MODEL = st.text_input("Embedding model", EMBEDDING_MODEL)
	OLLAMA_MODEL = st.text_input("Ollama model", OLLAMA_MODEL)

# Initialize vectorstore and chain lazily
if "vectorstore" not in st.session_state:
	st.session_state.vectorstore = get_vectorstore()
if "chain" not in st.session_state:
	st.session_state.chain = build_chain(st.session_state.vectorstore)

question = st.text_input("Ask a question about your documents")
if st.button("Ask") and question:
	with st.spinner("Thinking..."):
		response = st.session_state.chain.invoke({"question": question})
	answer = response.get("answer") or response.get("result")
	sources = response.get("source_documents", [])

	st.markdown("### Answer")
	st.write(answer)

	if sources:
		st.markdown("### Sources")
		for i, doc in enumerate(sources, 1):
			meta = doc.metadata or {}
			st.markdown(f"- **Chunk {i}** — {meta.get('source', 'Unknown')} p.{meta.get('page', '?')}")

st.markdown("\n\n")
st.info(
	"Tip: Model defaults to `gemma:2b`. Change it in the sidebar if desired.",
	icon="💡",
)
