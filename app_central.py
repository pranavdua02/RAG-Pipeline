import os
from typing import List

import streamlit as st
from dotenv import load_dotenv

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from langchain_huggingface import HuggingFaceEmbeddings

import gemini_client

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Env config
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "rag_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "documents")
MONGODB_INDEX = os.getenv("MONGODB_INDEX", "embedding_index")
TOP_K = int(os.getenv("TOP_K", "4"))

# Fields
TEXT_FIELD = "text"
EMBEDDING_FIELD = "embedding"


def get_mongo_client() -> MongoClient:
	if not MONGODB_URI:
		raise RuntimeError("MONGODB_URI not set in environment")
	return MongoClient(MONGODB_URI)


def embed_query(text: str) -> List[float]:
	emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
	return emb.embed_query(text)


def vector_search(query_text: str, k: int = TOP_K):
	"""Search MongoDB Atlas Vector Search and return top-k docs with metadata."""
	client = get_mongo_client()
	col = client[MONGODB_DATABASE][MONGODB_COLLECTION]
	query_vec = embed_query(query_text)
	pipeline = [
		{
			"$vectorSearch": {
				"index": MONGODB_INDEX,
				"path": EMBEDDING_FIELD,
				"queryVector": query_vec,
				"numCandidates": max(50, k * 20),
				"limit": k,
			}
		},
		{"$project": {TEXT_FIELD: 1, "metadata": 1, "score": {"$meta": "vectorSearchScore"}}},
	]
	return list(col.aggregate(pipeline))


def health_check() -> dict:
	status = {"mongo": None, "index": None, "gcs": None}
	# Mongo connectivity
	try:
		client = get_mongo_client()
		client.admin.command('ping')
		status["mongo"] = True
		# Index check: try a tiny vector search with zero-vector
		col = client[MONGODB_DATABASE][MONGODB_COLLECTION]
		try:
			col.aggregate([
				{"$vectorSearch": {
					"index": MONGODB_INDEX,
					"path": EMBEDDING_FIELD,
					"queryVector": [0.0]*384,
					"numCandidates": 1,
					"limit": 1
				}}
			]).next()
			status["index"] = True
		except Exception:
			status["index"] = False
	except Exception:
		status["mongo"] = False

	# GCS check: list one object
	try:
		from gcs_helper import list_docs
		it = list_docs()
		first = next(iter(it), None)
		status["gcs"] = True if first is not None else True  # accessible even if empty
	except Exception:
		status["gcs"] = False

	return status


st.set_page_config(page_title="Central KB (MongoDB + Gemini)", page_icon="🧠", layout="wide")
st.title("🧠 Central Knowledge Base - MongoDB + Gemini")
st.caption("Queries a shared MongoDB Atlas Vector Search index and uses Gemini to answer.")

with st.sidebar:
	st.markdown("**Connection**")
	st.write(f"DB: `{MONGODB_DATABASE}` · Coll: `{MONGODB_COLLECTION}` · Index: `{MONGODB_INDEX}`")
	TOP_K = st.slider("Top-K", 1, 10, TOP_K)
	st.divider()
	st.markdown("**Admin**")
	if st.button("Run ingestion from GCS", use_container_width=True):
		with st.spinner("Ingesting documents from GCS..."):
			try:
				import ingest_central_docs as ing
				ing.ingest()
				st.success("Ingestion completed. Check logs above for counts.")
			except Exception as e:
				st.error(f"Ingestion error: {e}")
	st.divider()
	st.markdown("**Health Check**")
	if st.button("Run Health Check", use_container_width=True):
		with st.spinner("Checking services..."):
			status = health_check()
			st.write({k: ("✅" if v else "❌") for k, v in status.items()})

question = st.text_input("Ask a question about the central documents")
if st.button("Ask (Mongo + Gemini)") and question:
	with st.spinner("Searching and generating..."):
		try:
			results = vector_search(question, k=TOP_K)
			contexts = [r.get(TEXT_FIELD, "") for r in results]
			answer = gemini_client.generate_answer(question, contexts)
		except PyMongoError as e:
			st.error(f"MongoDB error: {e}")
			results, answer = [], ""

	st.markdown("### Answer")
	st.write(answer)

	if results:
		st.markdown("### Sources")
		for i, r in enumerate(results, 1):
			meta = r.get("metadata", {}) or {}
			st.markdown(f"- **Chunk {i}** — {meta.get('source', 'Unknown')} p.{meta.get('page', '?')} (score: {r.get('score', 0):.4f})")
