#!/usr/bin/env python3
import os
import tempfile
from pathlib import Path
from typing import List

from dotenv import load_dotenv
load_dotenv()

# Telemetry off (safe defaults)
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pymongo import MongoClient, UpdateOne
from pymongo.errors import PyMongoError

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.schema import Document

import gcs_helper
import table_extractor

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "rag_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "documents")

EMBEDDING_FIELD = "embedding"
TEXT_FIELD = "text"


def chunk_documents(documents):
	"""Split documents into chunks using same strategy as app."""
	splitter = RecursiveCharacterTextSplitter(
		chunk_size=900,
		chunk_overlap=150,
		separators=["\n\n", "\n", ". ", ".", " "]
	)
	return splitter.split_documents(documents)


def load_local(file_path: str):
	suffix = Path(file_path).suffix.lower()
	if suffix == ".pdf":
		return PyPDFLoader(file_path).load()
	elif suffix == ".docx":
		return Docx2txtLoader(file_path).load()
	else:
		return []


def embed_texts(emb: HuggingFaceEmbeddings, texts: List[str], batch_size: int = 64) -> List[List[float]]:
	vectors: List[List[float]] = []
	for i in range(0, len(texts), batch_size):
		batch = texts[i:i+batch_size]
		vectors.extend(emb.embed_documents(batch))
	return vectors


def upsert_chunks(client: MongoClient, chunks, vectors) -> int:
	db = client[MONGODB_DATABASE]
	col = db[MONGODB_COLLECTION]
	ops = []
	for doc, vec in zip(chunks, vectors):
		meta = doc.metadata or {}
		source = meta.get("source", "")
		page = meta.get("page", None)
		chunk_id = f"{source}::p{page}::{hash(doc.page_content)}"
	# preserve existing metadata (e.g., is_table, table_id, page_range) and add model
	meta_out = dict(meta)
	meta_out["model"] = EMBEDDING_MODEL
	ops.append(
			UpdateOne(
				{"_id": chunk_id},
				{"$set": {
					TEXT_FIELD: doc.page_content,
					EMBEDDING_FIELD: vec,
					"metadata": meta_out,
				}},
				upsert=True,
			)
		)
	if not ops:
		return 0
	res = col.bulk_write(ops, ordered=False)
	return (res.upserted_count or 0) + (res.modified_count or 0)


def ingest() -> None:
	if not MONGODB_URI:
		raise SystemExit("MONGODB_URI not set; copy .env.example to .env and fill values")
	try:
		client = MongoClient(MONGODB_URI)
	except PyMongoError as e:
		raise SystemExit(f"MongoDB connection failed: {e}")

	emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

	count_files = 0
	count_chunks = 0
	count_upserts = 0
	with tempfile.TemporaryDirectory() as tmpdir:
		for blob_name in gcs_helper.list_docs():
			count_files += 1
			local_path = os.path.join(tmpdir, Path(blob_name).name)
			gcs_helper.download_blob(blob_name, local_path)
			docs = load_local(local_path)
			if not docs:
				continue
			# Build chunks:
			# 1) Table-first extraction for PDFs → single table chunks
			table_chunks: List[Document] = []
			if Path(local_path).suffix.lower() == ".pdf":
				try:
					trs = table_extractor.extract_tables(local_path, conservative=True)
					for tr in trs:
						content = tr.markdown
						meta = {
							"is_table": True,
							"table_id": tr.meta.get("table_id"),
							"page_range": tr.meta.get("page_range"),
							"rows": tr.meta.get("rows"),
							"columns": tr.meta.get("columns"),
							"description": tr.description,
							"source": Path(blob_name).name,
						}
						# page set to start of range for traceability
						start_page = (tr.meta.get("page_range") or [None])[0]
						if start_page is not None:
							meta["page"] = start_page
						table_chunks.append(Document(page_content=content, metadata=meta))
				except Exception:
					pass

			# 2) Normal prose chunking (unchanged)
			chunks = chunk_documents(docs)
			# Prepend table chunks so they are embedded as-is (no extra splitting)
			if table_chunks:
				chunks = table_chunks + chunks
			texts = [c.page_content for c in chunks]
			vectors = embed_texts(emb, texts)
			upserts = upsert_chunks(client, chunks, vectors)
			count_chunks += len(chunks)
			count_upserts += upserts

	print(f"Ingested files: {count_files}")
	print(f"Chunks created: {count_chunks}")
	print(f"Chunks upserted: {count_upserts}")


if __name__ == "__main__":
	ingest()
