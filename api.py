import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from dotenv import load_dotenv

# Local modules
import gemini_client
import ingest_central_docs as ing

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "rag_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "documents")
MONGODB_INDEX = os.getenv("MONGODB_INDEX", "embedding_index")
TOP_K_DEFAULT = int(os.getenv("TOP_K", "4"))

TEXT_FIELD = "text"
EMBEDDING_FIELD = "embedding"

app = FastAPI(title="RAG Backend API", version="0.1.0")


def get_mongo_client() -> MongoClient:
    if not MONGODB_URI:
        raise RuntimeError("MONGODB_URI not set in environment")
    return MongoClient(MONGODB_URI)


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]


@app.get("/health")
def health() -> dict:
    status = {"mongo": None, "index": None, "gcs": None}
    # Mongo connectivity
    try:
        client = get_mongo_client()
        client.admin.command("ping")
        status["mongo"] = True
        # Index check
        col = client[MONGODB_DATABASE][MONGODB_COLLECTION]
        try:
            col.aggregate([
                {"$vectorSearch": {
                    "index": MONGODB_INDEX,
                    "path": EMBEDDING_FIELD,
                    "queryVector": [0.0] * 384,
                    "numCandidates": 1,
                    "limit": 1,
                }}
            ]).next()
            status["index"] = True
        except Exception:
            status["index"] = False
    except Exception:
        status["mongo"] = False

    # GCS check
    try:
        from gcs_helper import list_docs

        it = list_docs()
        _ = next(iter(it), None)
        status["gcs"] = True
    except Exception:
        status["gcs"] = False

    return status


@app.post("/ingest")
def ingest_from_gcs() -> dict:
    try:
        ing.ingest()
        return {"status": "ok"}
    except SystemExit as e:
        # ingest() may raise SystemExit with error text
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _embed_query(text: str) -> List[float]:
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return emb.embed_query(text)


def _vector_search(query_text: str, k: int):
    client = get_mongo_client()
    col = client[MONGODB_DATABASE][MONGODB_COLLECTION]
    query_vec = _embed_query(query_text)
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


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    k = req.top_k or TOP_K_DEFAULT
    try:
        results = _vector_search(req.question, k)
        contexts = [r.get(TEXT_FIELD, "") for r in results]
        answer = gemini_client.generate_answer(req.question, contexts)
        return QueryResponse(
            answer=answer,
            sources=[
                {
                    "text": r.get(TEXT_FIELD, ""),
                    "metadata": r.get("metadata", {}),
                    "score": r.get("score", 0),
                }
                for r in results
            ],
        )
    except PyMongoError as e:
        raise HTTPException(status_code=500, detail=f"MongoDB error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


