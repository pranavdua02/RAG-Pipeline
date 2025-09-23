#!/usr/bin/env python3
import os
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

# Telemetry safe defaults
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

try:
	import google.generativeai as genai
except Exception as e:
	raise SystemExit("google-generativeai is not installed. Add it to requirements and pip install.")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


def get_client():
	if not GEMINI_API_KEY:
		raise ValueError("GEMINI_API_KEY not set in environment")
	genai.configure(api_key=GEMINI_API_KEY)
	return genai


def generate_answer(prompt: str, context_chunks: List[str], model: Optional[str] = None) -> str:
	"""Generate an answer using Gemini with provided context chunks."""
	genai = get_client()
	mdl = model or GEMINI_MODEL
	joined_context = "\n\n".join([f"[CONTEXT {i+1}]\n{c}" for i, c in enumerate(context_chunks)])
	full_prompt = f"""
You are a helpful assistant. Use the provided context to answer the user's question. If the answer is not in the context, say you don't know.

Context:
{joined_context}

Question:
{prompt}
""".strip()
	resp = genai.GenerativeModel(mdl).generate_content(full_prompt)
	# Handle streaming/non-streaming
	if hasattr(resp, 'text'):
		return resp.text
	# Fallback: concatenate parts
	try:
		return "".join(part.text for part in resp.candidates[0].content.parts)
	except Exception:
		return ""


def embed_texts(texts: List[str], model: str = "text-embedding-004") -> List[List[float]]:
	"""Create embeddings via Gemini embeddings API."""
	genai = get_client()
	res = genai.embed_content(model=model, content=texts)
	# API can return a dict with embeddings under 'embedding' or 'embeddings' depending on batch
	if isinstance(res, dict):
		if 'embeddings' in res:
			return [e['values'] for e in res['embeddings']]
		if 'embedding' in res:
			return [res['embedding']['values']]
	# SDK object path
	try:
		return [e.values for e in res.embeddings]
	except Exception:
		return []
