import os
from dataclasses import dataclass
from typing import List

# Config scaffolding (no runtime import by app yet)
# Reads env vars and offers a validate() helper for upcoming features.

@dataclass
class Settings:
	# Existing local defaults
	embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
	ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma:2b")

	# Phase 1 targets (optional for now)
	gcs_bucket_name: str = os.getenv("GCS_BUCKET_NAME", "")
	gcs_prefix: str = os.getenv("GCS_PREFIX", "")
	gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
	gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
	mongodb_uri: str = os.getenv("MONGODB_URI", "")
	mongodb_database: str = os.getenv("MONGODB_DATABASE", "rag_db")
	mongodb_collection: str = os.getenv("MONGODB_COLLECTION", "documents")
	mongodb_index: str = os.getenv("MONGODB_INDEX", "embedding_index")

	def validate_phase1(self) -> List[str]:
		missing = []
		if not self.gcs_bucket_name:
			missing.append("GCS_BUCKET_NAME")
		if not self.gemini_api_key:
			missing.append("GEMINI_API_KEY")
		if not self.mongodb_uri:
			missing.append("MONGODB_URI")
		return missing


def print_phase1_status() -> None:
	cfg = Settings()
	missing = cfg.validate_phase1()
	if missing:
		print("Missing required env vars for Phase 1:", ", ".join(missing))
	else:
		print("Phase 1 env looks good: GCS, Gemini, and MongoDB are configured.")

if __name__ == "__main__":
	print_phase1_status()