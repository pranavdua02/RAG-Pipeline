import os
from typing import Iterable, Optional
from google.cloud import storage

BUCKET_ENV = "GCS_BUCKET_NAME"
PREFIX_ENV = "GCS_PREFIX"


def get_client() -> storage.Client:
	return storage.Client()  # uses GOOGLE_APPLICATION_CREDENTIALS or default creds


def list_docs(prefix: Optional[str] = None) -> Iterable[str]:
	bucket_name = os.getenv(BUCKET_ENV)
	if not bucket_name:
		raise ValueError(f"Missing {BUCKET_ENV} env var")
	client = get_client()
	bucket = client.bucket(bucket_name)
	pref = prefix if prefix is not None else os.getenv(PREFIX_ENV, "")
	for blob in client.list_blobs(bucket, prefix=pref):
		name = blob.name
		lower = name.lower()
		if lower.endswith(".pdf") or lower.endswith(".docx"):
			yield name


def download_blob(blob_name: str, dest_path: str) -> str:
	bucket_name = os.getenv(BUCKET_ENV)
	if not bucket_name:
		raise ValueError(f"Missing {BUCKET_ENV} env var")
	client = get_client()
	bucket = client.bucket(bucket_name)
	blob = bucket.blob(blob_name)
	os.makedirs(os.path.dirname(dest_path), exist_ok=True)
	blob.download_to_filename(dest_path)
	return dest_path