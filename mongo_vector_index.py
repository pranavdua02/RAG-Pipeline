#!/usr/bin/env python3
"""
MongoDB Atlas Vector Search Index Helper

This module provides utilities for creating and managing vector search indexes
in MongoDB Atlas for the RAG system.

Required Atlas Setup:
1. M10+ cluster (Vector Search requires dedicated tier)
2. Vector Search index on 'embedding' field
3. Proper field mappings for text and vector search
"""

import os
from typing import Dict, List, Optional
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "rag_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "documents")
MONGODB_INDEX = os.getenv("MONGODB_INDEX", "embedding_index")

# Document schema for vector search
DOCUMENT_SCHEMA = {
    "_id": "string (unique chunk identifier)",
    "text": "string (chunk content)",
    "embedding": "array of floats (384 dims for all-MiniLM-L6-v2)",
    "metadata": {
        "source": "string (GCS blob path)",
        "page": "int (page number)",
        "model": "string (embedding model name)"
    }
}

# Vector Search Index Definition
VECTOR_INDEX_DEFINITION = {
    "fields": [
        {
            "type": "vector",
            "path": "embedding",
            "numDimensions": 384,  # all-MiniLM-L6-v2 dimensions
            "similarity": "cosine"
        },
        {
            "type": "filter",
            "path": "metadata.source"
        },
        {
            "type": "filter", 
            "path": "metadata.page"
        }
    ]
}


def get_client() -> MongoClient:
    """Get MongoDB client connection."""
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI not set in environment")
    return MongoClient(MONGODB_URI)


def create_collection_if_not_exists(client: MongoClient) -> None:
    """Create the documents collection if it doesn't exist."""
    db = client[MONGODB_DATABASE]
    if MONGODB_COLLECTION not in db.list_collection_names():
        db.create_collection(MONGODB_COLLECTION)
        print(f"Created collection: {MONGODB_DATABASE}.{MONGODB_COLLECTION}")


def get_vector_index_status(client: MongoClient) -> Dict:
    """Check if vector search index exists and get its status."""
    try:
        # Note: This requires Atlas admin API access
        # For now, we'll just check if the collection exists
        db = client[MONGODB_DATABASE]
        col = db[MONGODB_COLLECTION]
        
        # Try a simple vector search to see if index exists
        try:
            col.aggregate([
                {
                    "$vectorSearch": {
                        "index": MONGODB_INDEX,
                        "path": "embedding",
                        "queryVector": [0.0] * 384,  # dummy vector
                        "numCandidates": 1,
                        "limit": 1
                    }
                }
            ]).next()
            return {"exists": True, "status": "ready"}
        except Exception:
            return {"exists": False, "status": "not_found"}
    except PyMongoError as e:
        return {"exists": False, "status": f"error: {e}"}


def print_index_creation_instructions() -> None:
    """Print instructions for creating the vector search index in Atlas UI."""
    print("\n" + "="*60)
    print("MONGODB ATLAS VECTOR SEARCH INDEX SETUP")
    print("="*60)
    print(f"Database: {MONGODB_DATABASE}")
    print(f"Collection: {MONGODB_COLLECTION}")
    print(f"Index Name: {MONGODB_INDEX}")
    print("\n1. Go to MongoDB Atlas → Your Project → Database")
    print("2. Click 'Search' tab → 'Create Index'")
    print("3. Select 'Vector Search'")
    print("4. Choose your database and collection")
    print("5. Use this index definition:")
    print("\nIndex Definition:")
    print("-" * 30)
    import json
    print(json.dumps(VECTOR_INDEX_DEFINITION, indent=2))
    print("\n6. Click 'Next' → 'Create Index'")
    print("7. Wait for index to be 'Ready' (usually 1-2 minutes)")
    print("\nDocument Schema:")
    print("-" * 15)
    import json
    print(json.dumps(DOCUMENT_SCHEMA, indent=2))
    print("="*60)


def validate_setup() -> None:
    """Validate MongoDB setup and print status."""
    print("Validating MongoDB Atlas setup...")
    
    try:
        client = get_client()
        create_collection_if_not_exists(client)
        
        # Test connection
        client.admin.command('ping')
        print("✅ MongoDB connection successful")
        
        # Check vector index
        index_status = get_vector_index_status(client)
        if index_status["exists"]:
            print(f"✅ Vector search index '{MONGODB_INDEX}' is ready")
        else:
            print(f"❌ Vector search index '{MONGODB_INDEX}' not found")
            print_index_creation_instructions()
            
    except Exception as e:
        print(f"❌ MongoDB setup error: {e}")
        print("\nTroubleshooting:")
        print("1. Check MONGODB_URI in .env file")
        print("2. Ensure cluster is M10+ (required for Vector Search)")
        print("3. Verify network access and credentials")


if __name__ == "__main__":
    validate_setup()
