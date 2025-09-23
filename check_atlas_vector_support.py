#!/usr/bin/env python3
"""
Check if MongoDB Atlas cluster supports vector search
"""
import os
from pymongo import MongoClient
from pymongo.errors import PyMongoError

def check_vector_search_support():
    """Check if the MongoDB Atlas cluster supports vector search"""
    
    # Get MongoDB URI from environment
    mongodb_uri = os.getenv("MONGODB_URI")
    if not mongodb_uri:
        print("❌ MONGODB_URI not set in environment")
        return False
    
    try:
        # Connect to MongoDB
        client = MongoClient(mongodb_uri)
        
        # Check server version
        server_info = client.server_info()
        version = server_info.get('version', 'Unknown')
        print(f"📊 MongoDB Version: {version}")
        
        # Check if vector search is supported
        # Vector search requires MongoDB 6.0.11+ or 7.0.2+
        major, minor, patch = map(int, version.split('.')[:3])
        
        version_supported = (
            (major == 6 and minor == 0 and patch >= 11) or
            (major == 6 and minor > 0) or
            (major == 7 and minor == 0 and patch >= 2) or
            (major == 7 and minor > 0) or
            major > 7
        )
        
        if version_supported:
            print("✅ MongoDB version supports vector search")
        else:
            print("❌ MongoDB version does NOT support vector search")
            print("   Required: MongoDB 6.0.11+ or 7.0.2+")
            return False
        
        # Test if we can run a vector search aggregation
        # This will fail if vector search is not enabled on the cluster
        db = client.get_default_database()
        collection = db.get_collection("test_vector_search")
        
        try:
            # Try a simple vector search aggregation
            result = list(collection.aggregate([
                {
                    "$vectorSearch": {
                        "index": "test_index",
                        "path": "embedding",
                        "queryVector": [0.1] * 384,  # 384-dim vector
                        "numCandidates": 1,
                        "limit": 1
                    }
                }
            ]))
            print("✅ Vector search aggregation works")
            return True
            
        except PyMongoError as e:
            if "vectorSearch" in str(e) or "index" in str(e):
                print("❌ Vector search not enabled on this cluster")
                print(f"   Error: {e}")
                return False
            else:
                print("⚠️  Vector search enabled but no index found (this is expected)")
                print("   You can create a vector search index to use this feature")
                return True
                
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

if __name__ == "__main__":
    print("🔍 Checking MongoDB Atlas Vector Search Support...")
    print("=" * 50)
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    support = check_vector_search_support()
    
    print("=" * 50)
    if support:
        print("🎉 Your Atlas cluster supports vector search!")
        print("   Next steps:")
        print("   1. Create a vector search index")
        print("   2. Set up your .env file with MONGODB_URI")
        print("   3. Run the ingestion script")
    else:
        print("💡 To enable vector search:")
        print("   1. Upgrade to M10+ cluster tier")
        print("   2. Ensure MongoDB 6.0.11+ or 7.0.2+")
        print("   3. Create a vector search index")



