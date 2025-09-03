#!/usr/bin/env python3
"""
Script to list all Weaviate collections (classes) in the current instance.
"""

import weaviate
import sys

# Try to use config if available
try:
    from src.config import config
    WEAVIATE_HOST = getattr(config, 'WEAVIATE_HOST', 'localhost')
    WEAVIATE_PORT = getattr(config, 'WEAVIATE_PORT', 8081)
except Exception:
    WEAVIATE_HOST = 'localhost'
    WEAVIATE_PORT = 8081

def list_collections():
    client = weaviate.connect_to_local(host=WEAVIATE_HOST, port=WEAVIATE_PORT, skip_init_checks=True)
    try:
        collections = client.collections.list_all()
        print("Collections (classes) in Weaviate:")
        for collection in collections:
            print(f"- {collection}")
    except Exception as e:
        print(f"Error listing collections: {e}", file=sys.stderr)
    finally:
        client.close()

if __name__ == "__main__":
    list_collections() 