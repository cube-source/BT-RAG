#!/usr/bin/env bash
set -euo pipefail

echo "=== Rebuilding bt-rag collection ==="

docker compose up -d

echo "Waiting for Chroma to be ready..."
sleep 8

echo "Running ingest with --reset..."
docker compose exec bt-rag python ingest.py --reset

echo "=== Rebuild complete ==="
docker compose exec bt-rag python -c "
from config import COLLECTION_NAME
import chromadb, os
client = chromadb.HttpClient(host=os.getenv('CHROMA_HOST','chroma'), port=int(os.getenv('CHROMA_PORT','8000')))
col = client.get_collection(COLLECTION_NAME)
print(f'Collection \"{COLLECTION_NAME}\" now has {col.count()} documents')
"
