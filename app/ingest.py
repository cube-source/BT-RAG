#!/usr/bin/env python3
"""
Ingest threaded.json into the Chroma collection.
Safe to re-run. Use --reset to delete the collection first.
"""

import argparse
import json
from tqdm import tqdm
import chromadb
from embedder import embed
from config import (
    CHROMA_HOST, CHROMA_PORT, COLLECTION_NAME,
    CHUNK_SIZE, OVERLAP, DATA_PATH
)

def chunk_text(text: str) -> list[str]:
    """Stable word-based chunking (no tokenizer dependency)."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk = words[start:end]
        if chunk:
            chunks.append(" ".join(chunk).strip())
        start += CHUNK_SIZE - OVERLAP
    return chunks

def main():
    parser = argparse.ArgumentParser(description="Ingest forum threads into Chroma")
    parser.add_argument("--reset", action="store_true",
                        help="Delete the collection before ingesting")
    args = parser.parse_args()

    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)

    if args.reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"Deleted collection '{COLLECTION_NAME}'")
        except Exception:
            print(f"Collection '{COLLECTION_NAME}' did not exist (ok)")

    collection = client.get_or_create_collection(COLLECTION_NAME)

    print(f"Loading data from {DATA_PATH} ...")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        threads = json.load(f)

    texts, metas, ids = [], [], []

    for i, thread in enumerate(threads):
        full_text = thread.get("text", "").strip()
        if not full_text:
            continue

        thread_title = thread.get("thread_title", "")
        thread_id = thread.get("thread_id", i)

        for j, chunk in enumerate(chunk_text(full_text)):
            texts.append(chunk)
            metas.append({
                "thread_title": thread_title,
                "thread_id": str(thread_id),
                "chunk_index": j
            })
            ids.append(f"{thread_id}_{j}")

    print(f"Ingesting {len(texts)} chunks into '{COLLECTION_NAME}' ...")

    batch_size = 64
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        collection.add(
            documents=batch_texts,
            embeddings=embed(batch_texts),
            metadatas=metas[i:i + batch_size],
            ids=ids[i:i + batch_size]
        )

    print("Ingestion complete.")
    print(f"Collection now contains {collection.count()} documents.")

if __name__ == "__main__":
    main()
