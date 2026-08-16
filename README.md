# bt-rag

A simple, self-hosted Retrieval-Augmented Generation (RAG) service for forum-style threaded data, powered by ChromaDB + FastAPI + sentence-transformers.

## Features

- Ingest threaded JSON conversations
- Persistent vector store (ChromaDB)
- Fast semantic search + LLM answering
- Fully containerized with Docker Compose
- Easy to swap in your own data

## Quick Start

### Prerequisites

- Docker + Docker Compose
- (Optional) An OpenAI-compatible LLM endpoint

### 1. Clone & configure
