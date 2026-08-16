import os

# Chroma
CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "bt_forum")

# Embedding
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_MAX_SEQ_LENGTH = 256

# Chunking (word-based)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "180"))
OVERLAP = int(os.getenv("OVERLAP", "30"))

# Data
DATA_PATH = os.getenv("DATA_PATH", "/data/threaded.json")

# LLM proxy
LLM_API = os.getenv("LLM_API", "http://192.100.110.28:8081/v1/chat/completions")
