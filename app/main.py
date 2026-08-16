from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import chromadb
import requests
from embedder import embed
from config import CHROMA_HOST, CHROMA_PORT, COLLECTION_NAME, LLM_API

app = FastAPI(
    title="bt-rag",
    description="RAG API over Babylon Towers forum data",
    version="1.0.0"
)

client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
collection = client.get_or_create_collection(COLLECTION_NAME)

print(f"Connected to Chroma at {CHROMA_HOST}:{CHROMA_PORT}")
print(f"Using collection: {COLLECTION_NAME} ({collection.count()} documents)")

class RetrieveRequest(BaseModel):
    query: str
    k: int = 5

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "default"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512

@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "document_count": collection.count()
    }

@app.get("/stats")
def stats():
    return {
        "collection": COLLECTION_NAME,
        "document_count": collection.count(),
        "chroma_host": CHROMA_HOST,
        "chroma_port": CHROMA_PORT
    }

@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    q_emb = embed([req.query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=req.k
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    context_blocks = []
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        context_blocks.append(
            f"[Source {i+1} | thread={meta.get('thread_id')} | title={meta.get('thread_title')}]\n{doc}"
        )

    return {
        "query": req.query,
        "context": "\n\n---\n\n".join(context_blocks)
    }

@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    try:
        response = requests.post(
            LLM_API,
            json={
                "model": req.model,
                "messages": [m.model_dump() for m in req.messages],
                "temperature": req.temperature,
                "max_tokens": req.max_tokens
            },
            timeout=120
        )
        return response.json()
    except Exception as e:
        return {"error": f"LLM request failed: {str(e)}"}
