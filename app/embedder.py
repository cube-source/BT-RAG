from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, EMBEDDING_MAX_SEQ_LENGTH

model = SentenceTransformer(EMBEDDING_MODEL)
model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH

def embed(texts: list[str]) -> list[list[float]]:
    return model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True
    ).tolist()
