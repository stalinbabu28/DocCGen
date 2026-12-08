import pickle
from pathlib import Path

from pipeline.config import current, required, resource_cache
from retrieval.documents import catalog


@resource_cache
def resources():
    cfg = current()
    path = required(cfg.embeddings_path, "embeddings_path")
    encoder = required(cfg.encoder_path, "encoder_path", directory=True)
    docs = catalog()
    with path.open("rb") as f:
        database = pickle.load(f)  # trusted historical embedding artifact only
    if not database:
        raise ValueError(f"Empty embedding database: {path}")
    rows = []
    for item in database:
        key = Path(item["path"].replace("\\", "/")).stem
        if key not in docs.paths:
            raise ValueError(f"Unresolved embedding document: {key}")
        rows.append((item["embedding"], docs.paths[key]))
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(encoder), local_files_only=True), rows


def cosine_similarity(a, b):
    import numpy as np
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(query, k=5):
    model, rows = resources()
    query_emb = model.encode(query)
    scores = [(cosine_similarity(query_emb, embedding), path) for embedding, path in rows]
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:k]
