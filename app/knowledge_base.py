"""
knowledge_base.py
Builds and manages the FAISS vector index from medical_knowledge.csv
Run this once before starting the app: python app/knowledge_base.py
"""

import os
import pickle
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "medical_knowledge.csv")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "faiss_index.bin")
META_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "metadata.pkl")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_index():
    """Load CSV, generate embeddings, save FAISS index + metadata."""
    print("Loading medical knowledge base...")
    df = pd.read_csv(DATA_PATH)

    # Build rich text for each disease to embed
    docs = []
    for _, row in df.iterrows():
        text = (
            f"Disease: {row['disease']}. "
            f"Symptoms: {row['symptoms']}. "
            f"Description: {row['description']}. "
            f"Urgency: {row['urgency']}."
        )
        docs.append(text)

    print(f"Encoding {len(docs)} medical records...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(docs, show_progress_bar=True, normalize_embeddings=True)

    # Build FAISS flat index (cosine similarity via normalised L2)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)          # Inner product = cosine on normalised vecs
    index.add(np.array(embeddings, dtype="float32"))

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    metadata = df.to_dict(orient="records")
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Index saved to {INDEX_PATH}")
    print(f"Metadata saved to {META_PATH}")
    print("Knowledge base ready!")


def load_index():
    """Load pre-built FAISS index and metadata."""
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            "FAISS index not found. Run: python app/knowledge_base.py"
        )
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata


def search(query: str, top_k: int = 3):
    """Search the knowledge base for the most relevant diseases."""
    index, metadata = load_index()
    model = SentenceTransformer(EMBED_MODEL)
    query_vec = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(np.array(query_vec, dtype="float32"), top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        entry = metadata[idx].copy()
        entry["relevance_score"] = round(float(score), 3)
        results.append(entry)
    return results


if __name__ == "__main__":
    build_index()
