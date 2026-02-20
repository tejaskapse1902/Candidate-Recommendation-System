import os
import pickle
from typing import Any, Dict, List

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Paths relative to this file: tools/build_index.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

DATA_PATH = os.path.join(PROJECT_DIR, "data", "data.xlsx")
INDEX_PATH = os.path.join(PROJECT_DIR, "data", "candidate.index")
META_PATH = os.path.join(PROJECT_DIR, "data", "candidate_meta.pkl")

# Use the most common "bge-small" model id
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def make_candidate_text(row: pd.Series) -> str:
    # Make a clean profile string for embedding.
    # You can tweak this template for better relevance.
    return (
        f"Candidate Profile\n"
        f"Candidate ID: {row.get('candidate_id','')}\n"
        f"Job Role: {row.get('job_role','')}\n"
        f"Skills: {row.get('skills','')}\n"
        f"Qualification: {row.get('qualification','')}\n"
        f"Experience Level: {row.get('experience_level','')}\n"
        f"Experience In Years: {row.get('ExperienceInYears','')}\n"
        f"Location: {row.get('Location','')}\n"
        f"Job Mode: {row.get('JobMode','')}\n"
        f"Shift: {row.get('Shift','')}\n"
        f"Package (LPA): {row.get('Package_LPA','')}\n"
        f"Notice Period: {row.get('NoticePeriod','')}\n"
    ).strip()


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Excel not found at: {DATA_PATH}")

    df = pd.read_excel(DATA_PATH)

    if "candidate_id" not in df.columns:
        raise ValueError("Your Excel must contain a 'candidate_id' column.")

    texts: List[str] = [make_candidate_text(df.iloc[i]) for i in range(len(df))]

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding candidates...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # important for cosine similarity w/ IndexFlatIP
    ).astype("float32")

    dim = embeddings.shape[1]
    print(f"Embeddings: {embeddings.shape}")

    # Cosine similarity = inner product when vectors are normalized
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    print(f"Saved FAISS index -> {INDEX_PATH}")

    meta: List[Dict[str, Any]] = df.to_dict(orient="records")
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)

    print(f"Saved metadata -> {META_PATH}")
    print(f"Done. Total candidates indexed: {index.ntotal}")


if __name__ == "__main__":
    main()