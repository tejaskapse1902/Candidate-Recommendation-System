import os
import pickle
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer

router = APIRouter()

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Paths relative to this file: api/routes.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

INDEX_PATH = os.path.join(PROJECT_DIR, "data", "candidate.index")
META_PATH = os.path.join(PROJECT_DIR, "data", "candidate_meta.pkl")

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Lazy-loaded globals
model: Optional[SentenceTransformer] = None
index: Optional[faiss.Index] = None
meta: Optional[List[Dict[str, Any]]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(10, ge=1, le=50)
    location: Optional[str] = None
    job_mode: Optional[str] = None
    min_experience_years: Optional[float] = None

    @field_validator("location", "job_mode", mode="before")
    @classmethod
    def blank_to_none(cls, v):
        if v is None:
            return None
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


class CandidateHit(BaseModel):
    score: float
    candidate: Dict[str, Any]


def _ensure_loaded():
    global model, index, meta

    if model is None:
        print(f"[startup] loading model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)

    if index is None:
        print(f"[startup] loading index from: {INDEX_PATH}")
        if not os.path.exists(INDEX_PATH):
            raise HTTPException(
                status_code=500,
                detail=f"Index not found at {INDEX_PATH}. Run: python tools/build_index.py",
            )
        index = faiss.read_index(INDEX_PATH)
        print(f"[startup] index.ntotal = {index.ntotal}")

        if index.ntotal == 0:
            raise HTTPException(
                status_code=500,
                detail=f"Loaded index is empty (0 vectors). Rebuild with: python tools/build_index.py",
            )

    if meta is None:
        print(f"[startup] loading meta from: {META_PATH}")
        if not os.path.exists(META_PATH):
            raise HTTPException(
                status_code=500,
                detail=f"Metadata not found at {META_PATH}. Run: python tools/build_index.py",
            )
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)
        print(f"[startup] meta rows = {len(meta)}")

    if index.ntotal != len(meta):
        raise HTTPException(
            status_code=500,
            detail=f"Index size ({index.ntotal}) != meta size ({len(meta)}). Rebuild the index.",
        )


def _passes_filters(c: Dict[str, Any], req: SearchRequest) -> bool:
    # normalize request filters (empty/whitespace => ignored)
    req_location = (req.location or "").strip()
    req_job_mode = (req.job_mode or "").strip()

    if req_location:
        cand_loc = str(c.get("Location", "")).strip()
        if cand_loc.lower() != req_location.lower():
            return False

    if req_job_mode:
        cand_mode = str(c.get("JobMode", "")).strip()
        if cand_mode.lower() != req_job_mode.lower():
            return False

    if req.min_experience_years is not None:
        try:
            exp = float(c.get("ExperienceInYears", 0) or 0)
            if exp < float(req.min_experience_years):
                return False
        except Exception:
            return False

    return True


@router.get("/health")
def health():
    _ensure_loaded()
    return {"status": "ok", "index_size": int(index.ntotal)}  # type: ignore


@router.post("/recommend", response_model=List[CandidateHit])
def recommend(req: SearchRequest):
    _ensure_loaded()

    # Embed query
    q_emb = model.encode(  # type: ignore
        [req.query],
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine via inner product
    ).astype("float32")

    # Over-fetch and then filter
    overfetch = min(max(req.top_k * 5, req.top_k), 200)

    scores, ids = index.search(q_emb, overfetch)  # type: ignore

    scores, ids = index.search(q_emb, overfetch)  # type: ignore
    
    # print("[recommend] top ids:", ids[0][:10].tolist())
    # print("[recommend] top scores:", scores[0][:10].tolist())

    results: List[CandidateHit] = []
    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx < 0:
            continue

        cand = meta[idx]  # type: ignore
        if not _passes_filters(cand, req):
            continue

        results.append(CandidateHit(score=float(score)*100, candidate=cand))
        if len(results) >= req.top_k:
            break

    return results