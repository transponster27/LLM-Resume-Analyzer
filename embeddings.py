# embeddings.py
import os
import re
from typing import List
from dotenv import load_dotenv
from similarity import cosine_similarity

load_dotenv()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\+\#\.]+", text.lower())


def _bow_vector(text: str, vocab: List[str]) -> List[float]:
    tokens = _tokenize(text)
    counts = {t: 0 for t in vocab}
    for t in tokens:
        if t in counts:
            counts[t] += 1
    return [float(counts[t]) for t in vocab]


def _mock_embedding_similarity(resume_text: str, job_text: str) -> float:
    # lightweight baseline similarity using bag-of-words cosine similarity
    vocab = sorted(set(_tokenize(resume_text) + _tokenize(job_text)))
    if not vocab:
        return 0.0
    v1 = _bow_vector(resume_text, vocab)
    v2 = _bow_vector(job_text, vocab)
    return cosine_similarity(v1, v2)


def get_embedding_openai(text: str) -> List[float]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY missing. Set it in .env or use LLM_PROVIDER=mock.")

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return emb.data[0].embedding


def match_resume_job(resume_text: str, job_text: str) -> float:
    """
    Returns a match score percentage (0-100).
    Uses OpenAI embeddings in openai mode, otherwise a mock cosine baseline.
    """
    if LLM_PROVIDER == "mock":
        sim = _mock_embedding_similarity(resume_text, job_text)
        return round(sim * 100, 2)

    # OpenAI mode
    r_vec = get_embedding_openai(resume_text)
    j_vec = get_embedding_openai(job_text)
    sim = cosine_similarity(r_vec, j_vec)
    return round(sim * 100, 2)
