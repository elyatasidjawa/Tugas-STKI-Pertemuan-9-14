import json
import re
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

from src.generator import generate_answer


# =========================
# KONFIGURASI
# =========================

ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT_DIR / "evaluation" / "chunks.json"
CHROMA_PATH = ROOT_DIR / "evaluation" / "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

TOP_K_RETRIEVAL = 20
TOP_K_RERANK = 5
RRF_K = 60

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# LOAD DATA DAN MODEL
# =========================

print("Memuat chunk dokumen...")

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Jumlah chunk: {len(chunks)}")

print("Memuat embedding model...")
embedding_model = SentenceTransformer(
    EMBEDDING_MODEL,
    device=DEVICE
)

print("Memuat ChromaDB...")
client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_collection("unm_documents")

print("Memuat BM25...")
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_corpus = [
    tokenize(chunk["text"])
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_corpus)

print("Memuat CrossEncoder reranker...")
reranker = CrossEncoder(
    RERANKER_MODEL,
    device=DEVICE
)

print("Semua komponen RAG berhasil dimuat.")


# =========================
# HYBRID RETRIEVAL
# =========================

def hybrid_retrieval(question):

    candidates = {}

    # Semantic Search
    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K_RETRIEVAL
    )

    semantic_ids = semantic_results["ids"][0]
    semantic_docs = semantic_results["documents"][0]
    semantic_metadata = semantic_results["metadatas"][0]

    for rank, chunk_id in enumerate(semantic_ids, start=1):

        metadata = semantic_metadata[rank - 1] or {}

        candidates[chunk_id] = {
            "chunk_id": chunk_id,
            "source": metadata.get("source", "Unknown"),
            "text": semantic_docs[rank - 1],
            "rrf_score": 1 / (RRF_K + rank)
        }

    # BM25 Search
    bm25_scores = bm25.get_scores(tokenize(question))

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:TOP_K_RETRIEVAL]

    for rank, index in enumerate(bm25_indices, start=1):

        chunk = chunks[index]
        chunk_id = chunk["chunk_id"]

        if chunk_id not in candidates:

            candidates[chunk_id] = {
                "chunk_id": chunk_id,
                "source": chunk["source"],
                "text": chunk["text"],
                "rrf_score": 0
            }

        candidates[chunk_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return ranked_candidates[:TOP_K_RETRIEVAL]


# =========================
# RERANKING
# =========================

def rerank_retrieval(question, candidates):

    pairs = [
        (question, candidate["text"])
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    reranked = sorted(
        candidates,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked[:TOP_K_RERANK]


# =========================
# CHATBOT RAG
# =========================

def chatbot(question):

    candidates = hybrid_retrieval(question)

    retrieved_chunks = rerank_retrieval(
        question,
        candidates
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    sources = list(dict.fromkeys(
        chunk["source"]
        for chunk in retrieved_chunks
    ))

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks
    }


# =========================
# TEST CHATBOT
# =========================

if __name__ == "__main__":

    question = input("\nMasukkan pertanyaan tentang UNM: ")

    result = chatbot(question)

    print("\n=== JAWABAN CHATBOT ===")
    print(result["answer"])

    print("\n=== SUMBER DOKUMEN ===")
    for source in result["sources"]:
        print("-", source)