import json
from pathlib import Path

from sentence_transformers import CrossEncoder
from hybrid_retrieval import hybrid_search


# =========================
# KONFIGURASI
# =========================

QUESTIONS_PATH = "evaluation/questions.json"
OUTPUT_PATH = "evaluation/retrieval_results.json"

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

TOP_K_CANDIDATES = 20
TOP_K_FINAL = 5


# =========================
# LOAD PERTANYAAN
# =========================

print("Memuat pertanyaan evaluasi...")

with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
    questions = json.load(file)

print(f"Jumlah pertanyaan: {len(questions)}")


# =========================
# LOAD RERANKER
# =========================

print("\nMemuat Cross-Encoder...")

reranker = CrossEncoder(RERANKER_MODEL)

print("Reranker siap.")


# =========================
# EVALUASI RETRIEVAL
# =========================

all_results = []

for item in questions:

    question_id = item["id"]
    query = item["question"]
    target_source = item["target_source"]

    print("\n" + "=" * 80)
    print(f"{question_id}: {query}")
    print("=" * 80)

    # Ambil 20 kandidat dari Hybrid
    candidates = hybrid_search(
        query,
        top_k=TOP_K_CANDIDATES
    )

    if not candidates:
        print("Tidak ada kandidat ditemukan.")
        continue

    # Pasangan query dan dokumen untuk Cross-Encoder
    pairs = [
        [query, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    # Simpan skor reranker
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    # Urutkan berdasarkan skor reranker
    reranked = sorted(
        candidates,
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    final_results = reranked[:TOP_K_FINAL]

    # Periksa apakah target dokumen muncul dalam top 5
    relevant_found = any(
        result["source"] == target_source
        for result in final_results
    )

    print(f"Dokumen target: {target_source}")
    print(f"Target ditemukan dalam Top {TOP_K_FINAL}: {relevant_found}")

    question_result = {
        "id": question_id,
        "question": query,
        "target_source": target_source,
        "target_found_in_top5": relevant_found,
        "results": []
    }

    for rank, result in enumerate(final_results, start=1):

        print(f"\nRank {rank}")
        print("Source       :", result["source"])
        print("Chunk ID     :", result["chunk_id"])
        print("Rerank Score :", round(result["rerank_score"], 4))
        print("Text         :", result["text"])

        question_result["results"].append({
            "rank": rank,
            "chunk_id": result["chunk_id"],
            "source": result["source"],
            "chunk_index": result["chunk_index"],
            "rrf_score": result["score"],
            "rerank_score": result["rerank_score"],
            "text": result["text"]
        })

    all_results.append(question_result)


# =========================
# RINGKASAN EVALUASI
# =========================

total_questions = len(all_results)

target_hits = sum(
    result["target_found_in_top5"]
    for result in all_results
)

hit_rate = (
    target_hits / total_questions * 100
    if total_questions > 0
    else 0
)

print("\n" + "=" * 80)
print("RINGKASAN EVALUASI RETRIEVAL")
print("=" * 80)

print(f"Jumlah pertanyaan      : {total_questions}")
print(f"Target dokumen Top 5   : {target_hits}")
print(f"Hit Rate Top 5         : {hit_rate:.2f}%")


# =========================
# SIMPAN HASIL
# =========================

output_file = Path(OUTPUT_PATH)
output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        all_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print(f"\nHasil tersimpan di: {OUTPUT_PATH}")