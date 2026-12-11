import json
import csv
from pathlib import Path

from src.chatbot import chatbot


ROOT_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_PATH = ROOT_DIR / "evaluation" / "questions.json"
OUTPUT_PATH = ROOT_DIR / "evaluation" / "chatbot_evaluation.csv"


def main():

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []

    print("\n=== EVALUASI CHATBOT RAG UNM ===")

    for item in questions:

        question_id = item["id"]
        question = item["question"]
        target_source = item["target_source"]

        print(f"\nMengujikan {question_id}: {question}")

        result = chatbot(question)

        answer = result["answer"]
        sources = result["sources"]

        print("Jawaban:", answer)
        print("Sumber:", sources)

        results.append({
            "id": question_id,
            "question": question,
            "target_source": target_source,
            "answer": answer,
            "sources": "; ".join(sources)
        })

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "question",
                "target_source",
                "answer",
                "sources"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nEvaluasi selesai!")
    print(f"Hasil tersimpan di: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()