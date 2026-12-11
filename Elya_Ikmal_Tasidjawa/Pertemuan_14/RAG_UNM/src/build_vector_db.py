from pathlib import Path
import json

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "evaluation" / "chunks.json"
DB_DIR = BASE_DIR / "evaluation" / "chroma_db"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "unm_documents"

BATCH_SIZE = 32


def main():
    print("=" * 50)
    print("BUILD EMBEDDING DAN VECTOR DATABASE")
    print("=" * 50)

    # 1. Membaca data chunk
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Jumlah chunk: {len(chunks)}")

    # 2. Memuat model embedding
    print("\nMemuat model embedding...")
    model = SentenceTransformer(MODEL_NAME)

    # 3. Membuat database ChromaDB lokal
    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    # Menghapus collection lama agar tidak terjadi duplikasi
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # 4. Memproses embedding per batch
    print("\nMulai membuat embedding...")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]
        ids = [item["chunk_id"] for item in batch]

        metadatas = [
            {
                "source": item["source"],
                "chunk_index": item["chunk_index"]
            }
            for item in batch
        ]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings.tolist()
        )

        print(
            f"Memproses chunk "
            f"{start + 1}-{start + len(batch)} "
            f"dari {len(chunks)}"
        )

    # 5. Memeriksa jumlah data dalam database
    total_vectors = collection.count()

    print("\n" + "=" * 50)
    print("EMBEDDING SELESAI")
    print(f"Total vector: {total_vectors}")
    print(f"Model: {MODEL_NAME}")
    print(f"Database: {DB_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()