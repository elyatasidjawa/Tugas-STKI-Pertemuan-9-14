from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "evaluation"

OUTPUT_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_text(text, chunk_size, overlap):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


all_chunks = []
txt_files = sorted(DATASET_DIR.glob("*.txt"))

for file in txt_files:
    text = file.read_text(encoding="utf-8")

    chunks = split_text(
        text,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    for index, chunk in enumerate(chunks, start=1):
        all_chunks.append({
            "chunk_id": f"{file.stem}_chunk_{index}",
            "source": file.name,
            "chunk_index": index,
            "text": chunk
        })

output_file = OUTPUT_DIR / "chunks.json"

with output_file.open("w", encoding="utf-8") as f:
    json.dump(
        all_chunks,
        f,
        ensure_ascii=False,
        indent=2
    )

print("=" * 50)
print("CHUNKING DATASET RAG UNM")
print("=" * 50)
print(f"Jumlah dokumen: {len(txt_files)}")
print(f"Chunk size: {CHUNK_SIZE}")
print(f"Chunk overlap: {CHUNK_OVERLAP}")
print(f"Total chunk: {len(all_chunks)}")
print(f"Output: {output_file}")
print("=" * 50)