import re


def tokenize(text):
    return set(re.findall(r"\b[a-zA-Z0-9]+\b", text.lower()))


def generate_answer(question, retrieved_chunks):
    """
    Menghasilkan jawaban berdasarkan kalimat paling relevan
    dari dokumen hasil retrieval dan reranking.
    """

    if not retrieved_chunks:
        return "Informasi tidak ditemukan dalam dokumen."

    question_tokens = tokenize(question)

    stopwords = {
        "berapa", "apa", "apakah", "bagaimana", "untuk",
        "yang", "dan", "di", "ke", "dari", "dalam",
        "pada", "adalah", "minimal", "mengikuti"
    }

    keywords = question_tokens - stopwords

    candidates = []

    for chunk in retrieved_chunks[:5]:

        text = chunk.get("text", "")

        sentences = re.split(
            r'(?<=[.!?])\s+|\n',
            text
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if len(sentence) < 15:
                continue

            sentence_tokens = tokenize(sentence)

            overlap = keywords & sentence_tokens

            score = len(overlap)

            # Prioritaskan kalimat yang memuat kata KKN
            if "kkn" in sentence_tokens and "kkn" in keywords:
                score += 3

            # Pertanyaan tentang SKS perlu kalimat yang memuat SKS
            if "sks" in sentence_tokens and "sks" in keywords:
                score += 3

            # Kalimat yang memuat angka dapat relevan
            if re.search(r"\d+", sentence):
                score += 1

            if score > 0:
                candidates.append({
                    "sentence": sentence,
                    "score": score,
                    "source": chunk.get("source", "Dokumen UNM")
                })

    if not candidates:
        return "Informasi tidak ditemukan dalam dokumen."

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = candidates[0]

    return (
        f"{best['sentence']}\n\n"
        f"Sumber: {best['source']}"
    )


if __name__ == "__main__":

    question = (
        "Berapa jumlah SKS minimal untuk mengikuti KKN Reguler di UNM?"
    )

    chunks = [
        {
            "source": "D10_Panduan_Kuliah_Kerja_Nyata_UNM.txt",
            "text": (
                "KKN Reguler di UNM mensyaratkan minimal 110 SKS. "
                "KKN PPL Terpadu mensyaratkan minimal 120 SKS."
            )
        }
    ]

    print("\nPertanyaan:")
    print(question)

    print("\nJawaban:")
    print(generate_answer(question, chunks))