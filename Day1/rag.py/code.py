import openai
import faiss
import numpy as np
from pypdf import PdfReader
from PIL import Image
import pytesseract

openai.api_key = "OPENAI_API_KEY"

# -----------------------
# Loaders
# -----------------------
def load_pdf(path):
    reader = PdfReader(path)
    return " ".join(page.extract_text() for page in reader.pages)

def load_image(path):
    return pytesseract.image_to_string(Image.open(path))

def load_audio(path):
    with open(path, "rb") as f:
        transcript = openai.audio.transcriptions.create(
            file=f,
            model="gpt-4o-transcribe"
        )
    return transcript.text

# -----------------------
# Chunking
# -----------------------
def chunk_text(text, size=400, overlap=100):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[i:i + size]))
    return chunks

# -----------------------
# Embeddings
# -----------------------
def embed(texts):
    res = openai.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return np.array([e.embedding for e in res.data]).astype("float32")

# -----------------------
# MAIN
# -----------------------
if __name__ == "__main__":
    text = ""
    text += load_pdf("data/doc.pdf")
    text += load_image("data/image.png")
    text += load_audio("data/audio.wav")

    chunks = chunk_text(text)
    vectors = embed(chunks)

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    query = input("Ask: ")
    q_vec = embed([query])
    _, ids = index.search(q_vec, 3)

    context = "\n".join(chunks[i] for i in ids[0])

    prompt = f"""
Answer using ONLY the context below.
If not present, say the info is not available.

Context:
{context}

Question:
{query}
"""

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAnswer:\n", response.choices[0].message.content)
