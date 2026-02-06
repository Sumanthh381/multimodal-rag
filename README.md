# Multimodal RAG System (PDF + Image + Audio)

This project demonstrates a simple Retrieval-Augmented Generation (RAG) pipeline using:
- PDFs
- Images (OCR)
- Audio (transcribed text)
- FAISS for vector search
- OpenAI embeddings + chat models

## How it works
1. Load content from multiple modalities
2. Convert everything to text
3. Chunk the text
4. Create embeddings
5. Retrieve relevant chunks
6. Generate answers using LLM + retrieved context

## Run
```bash
pip install -r requirements.txt
python rag.py
