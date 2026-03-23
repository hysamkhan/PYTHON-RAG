import os
import pickle
import hashlib
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import openai
from openai import OpenAI
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY_HERE")
EMBED_MODEL    = "text-embedding-3-small"
CHAT_MODEL     = "gpt-4o-mini"
CHUNK_SIZE     = 800          # characters
CHUNK_OVERLAP  = 150
TOP_K          = 5            # retrieved chunks per query
VECTOR_DB_PATH = "vector_store.pkl"

client = OpenAI(api_key=OPENAI_API_KEY)

# ── In-Memory Vector Store ─────────────────────────────────────────────────────
class SimpleVectorStore:
    """Lightweight vector store — no external DB needed."""

    def __init__(self):
        self.embeddings: list[np.ndarray] = []
        self.chunks:     list[str]         = []
        self.metadata:   list[dict]        = []

    def add(self, chunks: list[str], meta: list[dict]):
        """Add chunks in batches to respect OpenAI's 300k tokens/request limit."""
        BATCH_SIZE = 500  # ~800 chars ≈ 200 tokens each → ~100k tokens/batch
        texts = [c.replace("\n", " ") for c in chunks]
        for i in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[i : i + BATCH_SIZE]
            batch_chunks = chunks[i : i + BATCH_SIZE]
            batch_meta = meta[i : i + BATCH_SIZE]
            resp = client.embeddings.create(model=EMBED_MODEL, input=batch_texts)
            for j, emb_data in enumerate(resp.data):
                self.embeddings.append(np.array(emb_data.embedding, dtype=np.float32))
                self.chunks.append(batch_chunks[j])
                self.metadata.append(batch_meta[j])

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        if not self.embeddings:
            return []
        resp = client.embeddings.create(model=EMBED_MODEL, input=[query])
        q_emb = np.array(resp.data[0].embedding, dtype=np.float32)
        matrix = np.stack(self.embeddings)           # (N, D)
        scores = matrix @ q_emb / (
            np.linalg.norm(matrix, axis=1) * np.linalg.norm(q_emb) + 1e-9
        )
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            {"text": self.chunks[i], "score": float(scores[i]), **self.metadata[i]}
            for i in top_idx
        ]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"embeddings": self.embeddings,
                         "chunks": self.chunks,
                         "metadata": self.metadata}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.embeddings = data["embeddings"]
        self.chunks     = data["chunks"]
        self.metadata   = data["metadata"]

    @property
    def size(self):
        return len(self.chunks)


# ── Chunker ────────────────────────────────────────────────────────────────────
def chunk_text(text: str, source: str = "document") -> tuple[list[str], list[dict]]:
    chunks, meta = [], []
    start, idx = 0, 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            meta.append({"source": source, "chunk_id": idx, "start": start})
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks, meta


# ── Boot: load existing store ──────────────────────────────────────────────────
vector_store = SimpleVectorStore()
if Path(VECTOR_DB_PATH).exists():
    vector_store.load(VECTOR_DB_PATH)
    print(f"✅ Loaded vector store with {vector_store.size} chunks")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Chatbot — Learning Python", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Schemas ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []   # [{"role": "user"|"assistant", "content": "..."}]

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int

class StatusResponse(BaseModel):
    chunks_in_db: int
    model: str
    embed_model: str
    ready: bool


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("static/index.html")


@app.get("/api/status", response_model=StatusResponse)
async def status():
    return StatusResponse(
        chunks_in_db=vector_store.size,
        model=CHAT_MODEL,
        embed_model=EMBED_MODEL,
        ready=vector_store.size > 0,
    )


@app.post("/api/upload")
async def upload_book(file: UploadFile = File(...)):
    """Upload a .txt or .pdf file and index it into the vector store."""
    content = await file.read()

    if file.filename.endswith(".pdf"):
        try:
            import fitz  # PyMuPDF
            doc  = fitz.open(stream=content, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
        except ImportError:
            raise HTTPException(
                status_code=400,
                detail="PyMuPDF not installed. Upload a .txt file or run: pip install pymupdf"
            )
    else:
        text = content.decode("utf-8", errors="replace")

    chunks, meta = chunk_text(text, source=file.filename)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text extracted from file.")

    vector_store.add(chunks, meta)
    vector_store.save(VECTOR_DB_PATH)

    return {
        "message": f"✅ Indexed {len(chunks)} chunks from '{file.filename}'",
        "chunks_added": len(chunks),
        "total_chunks": vector_store.size,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if vector_store.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload your book first via /api/upload."
        )

    # 1. Retrieve relevant chunks
    results = vector_store.search(req.message, k=TOP_K)
    context = "\n\n---\n\n".join(
        f"[Chunk {r['chunk_id']} | score {r['score']:.3f}]\n{r['text']}"
        for r in results
    )

    # 2. Build messages
    system_prompt = (
        "You are an expert Python tutor. Answer questions using ONLY the provided "
        "context from the book 'Learning Python'. Be concise, accurate, and include "
        "code examples where helpful. Return a structured response in Markdown with "
        "clear sections, short lists, and selective bold emphasis. Keep it readable "
        "and practical. If the answer is not in the context, say so.\n\n"
        f"CONTEXT:\n{context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    # Include last 6 turns of history to keep context window manageable
    for turn in req.history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": req.message})

    # 3. Call LLM
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=1200,
    )
    answer = (response.choices[0].message.content or "").strip()

    # 4. Return
    sources = [{"chunk_id": r["chunk_id"], "score": round(r["score"], 3),
                "preview": r["text"][:120] + "…"} for r in results]

    return ChatResponse(answer=answer, sources=sources, chunks_used=len(results))


@app.delete("/api/reset")
async def reset_store():
    """Clear the vector store (useful for re-indexing)."""
    vector_store.embeddings.clear()
    vector_store.chunks.clear()
    vector_store.metadata.clear()
    if Path(VECTOR_DB_PATH).exists():
        Path(VECTOR_DB_PATH).unlink()
    return {"message": "Vector store cleared."}


# ── Dev runner ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
