# 🐍 PyBook RAG — Learning Python Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot built with:
- **FastAPI** — async web framework + REST API
- **OpenAI** — `text-embedding-3-small` for embeddings, `gpt-4o-mini` for generation
- **NumPy** — cosine-similarity vector search (no external DB needed)
- A beautiful dark-mode **single-page app** frontend

---

## 📁 Project Structure

```
rag-chatbot/
├── main.py             ← FastAPI app + RAG pipeline
├── requirements.txt
├── vector_store.pkl    ← auto-created after first upload
└── static/
    └── index.html      ← full SPA frontend
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your OpenAI API key
```bash
export OPENAI_API_KEY="sk-..."
```
Or open `main.py` and replace `"YOUR_OPENAI_API_KEY_HERE"` directly.

### 3. Run the server
```bash
python main.py
# or
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the UI
Visit **http://localhost:8000** in your browser.

### 5. Upload your book
Click **"Click or drag & drop"** in the sidebar and select:
- `learning_python.txt`  (plain text export)
- `learning_python.pdf`  (requires `pymupdf`)

The book (~8 MB) will be chunked into ~800-char pieces, embedded, and saved to `vector_store.pkl`.

### 6. Ask questions!
Type any Python question in the chat box. The RAG pipeline will:
1. Embed your query
2. Find the top-5 most similar chunks via cosine similarity
3. Feed them as context to GPT-4o-mini
4. Stream back a grounded, source-cited answer

---

## 🔌 REST API

| Method | Endpoint       | Description                              |
|--------|----------------|------------------------------------------|
| GET    | `/`            | Serve the SPA frontend                   |
| GET    | `/api/status`  | Check readiness + chunk count            |
| POST   | `/api/upload`  | Upload & index a .txt or .pdf file       |
| POST   | `/api/chat`    | Send a message, get RAG answer + sources |
| DELETE | `/api/reset`   | Clear the vector store                   |
| GET    | `/docs`        | Swagger interactive API docs             |

### Chat request body
```json
{
  "message": "What are Python decorators?",
  "history": [
    {"role": "user",      "content": "Tell me about functions"},
    {"role": "assistant", "content": "Functions in Python …"}
  ]
}
```

### Chat response
```json
{
  "answer": "Decorators are …",
  "sources": [
    {"chunk_id": 42, "score": 0.871, "preview": "A decorator is a …"}
  ],
  "chunks_used": 5
}
```

---

## ⚙️ Tuning Parameters (top of `main.py`)

| Variable       | Default                   | Effect                              |
|----------------|---------------------------|-------------------------------------|
| `CHUNK_SIZE`   | 800 chars                 | Larger = more context per chunk     |
| `CHUNK_OVERLAP`| 150 chars                 | Prevents cutting mid-sentence       |
| `TOP_K`        | 5                         | Chunks retrieved per query          |
| `CHAT_MODEL`   | `gpt-4o-mini`             | Change to `gpt-4o` for higher quality |
| `EMBED_MODEL`  | `text-embedding-3-small`  | Cheapest & fast                     |

---

## 💡 How RAG Works

```
User question
     │
     ▼
[Embed question]  ──► text-embedding-3-small
     │
     ▼
[Cosine similarity search]  ──► top-5 chunks from vector_store.pkl
     │
     ▼
[Build prompt]  =  system + retrieved context + chat history + question
     │
     ▼
[GPT-4o-mini]  ──► grounded answer
     │
     ▼
[Return answer + source metadata]
```

---

## 🧩 Extending

- **Persistent DB**: swap `SimpleVectorStore` for Chroma, Qdrant, or Pinecone
- **Better chunking**: use `langchain.text_splitter.RecursiveCharacterTextSplitter`
- **Streaming**: add `stream=True` to the OpenAI call and use `StreamingResponse`
- **Auth**: add FastAPI `Depends` with API-key header checking
