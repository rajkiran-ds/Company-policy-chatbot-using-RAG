# 🤖 Company Policy Chatbot — RAG powered by LangChain

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/LangChain-RAG_Pipeline-1C3C3C?logo=langchain&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/VectorDB-FAISS-005571">
  <img src="https://img.shields.io/badge/LLM-Llama3_(Ollama)-black?logo=ollama&logoColor=white">
  <img src="https://img.shields.io/badge/Docker-Supported-2496ED?logo=docker&logoColor=white">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

An end-to-end **Retrieval-Augmented Generation (RAG)** chatbot that answers employee questions about a company's HR handbook — grounded strictly in the source PDF. Instead of relying on an LLM's general knowledge (which risks hallucinating policy details), the system retrieves the exact relevant sections of the document and generates answers only from that context.

---

## 📌 Problem Statement

Employees frequently need quick answers to policy questions — leave balances, remote work rules, disciplinary procedures — without reading the full handbook. A generic LLM either doesn't have access to this private document or may confidently fabricate incorrect answers. This project solves that with a retrieval-first pipeline that grounds every answer in the source text and explicitly declines to answer when information isn't present.

---

## 🧠 Architecture / Pipeline

```
policy.pdf
   │
   ▼
PyPDFLoader                → parses PDF into page-level documents
   │
   ▼
RecursiveCharacterTextSplitter  → 500-char chunks, 50-char overlap
   │
   ▼
HuggingFaceEmbeddings (all-MiniLM-L6-v2) → text → vector embeddings
   │
   ▼
FAISS VectorStore           → indexed for similarity search
   │
   ▼
User Query → similarity_search(k=3) → top 3 relevant chunks
   │
   ▼
Prompt Template (context + question) → ChatOllama (Llama3, temp=0)
   │
   ▼
Streamlit UI → grounded answer displayed
```

---

## ⚙️ Pipeline Configuration

| Component            | Choice                                   | Notes                                    |
|-----------------------|-------------------------------------------|--------------------------------------------|
| Chunk size            | 500 characters                            | Balances context completeness vs. precision |
| Chunk overlap          | 50 characters                              | Preserves context across chunk boundaries    |
| Retrieval depth (k)    | 3                                          | Top-3 most similar chunks per query           |
| Embedding model        | `sentence-transformers/all-MiniLM-L6-v2`  | Lightweight, runs fully offline               |
| LLM                    | Llama3 (via Ollama)                        | Local inference, temperature=0 for determinism |
| Vector store            | FAISS (in-memory)                          | Fast cosine similarity search                  |

---

## 🛠️ Tech Stack

| Layer            | Technology                                      |
|-------------------|--------------------------------------------------|
| UI                | Streamlit                                         |
| Orchestration      | LangChain                                        |
| Document Loading    | PyPDFLoader (langchain-community)              |
| Chunking            | RecursiveCharacterTextSplitter                 |
| Embeddings          | HuggingFace `all-MiniLM-L6-v2`                 |
| Vector Store        | FAISS (`faiss-cpu`)                            |
| LLM                 | Llama3 via Ollama                              |
| Language            | Python 3.13                                     |

---

## ✨ Features

- 🔍 Semantic search across the full handbook — not just keyword matching
- 🧩 Context-grounded answers with explicit refusal when info isn't found
- ⚡ Fully local inference — no external API key required
- 🖥️ Simple Streamlit chat interface
- 🐳 Docker-ready for reproducible deployment
- 📚 Swappable source document — point the loader at any company PDF

---

## 📁 Project Structure

```
langchain-policy-chatbot/
├── app.py                 # Main Streamlit application
├── data/
│   └── policy.pdf          # Source company policy document
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
└── README.md
```

---

## 🐳 Docker Support

```bash
# Build the image
docker build -t policy-chatbot .

# Run the container
docker run -p 8501:8501 policy-chatbot
```

> Note: since the LLM runs via Ollama, the container needs network access to an Ollama instance (either running on the host or as a sidecar container) — see Setup section below.

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.13
- [Ollama](https://ollama.com) installed and running locally

### 1. Clone the repository
```bash
git clone https://github.com/rajkiran-ds/langchain-policy-chatbot.git
cd langchain-policy-chatbot
```

### 2. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Pull the Llama3 model
```bash
ollama pull llama3
```

### 5. Run the app
```bash
streamlit run app.py
```

App runs at `http://localhost:8501`.

---

## 💬 Example Queries

| Question                                          | Behavior                                              |
|-------------------------------------------------------|----------------------------------------------------------|
| "How many days of paid annual leave do I get?"          | Retrieves Leave Policy section → "20 days"                |
| "Can I work remotely without manager approval?"          | Retrieves Remote Work Policy → "No, approval required"     |
| "What is the company's stock price?"                      | Not in document → "I could not find that in the policy document." |

---

## 🗺️ Roadmap

- [ ] Persist FAISS index to disk (`@st.cache_resource`) to avoid rebuilding on every restart
- [ ] Add page-number citations alongside answers
- [ ] Swap Ollama for a hosted LLM API (Anthropic/OpenAI/Groq) for cloud deployment
- [ ] Add conversational memory for follow-up questions
- [ ] Add retrieval evaluation metrics (precision@k)

---

## 👤 Author

**Pendyala Raj Kiran Reddy**
GitHub: [rajkiran-ds](https://github.com/rajkiran-ds)
LinkedIn: [raj-kiran-reddy](https://linkedin.com/in/raj-kiran-reddy-b248173a6)

---

## 📄 License

Licensed under the MIT License — see the `LICENSE` file for details.