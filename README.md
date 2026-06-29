# RAG Autonomous Intelligence Engine (Vector Database Chatbot)

[![Python](https.img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple.svg)](https://www.trychroma.com/)

An enterprise-grade, full-stack Retrieval-Augmented Generation (RAG) chatbot designed for autonomous context retrieval and synthesis over indexed vector document databases.

---

## 🌟 Key Features

- 🧠 **Vector DB Integration**: Leverages **ChromaDB** persistent vector storage for high-speed semantic similarity matching.
- 📄 **Multi-Format Document Ingestion**: Native text extraction and recursive chunking for **PDF**, **TXT**, **Markdown (MD)**, and **CSV** files.
- ⚡ **Real-Time Citation Tracking**: Displays retrieved source snippets and cosine similarity match scores alongside synthesized answers.
- 🎛️ **Hyperparameter Control**: Adjust chunk sizes, overlap tokens, and top-K document retrieval parameters dynamically through the UI.
- 🎨 **Glassmorphic UI**: Ultra-modern, high-performance dark-mode interface with instant file indexing feedback and chat history streaming.

---

## 🛠️ System Architecture

```mermaid
graph TD
    User([User / Browser UI]) <--> API[FastAPI Server Engine]
    API <--> Ingest[Document Processing & Recursive Chunking]
    Ingest --> VectorDB[(ChromaDB Vector Store)]
    API <--> Query[Semantic Similarity Retriever]
    Query <--> VectorDB
    API <--> LLM[Google Gemini / LLM Synthesis Engine]
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/digitexaai-hash/RAG_Agent.git
cd RAG_Agent

# Install required python libraries
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)

Create a `.env` file or export your API key for enhanced LLM generation:

```bash
export GEMINI_API_KEY="your_google_gemini_api_key_here"
```

*Note: If no API key is set, the system seamlessly operates using intelligent contextual extraction synthesis.*

### 3. Launch the Application

Run the FastAPI uvicorn server:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Open your browser and navigate to `http://localhost:8000`.

---

## 📄 License

MIT License © 2026 RAG Agent Engineering Team.
