import os
import re
import uuid
import json
import logging
from typing import List, Dict, Any, Tuple, Optional
from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAGEngine")

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False
    logger.warning("chromadb not installed yet. Using fallback memory store.")

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

class VectorStoreManager:
    """Manages vector collection indexing, storage, and retrieval using ChromaDB."""
    def __init__(self):
        self.collection_name = "knowledge_base"
        if HAS_CHROMADB:
            self.client = chromadb.PersistentClient(path=settings.CHROMA_DB_DIR)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        else:
            self.client = None
            self.collection = None
            self.memory_db = []

    def add_chunks(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return 0
        
        documents = [c["content"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [c["id"] for c in chunks]

        if HAS_CHROMADB and self.collection:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
        else:
            for c in chunks:
                self.memory_db.append(c)
        return len(chunks)

    def query(self, query_text: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if HAS_CHROMADB and self.collection:
            count = self.collection.count()
            if count == 0:
                return []
            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"]
            )
            retrieved = []
            if results and results.get("documents"):
                docs = results["documents"][0]
                metas = results["metadatas"][0]
                distances = results["distances"][0]
                for doc, meta, dist in zip(docs, metas, distances):
                    similarity = max(0.0, round(1.0 - dist, 4))
                    retrieved.append({
                        "content": doc,
                        "metadata": meta,
                        "similarity": similarity,
                        "distance": round(dist, 4)
                    })
            return retrieved
        else:
            # Fallback keyword/ngram search
            query_words = set(query_text.lower().split())
            scored = []
            for c in self.memory_db:
                content_words = set(c["content"].lower().split())
                overlap = len(query_words.intersection(content_words))
                score = overlap / max(1, len(query_words))
                if score > 0:
                    scored.append({
                        "content": c["content"],
                        "metadata": c["metadata"],
                        "similarity": round(score, 4),
                        "distance": round(1.0 - score, 4)
                    })
            scored.sort(key=lambda x: x["similarity"], reverse=True)
            return scored[:top_k]

    def delete_document(self, filename: str):
        if HAS_CHROMADB and self.collection:
            try:
                self.collection.delete(where={"source": filename})
            except Exception as e:
                logger.error(f"Error deleting document from vector store: {e}")
        else:
            self.memory_db = [c for c in self.memory_db if c["metadata"].get("source") != filename]

    def list_documents(self) -> List[Dict[str, Any]]:
        docs_summary = {}
        if HAS_CHROMADB and self.collection:
            try:
                data = self.collection.get(include=["metadatas"])
                if data and data.get("metadatas"):
                    for meta in data["metadatas"]:
                        source = meta.get("source", "Unknown")
                        file_type = meta.get("file_type", "txt")
                        if source not in docs_summary:
                            docs_summary[source] = {"source": source, "chunks": 0, "file_type": file_type}
                        docs_summary[source]["chunks"] += 1
            except Exception as e:
                logger.error(f"Error listing collection docs: {e}")
        else:
            for c in self.memory_db:
                source = c["metadata"].get("source", "Unknown")
                file_type = c["metadata"].get("file_type", "txt")
                if source not in docs_summary:
                    docs_summary[source] = {"source": source, "chunks": 0, "file_type": file_type}
                docs_summary[source]["chunks"] += 1
        return list(docs_summary.values())


class DocumentProcessor:
    """Handles parsing and recursive text chunking."""
    @staticmethod
    def extract_text(file_path: str, filename: str) -> str:
        ext = filename.split(".")[-1].lower()
        text = ""
        if ext in ["txt", "md", "csv", "json"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == "pdf":
            if HAS_PYPDF:
                reader = PdfReader(file_path)
                pages_text = []
                for i, page in enumerate(reader.pages):
                    p_text = page.extract_text()
                    if p_text:
                        pages_text.append(f"[Page {i+1}]\n" + p_text)
                text = "\n\n".join(pages_text)
            else:
                text = f"PDF parsing requires pypdf. File uploaded: {filename}"
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        return text

    @staticmethod
    def chunk_text(text: str, filename: str, chunk_size: int = 600, overlap: int = 100) -> List[Dict[str, Any]]:
        if not text.strip():
            return []
        
        # Clean text
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        chunks = []
        start = 0
        text_len = len(text)
        chunk_idx = 0

        while start < text_len:
            end = start + chunk_size
            chunk_content = text[start:end]
            
            # Try to break at nice boundaries if possible
            if end < text_len:
                last_newline = chunk_content.rfind('\n')
                last_period = chunk_content.rfind('. ')
                break_point = max(last_newline, last_period)
                if break_point > chunk_size // 2:
                    end = start + break_point + (1 if last_period != -1 else 0)
                    chunk_content = text[start:end]

            chunk_id = f"{filename}_{chunk_idx}_{uuid.uuid4().hex[:6]}"
            chunks.append({
                "id": chunk_id,
                "content": chunk_content.strip(),
                "metadata": {
                    "source": filename,
                    "chunk_index": chunk_idx,
                    "char_length": len(chunk_content.strip()),
                    "file_type": filename.split(".")[-1].lower()
                }
            })
            chunk_idx += 1
            start = end - overlap if (end - overlap) > start else end

        return chunks


class RAGEngine:
    """Main Orchestration Engine for Knowledge Ingestion & Synthesis."""
    def __init__(self):
        self.vector_store = VectorStoreManager()
        self.processor = DocumentProcessor()

    def process_and_index_file(self, file_path: str, filename: str, chunk_size: int = 600, overlap: int = 100) -> Dict[str, Any]:
        raw_text = self.processor.extract_text(file_path, filename)
        chunks = self.processor.chunk_text(raw_text, filename, chunk_size, overlap)
        added_count = self.vector_store.add_chunks(chunks)
        return {
            "filename": filename,
            "char_count": len(raw_text),
            "total_chunks": added_count,
            "status": "Indexed successfully"
        }

    def delete_document(self, filename: str):
        self.vector_store.delete_document(filename)
        # Delete file from upload folder if exists
        file_path = os.path.join(settings.UPLOAD_DIR, filename)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                logger.error(f"Error removing file {file_path}: {e}")

    def synthesize_answer(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        retrieved_contexts = self.vector_store.query(query, top_k=top_k)
        
        if not retrieved_contexts:
            return {
                "query": query,
                "answer": "I don't have any indexed document context yet to answer your query. Please upload documents to the Knowledge Base.",
                "sources": [],
                "has_context": False
            }

        # Build prompt context
        context_str = ""
        sources = []
        for i, item in enumerate(retrieved_contexts, 1):
            source_info = f"Source {i}: [{item['metadata']['source']} (Chunk {item['metadata']['chunk_index']})]"
            context_str += f"\n--- {source_info} ---\n{item['content']}\n"
            sources.append({
                "source": item['metadata']['source'],
                "chunk_index": item['metadata']['chunk_index'],
                "content_snippet": item['content'][:200] + "...",
                "similarity": item['similarity']
            })

        # Synthesize answer using Gemini API if key exists or intelligent contextual fallback
        answer = self._call_llm_or_fallback(query, context_str, retrieved_contexts)

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "has_context": True
        }

    def _call_llm_or_fallback(self, query: str, context_str: str, items: List[Dict[str, Any]]) -> str:
        api_key = settings.GEMINI_API_KEY
        if api_key:
            try:
                import requests
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.DEFAULT_MODEL}:generateContent?key={api_key}"
                prompt = (
                    f"You are an intelligent RAG Assistant. Answer the user query strictly and accurately based on the provided document context below.\n"
                    f"Always cite your sources clearly using [Source X] format when using facts from the text.\n\n"
                    f"CONTEXT:\n{context_str}\n\n"
                    f"USER QUERY: {query}\n\n"
                    f"ANSWER:"
                )
                payload = {"contents": [{"parts": [{"text": prompt}]}]}
                headers = {"Content-Type": "application/json"}
                resp = requests.post(url, json=payload, headers=headers, timeout=15)
                if resp.status_code == 200:
                    res_data = resp.json()
                    candidates = res_data.get("candidates", [])
                    if candidates and "content" in candidates[0]:
                        parts = candidates[0]["content"].get("parts", [])
                        if parts:
                            return parts[0].get("text", "")
            except Exception as e:
                logger.error(f"Gemini API call error: {e}")

        # Intelligent context synthesis fallback
        top_item = items[0]
        summary_intro = f"Based on knowledge retrieved from **{top_item['metadata']['source']}** (similarity: {top_item['similarity']*100:.1f}%):\n\n"
        snippets = "\n\n".join([f"> **[{item['metadata']['source']}]**: {item['content']}" for item in items[:2]])
        return summary_intro + snippets


rag_engine = RAGEngine()
