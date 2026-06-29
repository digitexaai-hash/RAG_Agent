import os
import shutil
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.config import settings
from app.rag_engine import rag_engine

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production Retrieval-Augmented Generation Chatbot with ChromaDB Vector Database"
)

# Request schemas
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 4

# Mount Static Files
static_dir = os.path.join(settings.BASE_DIR, "app", "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "RAG Engine Active. Web UI loading..."})


@app.get("/api/status")
async def get_system_status():
    docs = rag_engine.vector_store.list_documents()
    total_chunks = sum(d["chunks"] for d in docs)
    return {
        "status": "online",
        "vector_store": "ChromaDB Persistent Store",
        "total_documents": len(docs),
        "total_indexed_chunks": total_chunks,
        "default_model": settings.DEFAULT_MODEL
    }


@app.get("/api/documents")
async def list_documents():
    docs = rag_engine.vector_store.list_documents()
    return {"documents": docs}


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(600),
    overlap: int = Form(100)
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Invalid file uploaded")
    
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        result = rag_engine.process_and_index_file(
            file_path=file_path,
            filename=file.filename,
            chunk_size=chunk_size,
            overlap=overlap
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {str(e)}")


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    try:
        rag_engine.delete_document(filename)
        return {"status": "success", "message": f"Document {filename} removed from vector store"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query")
async def query_rag(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        response = rag_engine.synthesize_answer(
            query=request.query,
            top_k=request.top_k or settings.DEFAULT_TOP_K
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
