import os

class Settings:
    PROJECT_NAME: str = "RAG Autonomous Intelligence Engine"
    VERSION: str = "1.0.0"
    
    # Storage Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CHROMA_DB_DIR: str = os.path.join(BASE_DIR, "chroma_db")
    UPLOAD_DIR: str = os.path.join(BASE_DIR, "uploaded_docs")
    
    # Chunking & RAG Hyperparameters
    DEFAULT_CHUNK_SIZE: int = 600
    DEFAULT_CHUNK_OVERLAP: int = 100
    DEFAULT_TOP_K: int = 4
    SIMILARITY_THRESHOLD: float = 0.25  # Distance threshold
    
    # LLM Settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    DEFAULT_MODEL: str = "gemini-2.5-flash"

settings = Settings()

# Ensure required directories exist
os.makedirs(settings.CHROMA_DB_DIR, exist_ok=True)
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
