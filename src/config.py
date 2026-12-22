import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM Settings
    GEMINI_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    LLM_PROVIDER: str = "gemini"  # "gemini" or "openai"
    GEMINI_MODEL: str = "gemini-1.5-flash"
    OPENAI_MODEL: str = "gpt-4o-mini"
    
    # Vector Database Settings
    QDRANT_MODE: str = "local"  # "local" or "server"
    QDRANT_LOCAL_PATH: str = "storage/qdrant"
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_NAME: str = "rag_documents"
    
    # Retrieval Settings
    RETRIEVAL_LIMIT: int = 5
    ENABLE_RERANKING: bool = True
    RERANKING_MODEL: str = "ms-marco-MiniLM-L-12-v2"
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    STORAGE_DIR: Path = BASE_DIR / "storage"
    
    # Allow loading from a .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate settings
settings = Settings()

# Ensure critical directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

if settings.QDRANT_MODE == "local":
    # Make sure local Qdrant directory exists
    qdrant_path = settings.BASE_DIR / settings.QDRANT_LOCAL_PATH
    qdrant_path.mkdir(parents=True, exist_ok=True)
