from typing import Dict, Any
from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    # OpenAI settings
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
    
    # Document processing settings
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    SUPPORTED_FORMATS: list = [".pdf", ".docx", ".json"]
    
    # Extraction settings
    MIN_EXTRACTION_CONFIDENCE: float = 0.85
    TESSERACT_PATH: str = os.getenv("TESSERACT_PATH", "/usr/local/bin/tesseract")
    
    # Chunking settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MIN_CHUNK_SIZE: int = 100
    
    # Retry settings
    MAX_RETRIES: int = 3
    RETRY_DELAY: int = 1  # seconds
    
    # Monitoring settings
    ENABLE_TRACING: bool = True
    ENABLE_METRICS: bool = True
    PROMETHEUS_PORT: int = 9090
    
    # LangGraph settings
    AGENT_TIMEOUT: int = 300  # seconds
    CHECKPOINT_INTERVAL: int = 60  # seconds
    
    # Vector store settings - Updated for Pinecone Multi-Index Strategy
    VECTOR_STORE_TYPE: str = os.getenv("VECTOR_STORE_TYPE", "pinecone")
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1-aws")
    # Note: Multi-index strategy uses 5 specialized indices instead of single index
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "legal-semantic-search")  # Primary semantic index
    # redis
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", 6379))
    
    # Weaviate settings
    WEAVIATE_HOST: str = os.getenv("WEAVIATE_HOST", "localhost")
    WEAVIATE_PORT: int = int(os.getenv("WEAVIATE_PORT", 8080))
    WEAVIATE_TIMEOUT_INIT: int = int(os.getenv("WEAVIATE_TIMEOUT_INIT", 10))
    WEAVIATE_TIMEOUT_QUERY: int = int(os.getenv("WEAVIATE_TIMEOUT_QUERY", 30))
    WEAVIATE_TIMEOUT_INSERT: int = int(os.getenv("WEAVIATE_TIMEOUT_INSERT", 60))
    
    # Legacy Qdrant settings (for backward compatibility)
    VECTOR_STORE_URL: str = os.getenv("VECTOR_STORE_URL", "http://localhost:6333")
    VECTOR_STORE_COLLECTION: str = "legal_documents"
    
    # Embedding settings
    EMBEDDING_MODEL: str = "text-embedding-3-small"  # 384 dimensions
    EMBEDDING_BATCH_SIZE: int = 100
    EMBEDDING_DIMENSIONS: int = 384  # Match Pinecone index dimensions
    
    # Validation settings
    ENABLE_CHECKSUM_VALIDATION: bool = True
    ENABLE_SCHEMA_VALIDATION: bool = True
    
    # Logging settings
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Performance settings
    MAX_CONCURRENT_DOCUMENTS: int = 10
    BATCH_SIZE: int = 5
    
    # Legal compliance settings
    RETENTION_PERIOD_DAYS: int = 365
    ENABLE_AUDIT_TRAIL: bool = True
    COMPLIANCE_LEVEL: str = "strict"
    
    # Human-in-the-loop settings
    ENABLE_HUMAN_REVIEW: bool = True
    CONFIDENCE_THRESHOLD_FOR_REVIEW: float = 0.95
    
    # Circuit breaker settings
    CIRCUIT_BREAKER_THRESHOLD: int = 5
    CIRCUIT_BREAKER_TIMEOUT: int = 60
    
    # AWS S3 settings
    AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    AWS_DEFAULT_REGION: str = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    S3_BUCKET_NAME: str = os.getenv("S3_BUCKET_NAME", "")
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "allow"  # Allow extra fields from environment

# Create global config instance
config = Settings()

# Validate required settings
def validate_config():
    required_settings = [
        "OPENAI_API_KEY"
    ]
    
    # Add Pinecone-specific validation
    if config.VECTOR_STORE_TYPE.lower() == "pinecone":
        required_settings.append("PINECONE_API_KEY")
    
    missing_settings = [
        setting for setting in required_settings
        if not getattr(config, setting)
    ]
    
    if missing_settings:
        raise ValueError(
            f"Missing required settings: {', '.join(missing_settings)}"
        )

# Validate config on import
validate_config() 