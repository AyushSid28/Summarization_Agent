#!/usr/bin/env python3
"""
Setup script for LangGraph Legal Document Processing System
Creates .env file with all necessary environment variables
"""

import os
import secrets
import platform
from pathlib import Path

def generate_secret_key(length=32):
    """Generate a secure random key"""
    return secrets.token_urlsafe(length)

def get_tesseract_path():
    """Get the default Tesseract path based on OS"""
    system = platform.system().lower()
    if system == "darwin":  # macOS
        return "/usr/local/bin/tesseract"
    elif system == "linux":
        return "/usr/bin/tesseract"
    elif system == "windows":
        return "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
    else:
        return "/usr/local/bin/tesseract"

def create_env_file():
    """Create .env file with all necessary environment variables"""
    
    env_content = f"""# =============================================================================
# LangGraph Legal Document Processing System - Environment Configuration
# =============================================================================

# Azure Storage Configuration
# Get these from your Azure Storage Account
AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=your_storage_account;AccountKey=your_account_key;EndpointSuffix=core.windows.net
AZURE_STORAGE_CONTAINER=legal-documents

# OpenAI Configuration
# Get your API key from https://platform.openai.com/api-keys
OPENAI_API_KEY=sk-your-openai-api-key-here
OPENAI_MODEL=gpt-4-turbo-preview

# Vector Store Configuration
VECTOR_STORE_TYPE=pinecone
PINECONE_API_KEY=your-pinecone-api-key-here
PINECONE_ENVIRONMENT=us-east-1-aws
# Multi-index strategy uses 5 specialized indices, this is the primary semantic index
PINECONE_INDEX_NAME=legal-semantic-search

# Legacy Qdrant Configuration (for backward compatibility)
VECTOR_STORE_URL=http://localhost:6333
VECTOR_STORE_COLLECTION=legal_documents

# Embedding Configuration
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_BATCH_SIZE=100
EMBEDDING_DIMENSIONS=1536

# Document Processing Configuration
MAX_FILE_SIZE=52428800  # 50MB in bytes
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MIN_CHUNK_SIZE=100
MIN_EXTRACTION_CONFIDENCE=0.85

# System Paths
TESSERACT_PATH={get_tesseract_path()}

# Performance Configuration
MAX_RETRIES=3
RETRY_DELAY=1
MAX_CONCURRENT_DOCUMENTS=10
BATCH_SIZE=5

# Monitoring Configuration
ENABLE_TRACING=true
ENABLE_METRICS=true
PROMETHEUS_PORT=9090

# LangGraph Configuration
AGENT_TIMEOUT=300
CHECKPOINT_INTERVAL=60

# Human-in-the-Loop Configuration
ENABLE_HUMAN_REVIEW=true
CONFIDENCE_THRESHOLD_FOR_REVIEW=0.95

# Legal Compliance Configuration
RETENTION_PERIOD_DAYS=365
ENABLE_AUDIT_TRAIL=true
COMPLIANCE_LEVEL=strict
ENABLE_CHECKSUM_VALIDATION=true
ENABLE_SCHEMA_VALIDATION=true

# Circuit Breaker Configuration
CIRCUIT_BREAKER_THRESHOLD=5
CIRCUIT_BREAKER_TIMEOUT=60

# Logging Configuration
LOG_LEVEL=INFO
LOG_FORMAT=%(asctime)s - %(name)s - %(levelname)s - %(message)s

# =============================================================================
# Optional: Additional Service Configurations
# =============================================================================

# Redis Configuration (for caching and inter-agent communication)
REDIS_URL=redis://localhost:6379
REDIS_PASSWORD=
REDIS_DB=0

# Jaeger Tracing Configuration
JAEGER_AGENT_HOST=localhost
JAEGER_AGENT_PORT=14268
JAEGER_SERVICE_NAME=legal-document-pipeline

# Database Configuration (if using additional databases)
DATABASE_URL=postgresql://user:password@localhost:5432/legal_docs
DATABASE_POOL_SIZE=10

# Security Configuration
SECRET_KEY={generate_secret_key()}
JWT_SECRET={generate_secret_key()}
ENCRYPTION_KEY={generate_secret_key()}

# API Configuration (if exposing REST API)
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# AWS S3 Configuration
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET_NAME=your_bucket_name

# =============================================================================
# Development/Testing Configuration
# =============================================================================

# Environment
ENVIRONMENT=development  # development, staging, production

# Debug Settings
DEBUG=false
VERBOSE_LOGGING=false

# Test Configuration
TEST_AZURE_STORAGE_CONNECTION_STRING=UseDevelopmentStorage=true
TEST_VECTOR_STORE_URL=http://localhost:6333
TEST_OPENAI_API_KEY=sk-test-key
"""

    # Write to .env file
    env_file = Path(".env")
    with open(env_file, "w") as f:
        f.write(env_content)
    
    print(f"✅ Created .env file at {env_file.absolute()}")
    return env_file

def print_setup_instructions():
    """Print setup instructions"""
    print("""
🚀 LangGraph Legal Document Processing System Setup
==================================================

Your .env file has been created with default values. Please update the following:

📋 REQUIRED CONFIGURATION:
1. AZURE_STORAGE_CONNECTION_STRING - Get from Azure Portal
2. OPENAI_API_KEY - Get from OpenAI Platform

🔧 AZURE STORAGE SETUP:
1. Go to Azure Portal (https://portal.azure.com)
2. Create a Storage Account or use existing one
3. Go to Storage Account > Access Keys
4. Copy the connection string
5. Replace the value in .env file

🤖 OPENAI SETUP:
1. Go to OpenAI Platform (https://platform.openai.com)
2. Navigate to API Keys section
3. Create a new API key
4. Replace the value in .env file

🔍 TESSERACT SETUP:
""")
    
    system = platform.system().lower()
    if system == "darwin":
        print("   macOS: brew install tesseract")
    elif system == "linux":
        print("   Ubuntu/Debian: sudo apt-get install tesseract-ocr")
        print("   CentOS/RHEL: sudo yum install tesseract")
    elif system == "windows":
        print("   Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
    
    print(f"""
📊 VECTOR STORE SETUP:
   For local development:
   docker run -p 6333:6333 qdrant/qdrant

🚀 QUICK START:
1. Update AZURE_STORAGE_CONNECTION_STRING and OPENAI_API_KEY in .env
2. Install dependencies: pip install -r requirements.txt
3. Start services: docker-compose up -d
4. Run pipeline: python -m src.main

📖 For detailed setup instructions, see README.md
""")

def main():
    """Main setup function"""
    print("Setting up LangGraph Legal Document Processing System...")
    
    # Check if .env already exists
    if Path(".env").exists():
        response = input(".env file already exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Setup cancelled.")
            return
    
    # Create .env file
    env_file = create_env_file()
    
    # Print instructions
    print_setup_instructions()
    
    print(f"\n✨ Setup complete! Edit {env_file} with your actual credentials.")

if __name__ == "__main__":
    main() 