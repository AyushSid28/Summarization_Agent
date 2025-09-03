#!/usr/bin/env python3
"""
Update .env file with correct configuration
"""

env_content = """# Legal Document Processing System Configuration
# Azure Storage Configuration

# API Keys
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
PINECONE_API_KEY=pcsk_79HZGt_F8Na2QwagjJgvBz6hV9nZ8YaCqHWfPewHMYXN7YET6KNRuLjxDCQsyZZwd5dgHx
PINECONE_ENVIRONMENT=us-east-1-aws
PINECONE_INDEX_NAME=legal-semantic-search

# Embedding Configuration
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=384

# Vector Store Configuration
VECTOR_STORE_TYPE=pinecone

# OpenAI Configuration
OPENAI_MODEL=gpt-4-turbo-preview

# Document Processing Settings
MAX_FILE_SIZE=52428800
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Tesseract Path
TESSERACT_PATH=/usr/local/bin/tesseract

# AWS S3 Configuration
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1
S3_BUCKET_NAME=your_bucket_name
"""

with open('.env', 'w') as f:
    f.write(env_content)

print("✅ Updated .env file with correct configuration") 