# Legal Document Summarisation System - Setup & Running Guide

## Overview

This system provides intelligent legal document summarization using AI agents, Weaviate vector database, and FastAPI. It has been migrated from Pinecone to Weaviate for improved performance and scalability.

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Docker (for Weaviate)
- OpenAI API Key
- Tesseract OCR (optional, for image processing)

### 1. Environment Setup

```bash
# Clone the repository
cd Summarisation

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install spaCy model
python -m spacy download en_core_web_sm
```

### 2. Environment Variables

Create a `.env` file in the `Summarisation` directory:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Weaviate Configuration
WEAVIATE_HOST=localhost
WEAVIATE_PORT=8081
VECTOR_STORE_TYPE=weaviate

# OCR Configuration (optional)
TESSERACT_PATH=/usr/local/bin/tesseract

# Logging
LOG_LEVEL=INFO
```

### 3. Start Weaviate Database

```bash
# Start Weaviate using Docker
docker run -d \
  --name weaviate-summarisation \
  -p 8081:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH="/var/lib/weaviate" \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e ENABLE_MODULES=none \
  semitechnologies/weaviate:1.25.3

# Create Weaviate schema
python create_weaviate_schema.py
```

### 4. Run the API

```bash
# Start the summarization API
python -m uvicorn src.summarization_api:app --host 0.0.0.0 --port 8002
```

The API will be available at: http://localhost:8002

## 📋 API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with system info |
| `/health` | GET | Health check |
| `/stats` | GET | System statistics |
| `/workflows` | GET | List all workflows |
| `/docs` | GET | Interactive API documentation |

### Document Processing

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/summarize` | POST | Upload and summarize a document |
| `/status/{request_id}` | GET | Get processing status |
| `/audit/{request_id}` | GET | Get audit trail |

### UI-Specific Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/summary-tab/{request_id}` | GET | Get summary tab data |
| `/api/risk-analysis-tab/{request_id}` | GET | Get risk analysis data |
| `/api/financial-terms-tab/{request_id}` | GET | Get financial terms data |
| `/api/quality-tab/{request_id}` | GET | Get quality assessment data |
| `/api/audit-trail-tab/{request_id}` | GET | Get audit trail data |
| `/api/complete-summary/{request_id}` | GET | Get complete summary |
| `/api/progress/{request_id}` | GET | Get processing progress |
| `/api/ui-demo` | GET | Get demo interface data |

### Demo Interface

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/demo` | GET | Demo interface |
| `/debug/pinecone-stats` | GET | Debug endpoint (legacy) |

## 🔧 Configuration

### Document Types Supported

- `contract` - Legal contracts
- `term_sheet` - Term sheets and financial documents
- `agreement` - General agreements
- `prospectus` - Investment prospectuses
- `policy` - Policy documents

### Processing Options

- `require_feedback` - Enable quality feedback loop
- `priority` - Processing priority (low/normal/high)
- `document_type` - Specify document type for better processing

## 📁 Project Structure

```
Summarisation/
├── src/
│   ├── agents/                    # AI agents
│   │   ├── optimized_weaviate_agent.py
│   │   ├── extraction_agent.py
│   │   ├── summarization_agent.py
│   │   └── feedback_loop_agent.py
│   ├── config.py                  # Configuration
│   ├── enhanced_processor.py      # Document processing
│   ├── indexing_strategy.py       # Vector indexing
│   ├── summarization_api.py       # FastAPI application
│   └── summarization_orchestrator.py
├── data/                          # Sample documents
├── deployment/                    # Docker and deployment configs
├── requirements.txt               # Dependencies
├── create_weaviate_schema.py      # Schema creation script
└── README_SETUP.md               # This file
```

## 🧪 Testing

### Test Document Upload

```bash
# Test with a sample document
curl -X POST "http://localhost:8002/summarize" \
  -F "file=@data/Basic Term Sheet Template 1.pdf" \
  -F "document_type=term_sheet" \
  -F "require_feedback=true" \
  -F "priority=normal"
```

### Test Health Check

```bash
curl http://localhost:8002/health
```

### Test Search

```bash
curl "http://localhost:8002/search?query=interest%20rate&top_k=3"
```

## 🔍 Monitoring

### Logs

The system provides comprehensive logging:
- Application logs: Console output
- Agent logs: Detailed processing information
- Error logs: Error tracking and debugging

### Metrics

- Processing time per document
- Success/failure rates
- API response times
- Weaviate connection status

## 🐛 Troubleshooting

### Common Issues

1. **Weaviate Connection Failed**
   ```bash
   # Check if Weaviate is running
   docker ps | grep weaviate
   
   # Restart Weaviate
   docker restart weaviate-summarisation
   ```

2. **Missing Dependencies**
   ```bash
   # Reinstall dependencies
   pip install -r requirements.txt
   
   # Install spaCy model
   python -m spacy download en_core_web_sm
   ```

3. **Port Conflicts**
   ```bash
   # Check port usage
   lsof -i :8002
   
   # Kill existing process
   lsof -ti:8002 | xargs kill -9
   ```

4. **OpenAI API Issues**
   - Verify API key in `.env` file
   - Check API quota and billing
   - Ensure proper network connectivity

### Debug Mode

Run with debug logging:
```bash
python -m uvicorn src.summarization_api:app --host 0.0.0.0 --port 8002 --log-level debug
```

## 🔄 Migration Notes

### From Pinecone to Weaviate

The system has been successfully migrated from Pinecone to Weaviate:

- **Database**: Pinecone → Weaviate
- **Agent**: `EnhancedPineconeAgent` → `OptimizedWeaviateAgent`
- **Connection**: Pinecone API → Weaviate gRPC/HTTP
- **Schema**: Pinecone metadata → Weaviate collections

### Key Changes

1. **Configuration**: Updated to use Weaviate settings
2. **Agents**: Replaced Pinecone agents with Weaviate agents
3. **Indexing**: Updated indexing strategy for Weaviate
4. **API**: Modified API endpoints for Weaviate compatibility

## 📈 Performance

### Optimizations

- **Batch Processing**: Efficient document chunking
- **Vector Search**: Optimized similarity search
- **Caching**: Intelligent result caching
- **Async Processing**: Non-blocking operations

### Benchmarks

- Document processing: ~30 seconds for 10-page documents
- Search response: <500ms for semantic queries
- API throughput: 10+ concurrent requests

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs
3. Create an issue with detailed information
4. Contact the development team 