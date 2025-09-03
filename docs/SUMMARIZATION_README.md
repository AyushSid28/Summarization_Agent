# Legal Document Summarization System

A comprehensive AI-powered legal document summarization system with agent orchestration, quality feedback loops, and a modern web interface.

## 🚀 Features

### Core Capabilities
- **Document Processing**: PDF text extraction and classification
- **Agent Orchestration**: Multi-agent workflow with specialized roles
- **Intelligent Summarization**: Context-aware summaries using vector DB and OpenAI
- **Quality Feedback**: Automated quality assessment and improvement loops
- **Risk Analysis**: Automated identification and assessment of legal risks
- **Financial Term Extraction**: Detection and analysis of financial terms
- **Web Interface**: Modern, responsive UI for document upload and results

### Agent System Architecture
1. **Extraction Agent**: Document processing and entity extraction
2. **Summarization Agent**: Context-aware summary generation
3. **Feedback Agent**: Quality assessment and improvement recommendations

### Document Types Supported
- Term Sheets
- Contracts
- Credit Agreements
- Court Filings
- Merger Agreements
- General Legal Documents

## 📋 Prerequisites

### Environment Variables
Create a `.env` file with:
```bash
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
AZURE_STORAGE_CONNECTION_STRING=your_azure_connection_string
```

### System Requirements
- Python 3.8+
- Existing Pinecone indices (from previous setup)
- Azure Blob Storage access
- OpenAI API access

## 🛠️ Installation

### 1. Install Dependencies
```bash
pip install -r requirements_summarization.txt
```

### 2. Verify Environment
```bash
python run_summarization_api.py
```

## 🚀 Usage

### Starting the API Server
```bash
python run_summarization_api.py
```

The server will start on `http://localhost:8001`

### Available Endpoints

#### Web Interface
- **Demo UI**: `http://localhost:8001/demo`
- **API Docs**: `http://localhost:8001/docs`

#### REST API Endpoints

**POST /summarize**
Upload and summarize a PDF document
```bash
curl -X POST "http://localhost:8001/summarize" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.pdf" \
  -F "document_type=term_sheet" \
  -F "require_feedback=true"
```

**GET /status/{request_id}**
Check workflow status
```bash
curl "http://localhost:8001/status/abc123"
```

**GET /summary/{request_id}**
Retrieve completed summary
```bash
curl "http://localhost:8001/summary/abc123"
```

**GET /workflows**
List active workflows
```bash
curl "http://localhost:8001/workflows"
```

**GET /stats**
Get orchestrator statistics
```bash
curl "http://localhost:8001/stats"
```

## 📊 API Response Format

### Summary Response
```json
{
  "request_id": "abc123",
  "status": "completed",
  "document_title": "Sample Term Sheet.pdf",
  "document_type": "term_sheet",
  "executive_summary": "This term sheet outlines...",
  "key_clauses": [
    {
      "title": "Valuation",
      "content": "Pre-money valuation of $10M...",
      "confidence_score": 0.95,
      "supporting_quotes": ["The pre-money valuation..."],
      "risk_level": "MEDIUM"
    }
  ],
  "risk_analysis": [
    {
      "title": "Liquidation Risk",
      "content": "Preference structure may...",
      "risk_level": "HIGH"
    }
  ],
  "financial_terms": [
    {
      "title": "Investment Amount",
      "content": "$2M Series A investment"
    }
  ],
  "recommendations": [
    "Review liquidation preferences",
    "Negotiate board composition"
  ],
  "confidence_score": 0.87,
  "processing_time": 15.3,
  "context_sources": ["doc1", "doc2"],
  "feedback_report": {
    "overall_quality": 0.92,
    "quality_improvement": {
      "quality_enhanced": true
    }
  }
}
```

## 🏗️ System Architecture

### Workflow Overview
```
1. PDF Upload → 2. Text Extraction → 3. Document Classification
                                              ↓
6. Quality Review ← 5. Summary Generation ← 4. Context Retrieval
                                              ↓
7. Response Return ← 8. Feedback Loop → 9. Improvement (if needed)
```

### Agent Interaction Flow
```
User Request
    ↓
Orchestrator
    ↓
Extraction Agent (Document Processing)
    ↓
Summarization Agent (Context + OpenAI)
    ↓
Feedback Agent (Quality Assessment)
    ↓
Final Result
```

### Vector Database Integration
- **Semantic Search**: Primary content similarity
- **Entity Index**: Legal entity references
- **Citations Index**: Legal precedents and references
- **Sections Index**: Document structure analysis
- **Temporal Index**: Time-based legal concepts

## ⚙️ Configuration Options

### Summarization Request Parameters
- `document_type`: Optional type hint for better processing
- `priority`: Processing priority (low, normal, high)
- `require_feedback`: Enable/disable quality feedback loop
- `include_context`: Use vector DB context (recommended)

### Quality Feedback Dimensions
- **Completeness**: Coverage of important aspects
- **Accuracy**: Correctness of extracted information
- **Clarity**: Readability and structure
- **Relevance**: Focus on important legal points
- **Risk Assessment**: Quality of risk identification
- **Actionability**: Usefulness of recommendations

## 🔧 Development

### Adding New Document Types
1. Update `strategy_mapping` in `LegalSummarizationAgent`
2. Add type-specific prompts in `_create_system_prompt`
3. Update web interface dropdown options

### Customizing Summary Sections
Modify the `DocumentSummary` dataclass and corresponding parsing methods in `summarization_agent.py`

### Extending Quality Dimensions
Add new dimensions to `QualityDimension` enum in `feedback_agent.py`

## 📈 Monitoring

### Health Check
```bash
curl "http://localhost:8001/health"
```

### Statistics
Monitor system performance:
- Success rate
- Average processing time
- Confidence scores
- Agent status

### Logging
Comprehensive logging at multiple levels:
- Request/response tracking
- Agent processing steps
- Error handling and recovery
- Performance metrics

## 🛡️ Error Handling

### Common Issues and Solutions

**Import Errors**
```bash
# Install missing dependencies
pip install -r requirements_summarization.txt
```

**Environment Variable Missing**
```bash
# Check .env file exists and contains required keys
cat .env
```

**Vector DB Connection Issues**
```bash
# Verify Pinecone indices exist
python -c "from pinecone import Pinecone; pc = Pinecone(); print(pc.list_indexes())"
```

**OpenAI API Issues**
```bash
# Test API key
python -c "from openai import OpenAI; client = OpenAI(); print('API OK')"
```

## 📝 Example Usage Scripts

### Python Client Example
```python
import requests

# Upload and summarize document
with open('contract.pdf', 'rb') as f:
    response = requests.post(
        'http://localhost:8001/summarize',
        files={'file': f},
        params={
            'document_type': 'contract',
            'require_feedback': True
        }
    )

result = response.json()
print(f"Summary: {result['executive_summary']}")
print(f"Confidence: {result['confidence_score']:.2f}")
```

### JavaScript/Web Example
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('/summarize?require_feedback=true', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(result => {
    console.log('Summary:', result.executive_summary);
    console.log('Risk Analysis:', result.risk_analysis);
});
```

## 🤝 Integration

### Webhook Support
The system can be extended to support webhooks for async processing notifications.

### Database Integration
Results can be stored in any database by extending the orchestrator.

### Custom Authentication
Add authentication middleware to secure the API endpoints.

## 📚 Advanced Features

### Batch Processing
Process multiple documents by calling the API endpoint multiple times or extend for batch support.

### Custom Templates
Modify summary templates based on document types or client requirements.

### Multi-language Support
Extend with language detection and translation capabilities.

### Compliance Reporting
Generate compliance reports based on extracted terms and risks.

## 🔗 Related Systems

This summarization system integrates with:
- **Azure Enhanced Processor**: Document ingestion and storage
- **Pinecone Vector Store**: Context retrieval and similarity search
- **OpenAI GPT-4**: Advanced language understanding and generation

## 📞 Support

For issues or questions:
1. Check the logs for detailed error messages
2. Verify environment variables and dependencies
3. Test individual components (agents, vector DB, OpenAI)
4. Review the API documentation at `/docs`

The system provides comprehensive logging and error messages to help diagnose and resolve issues quickly. 

## 🔧 Additional Setup

### Create Weaviate Schema
```bash
python create_weaviate_schema.py
``` 