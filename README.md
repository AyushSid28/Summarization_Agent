# Legal Document Summarization System

This system provides automated summarization of legal documents using AI technologies. It includes a web API, a demonstration interface, and comprehensive monitoring capabilities.

## Project Structure

The project has been organized into a clean, modular structure:

```
├── data/                     # Sample legal documents for testing
├── deployment/               # Deployment configurations
│   ├── docker/               # Docker deployment files
│   ├── kubernetes/           # Kubernetes deployment files
│   └── monitoring/           # Monitoring configuration
├── docs/                     # Documentation files
├── req/                     # Python dependency files
├── src/                      # Source code
│   ├── agents/               # AI agent implementations
│   └── ...                   # Other source modules
└── static/                   # Static web assets
```

## Features

- **Document Processing**: Extract and process text from PDF and text documents
- **AI Summarization**: Generate concise summaries of legal documents
- **Web API**: RESTful API for document submission and retrieval
- **Web Interface**: User-friendly demo interface
- **Monitoring**: Comprehensive metrics and monitoring with Prometheus and Grafana

## Deployment Options

### Docker

For Docker deployment instructions, see [Docker README](deployment/docker/README.md).

### Kubernetes

For Kubernetes deployment instructions, see [Kubernetes README](deployment/kubernetes/README.md).

## Monitoring

The system includes monitoring with Prometheus, Grafana, and OpenTelemetry. For more information, see [Monitoring README](deployment/monitoring/README.md).

## Development

### Prerequisites

- Python 3.9+
- Required API keys (OpenAI, Pinecone, Azure Storage)

### Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file with your API keys
4. Run the application: `python src/run_summarization_api.py`


## License

[Specify your license here]

