# Weaviate Setup & Configuration Guide

## Overview

This guide covers the setup, configuration, and management of Weaviate vector database for the Legal Document Summarisation System. Weaviate has replaced Pinecone as the primary vector database for improved performance and scalability.

## 🚀 Quick Setup

### Prerequisites

- Docker and Docker Compose
- Python 3.12+
- Weaviate Client library

### 1. Start Weaviate with Docker

```bash
# Start Weaviate container
docker run -d \
  --name weaviate-summarisation \
  -p 8081:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH="/var/lib/weaviate" \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e ENABLE_MODULES=none \
  semitechnologies/weaviate:1.25.3
```

### 2. Verify Weaviate is Running

```bash
# Check container status
docker ps | grep weaviate

# Test connection
curl http://localhost:8081/v1/schema

# Check health
curl http://localhost:8081/v1/.well-known/ready
```

### 3. Create Schema

```bash
# Run schema creation script
python create_weaviate_schema.py
```

## 📊 Weaviate Collections

The system uses the following collections for different types of data:

### 1. LegalSemanticSearch
**Purpose**: Main semantic search collection for document chunks
```json
{
  "class": "LegalSemanticSearch",
  "properties": [
    {"name": "content", "dataType": ["text"]},
    {"name": "metadata", "dataType": ["object"]},
    {"name": "document_type", "dataType": ["text"]},
    {"name": "chunk_id", "dataType": ["text"]},
    {"name": "parent_doc", "dataType": ["text"]},
    {"name": "embedding_vector", "dataType": ["vector"]}
  ],
  "vectorizer": "none"
}
```

### 2. LegalEntitiesIndex
**Purpose**: Entity extraction and search
```json
{
  "class": "LegalEntitiesIndex",
  "properties": [
    {"name": "entity_name", "dataType": ["text"]},
    {"name": "entity_type", "dataType": ["text"]},
    {"name": "confidence", "dataType": ["number"]},
    {"name": "source_document", "dataType": ["text"]},
    {"name": "embedding_vector", "dataType": ["vector"]}
  ],
  "vectorizer": "none"
}
```

### 3. LegalCitationsIndex
**Purpose**: Legal citations and references
```json
{
  "class": "LegalCitationsIndex",
  "properties": [
    {"name": "citation_text", "dataType": ["text"]},
    {"name": "citation_type", "dataType": ["text"]},
    {"name": "source_document", "dataType": ["text"]},
    {"name": "embedding_vector", "dataType": ["vector"]}
  ],
  "vectorizer": "none"
}
```

### 4. LegalSectionsIndex
**Purpose**: Document section organization
```json
{
  "class": "LegalSectionsIndex",
  "properties": [
    {"name": "section_title", "dataType": ["text"]},
    {"name": "section_content", "dataType": ["text"]},
    {"name": "section_type", "dataType": ["text"]},
    {"name": "source_document", "dataType": ["text"]},
    {"name": "embedding_vector", "dataType": ["vector"]}
  ],
  "vectorizer": "none"
}
```

### 5. LegalTemporalIndex
**Purpose**: Temporal relevance and date-based search
```json
{
  "class": "LegalTemporalIndex",
  "properties": [
    {"name": "temporal_content", "dataType": ["text"]},
    {"name": "date_reference", "dataType": ["date"]},
    {"name": "temporal_type", "dataType": ["text"]},
    {"name": "source_document", "dataType": ["text"]},
    {"name": "embedding_vector", "dataType": ["vector"]}
  ],
  "vectorizer": "none"
}
```

## ⚙️ Configuration

### Environment Variables

```env
# Weaviate Configuration
WEAVIATE_HOST=localhost
WEAVIATE_PORT=8081
VECTOR_STORE_TYPE=weaviate

# Connection Settings
WEAVIATE_TIMEOUT_INIT=30
WEAVIATE_TIMEOUT_QUERY=10
WEAVIATE_TIMEOUT_INSERT=30
```

### Python Client Configuration

```python
import weaviate
from weaviate import WeaviateClient

# Connect to Weaviate
client = weaviate.connect_to_local(
    host="localhost",
    port=8081,
    additional_config=weaviate.init.AdditionalConfig(
        timeout=(30, 10, 30)  # (init, query, insert)
    )
)
```

## 🔍 Data Operations

### Inserting Data

```python
# Insert document chunks
data_object = {
    "content": "document content",
    "metadata": {"filename": "doc.pdf", "page": 1},
    "document_type": "contract",
    "chunk_id": "unique_id",
    "parent_doc": "parent_document_id"
}

# Insert with vector
client.collections.get("LegalSemanticSearch").data.insert(
    data_object,
    vector=embedding_vector
)
```

### Searching Data

```python
# Semantic search
response = client.collections.get("LegalSemanticSearch").query.near_vector(
    query_vector=query_embedding,
    limit=5,
    return_properties=["content", "metadata", "document_type"]
)
```

### Filtering

```python
# Filter by document type
response = client.collections.get("LegalSemanticSearch").query.near_vector(
    query_vector=query_embedding,
    limit=5,
    where=weaviate.classes.query.Filter.by_property("document_type").equal("contract"),
    return_properties=["content", "metadata"]
)
```

## 📈 Performance Optimization

### Index Configuration

```python
# Configure vector index
client.collections.create(
    name="LegalSemanticSearch",
    properties=properties,
    vectorizer_config=weaviate.classes.config.Configure.Vectorizer.none(),
    vector_index_config=weaviate.classes.config.Configure.VectorIndex.hnsw(
        distance_metric="cosine",
        ef_construction=128,
        max_connections=64
    )
)
```

### Batch Operations

```python
# Batch insert for better performance
with client.batch as batch:
    for chunk in document_chunks:
        batch.add_object(
            collection="LegalSemanticSearch",
            data_object=chunk,
            vector=chunk_embedding
        )
```

## 🔧 Management Commands

### Schema Management

```bash
# List all collections
curl http://localhost:8081/v1/schema

# Get specific collection
curl http://localhost:8081/v1/schema/LegalSemanticSearch

# Delete collection
curl -X DELETE http://localhost:8081/v1/schema/LegalSemanticSearch
```

### Data Management

```bash
# Get collection statistics
curl http://localhost:8081/v1/objects?class=LegalSemanticSearch&limit=0

# Backup data
docker exec weaviate-summarisation tar -czf /tmp/backup.tar.gz /var/lib/weaviate

# Restore data
docker exec -i weaviate-summarisation tar -xzf - < backup.tar.gz
```

### Monitoring

```bash
# Check Weaviate logs
docker logs weaviate-summarisation

# Monitor resource usage
docker stats weaviate-summarisation

# Check disk usage
docker exec weaviate-summarisation df -h
```

## 🐛 Troubleshooting

### Common Issues

1. **Connection Refused**
   ```bash
   # Check if container is running
   docker ps | grep weaviate
   
   # Check port binding
   docker port weaviate-summarisation
   
   # Restart container
   docker restart weaviate-summarisation
   ```

2. **Schema Creation Failed**
   ```bash
   # Check Weaviate readiness
   curl http://localhost:8081/v1/.well-known/ready
   
   # Check existing schema
   curl http://localhost:8081/v1/schema
   
   # Delete and recreate schema
   python create_weaviate_schema.py --force
   ```

3. **Performance Issues**
   ```bash
   # Check resource usage
   docker stats weaviate-summarisation
   
   # Increase memory limit
   docker run -d --memory=4g --name weaviate-summarisation ...
   ```

4. **Data Loss**
   ```bash
   # Check persistence volume
   docker exec weaviate-summarisation ls -la /var/lib/weaviate
   
   # Restore from backup
   docker exec -i weaviate-summarisation tar -xzf - < backup.tar.gz
   ```

### Debug Mode

```bash
# Run with debug logging
docker run -d \
  --name weaviate-summarisation \
  -p 8081:8080 \
  -e LOG_LEVEL=debug \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH="/var/lib/weaviate" \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e ENABLE_MODULES=none \
  semitechnologies/weaviate:1.25.3
```

## 🔄 Migration from Pinecone

### Key Differences

| Feature | Pinecone | Weaviate |
|---------|----------|----------|
| **Connection** | REST API | gRPC/HTTP |
| **Schema** | Metadata fields | Structured collections |
| **Search** | Vector similarity | Vector + filters |
| **Deployment** | Cloud service | Self-hosted |
| **Cost** | Pay-per-use | Fixed infrastructure |

### Migration Benefits

1. **Performance**: Faster local queries
2. **Cost**: No per-query charges
3. **Control**: Full data ownership
4. **Flexibility**: Custom schema design
5. **Integration**: Better Python client

### Migration Process

1. **Data Export**: Export data from Pinecone
2. **Schema Creation**: Create Weaviate collections
3. **Data Import**: Import data to Weaviate
4. **Code Update**: Update agent code
5. **Testing**: Verify functionality
6. **Deployment**: Deploy updated system

## 📊 Monitoring & Metrics

### Health Checks

```python
# Check Weaviate health
def check_weaviate_health():
    try:
        response = requests.get("http://localhost:8081/v1/.well-known/ready")
        return response.status_code == 200
    except:
        return False
```

### Performance Metrics

- **Query Response Time**: <500ms for semantic search
- **Insert Throughput**: 1000+ objects/second
- **Memory Usage**: <2GB for typical workloads
- **Disk Usage**: Monitor `/var/lib/weaviate`

### Log Analysis

```bash
# Monitor real-time logs
docker logs -f weaviate-summarisation

# Search for errors
docker logs weaviate-summarisation | grep ERROR

# Monitor query patterns
docker logs weaviate-summarisation | grep "query"
```

## 🔒 Security

### Authentication

```bash
# Enable authentication (optional)
docker run -d \
  --name weaviate-summarisation \
  -p 8081:8080 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=false \
  -e AUTHENTICATION_APIKEY_ENABLED=true \
  -e AUTHENTICATION_APIKEY_ALLOWED_KEYS=your-api-key \
  semitechnologies/weaviate:1.25.3
```

### Network Security

```bash
# Restrict network access
docker run -d \
  --name weaviate-summarisation \
  --network host \
  --add-host=host.docker.internal:host-gateway \
  semitechnologies/weaviate:1.25.3
```

## 📚 Additional Resources

- [Weaviate Documentation](https://weaviate.io/developers/weaviate)
- [Python Client Guide](https://weaviate.io/developers/weaviate/client-libraries/python)
- [Schema Configuration](https://weaviate.io/developers/weaviate/configuration/schema-configuration)
- [Performance Tuning](https://weaviate.io/developers/weaviate/performance)

## 🤝 Support

For Weaviate-specific issues:
1. Check the troubleshooting section
2. Review Weaviate logs
3. Consult Weaviate documentation
4. Create an issue with detailed information 