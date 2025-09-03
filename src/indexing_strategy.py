from typing import Dict, Any, List, Optional
from enum import Enum
from dataclasses import dataclass
import weaviate
import weaviate.classes as wvc
import json
from .config import config

class IndexType(Enum):
    """Different collection types for specialized retrieval"""
    SEMANTIC = "semantic"
    LEGAL_ENTITIES = "legal_entities"
    CITATIONS = "citations"
    SECTIONS = "sections"
    TEMPORAL = "temporal"

@dataclass
class IndexConfig:
    """Configuration for each collection type"""
    name: str
    dimension: int
    metric: str
    schema_properties: List[str]
    namespace_strategy: str
    valid_namespaces: List[str]

class LegalDocumentIndexingStrategy:
    """Indexing strategy for legal documents with Weaviate"""
    
    def __init__(self):
        self.index_configs = {
            IndexType.SEMANTIC: IndexConfig(
                name="LegalSemanticSearch",
                dimension=384,
                metric="cosine",
                schema_properties=[
                    "content", "document_type", "namespace", "chunk_id", 
                    "filename", "document_date", "filing_date", "effective_date",
                    "temporal_relevance", "section_type", "page_number"
                ],
                namespace_strategy="document_type",
                valid_namespaces=["contract", "term_sheet", "prospectus", "general"]
            ),
            IndexType.LEGAL_ENTITIES: IndexConfig(
                name="LegalEntitiesIndex",
                dimension=384,
                metric="cosine",
                schema_properties=[
                    "content", "document_type", "namespace", "chunk_id",
                    "legal_entities", "entity_types", "entity_confidence",
                    "filename", "document_date", "temporal_relevance"
                ],
                namespace_strategy="document_type",
                valid_namespaces=["contract", "term_sheet", "prospectus", "general"]
            ),
            IndexType.CITATIONS: IndexConfig(
                name="LegalCitationsIndex",
                dimension=384,
                metric="cosine",
                schema_properties=[
                    "content", "document_type", "namespace", "chunk_id",
                    "citations", "citation_type", "citation_confidence",
                    "filename", "document_date", "temporal_relevance"
                ],
                namespace_strategy="document_type",
                valid_namespaces=["contract", "term_sheet", "prospectus", "general"]
            ),
            IndexType.SECTIONS: IndexConfig(
                name="LegalSectionsIndex",
                dimension=384,
                metric="cosine",
                schema_properties=[
                    "content", "document_type", "namespace", "chunk_id",
                    "section_type", "section_title", "section_level",
                    "filename", "document_date", "temporal_relevance"
                ],
                namespace_strategy="section_type",
                valid_namespaces=["header", "clause", "definition", "schedule", "general"]
            ),
            IndexType.TEMPORAL: IndexConfig(
                name="LegalTemporalIndex",
                dimension=384,
                metric="cosine",
                schema_properties=[
                    "content", "document_type", "namespace", "chunk_id",
                    "document_date", "filing_date", "effective_date",
                    "temporal_relevance", "expiry_date", "amendment_date",
                    "filename", "section_type"
                ],
                namespace_strategy="temporal",
                valid_namespaces=["recent", "historical", "future", "general"]
            )
        }
    
    def create_optimized_metadata(self, chunk: Dict[str, Any], index_type: IndexType) -> Dict[str, Any]:
        """Create optimized metadata for specific index type"""
        base_metadata = chunk.get("metadata", {})
        
        if index_type == IndexType.SEMANTIC:
            return {
                "content": chunk.get("content", ""),
                "document_type": base_metadata.get("document_type", "general"),
                "namespace": base_metadata.get("namespace", "general"),
                "chunk_id": base_metadata.get("chunk_id", ""),
                "filename": base_metadata.get("filename", ""),
                "document_date": base_metadata.get("document_date"),
                "filing_date": base_metadata.get("filing_date"),
                "effective_date": base_metadata.get("effective_date"),
                "temporal_relevance": base_metadata.get("temporal_relevance", 0.5),
                "section_type": base_metadata.get("section_type", "general"),
                "page_number": base_metadata.get("page_number", 0)
            }
        
        elif index_type == IndexType.LEGAL_ENTITIES:
            return {
                "content": chunk.get("content", ""),
                "document_type": base_metadata.get("document_type", "general"),
                "namespace": base_metadata.get("namespace", "general"),
                "chunk_id": base_metadata.get("chunk_id", ""),
                "legal_entities": base_metadata.get("legal_entities", []),
                "entity_types": base_metadata.get("entity_types", []),
                "entity_confidence": base_metadata.get("entity_confidence", 0.0),
                "filename": base_metadata.get("filename", ""),
                "document_date": base_metadata.get("document_date"),
                "temporal_relevance": base_metadata.get("temporal_relevance", 0.5)
            }
        
        elif index_type == IndexType.CITATIONS:
            return {
                "content": chunk.get("content", ""),
                "document_type": base_metadata.get("document_type", "general"),
                "namespace": base_metadata.get("namespace", "general"),
                "chunk_id": base_metadata.get("chunk_id", ""),
                "citations": base_metadata.get("citations", []),
                "citation_type": base_metadata.get("citation_type", "general"),
                "citation_confidence": base_metadata.get("citation_confidence", 0.0),
                "filename": base_metadata.get("filename", ""),
                "document_date": base_metadata.get("document_date"),
                "temporal_relevance": base_metadata.get("temporal_relevance", 0.5)
            }
        
        elif index_type == IndexType.SECTIONS:
            return {
                "content": chunk.get("content", ""),
                "document_type": base_metadata.get("document_type", "general"),
                "namespace": base_metadata.get("namespace", "general"),
                "chunk_id": base_metadata.get("chunk_id", ""),
                "section_type": base_metadata.get("section_type", "general"),
                "section_title": base_metadata.get("section_title", ""),
                "section_level": base_metadata.get("section_level", 1),
                "filename": base_metadata.get("filename", ""),
                "document_date": base_metadata.get("document_date"),
                "temporal_relevance": base_metadata.get("temporal_relevance", 0.5)
            }
        
        elif index_type == IndexType.TEMPORAL:
            return {
                "content": chunk.get("content", ""),
                "document_type": base_metadata.get("document_type", "general"),
                "namespace": base_metadata.get("namespace", "general"),
                "chunk_id": base_metadata.get("chunk_id", ""),
                "document_date": base_metadata.get("document_date"),
                "filing_date": base_metadata.get("filing_date"),
                "effective_date": base_metadata.get("effective_date"),
                "temporal_relevance": base_metadata.get("temporal_relevance", 0.5),
                "expiry_date": base_metadata.get("expiry_date"),
                "amendment_date": base_metadata.get("amendment_date"),
                "filename": base_metadata.get("filename", ""),
                "section_type": base_metadata.get("section_type", "general")
            }
        
        return base_metadata
    
    def get_namespace_strategy(self, index_type: IndexType, metadata: Dict[str, Any]) -> str:
        """Get namespace strategy for specific index type"""
        config = self.index_configs.get(index_type)
        if not config:
            return "general"
        
        if config.namespace_strategy == "document_type":
            return metadata.get("document_type", "general")
        elif config.namespace_strategy == "section_type":
            return metadata.get("section_type", "general")
        elif config.namespace_strategy == "temporal":
            temporal_relevance = metadata.get("temporal_relevance", 0.5)
            if temporal_relevance > 0.8:
                return "recent"
            elif temporal_relevance < 0.3:
                return "historical"
            else:
                return "general"
        
        return "general"
    
    def get_optimized_retrieval_strategies(self, query_vector: List[float], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get optimized retrieval strategies based on query context"""
        strategies = []
        
        # Always include semantic search
        strategies.append({
            "index_type": IndexType.SEMANTIC,
            "query_vector": query_vector,
            "top_k": 5,
            "filters": {"document_type": query_context.get("document_type")} if query_context.get("document_type") else {},
            "namespace": query_context.get("document_type", "general")
        })
        
        # Add entity search if entities are mentioned
        if query_context.get("entities"):
            strategies.append({
                "index_type": IndexType.LEGAL_ENTITIES,
                "query_vector": query_vector,
                "top_k": 3,
                "filters": {"document_type": query_context.get("document_type")} if query_context.get("document_type") else {},
                "namespace": query_context.get("document_type", "general")
            })
        
        # Add citation search if legal references are mentioned
        if query_context.get("legal_references"):
            strategies.append({
                "index_type": IndexType.CITATIONS,
                "query_vector": query_vector,
                "top_k": 2,
                "filters": {"document_type": query_context.get("document_type")} if query_context.get("document_type") else {},
                "namespace": query_context.get("document_type", "general")
            })
        
        # Add section search if specific sections are mentioned
        if query_context.get("section_type"):
            strategies.append({
                "index_type": IndexType.SECTIONS,
                "query_vector": query_vector,
                "top_k": 3,
                "filters": {"section_type": query_context.get("section_type")},
                "namespace": query_context.get("section_type", "general")
            })
        
        # Add temporal search if date range is specified
        if query_context.get("date_range"):
            strategies.append({
                "index_type": IndexType.TEMPORAL,
                "query_vector": query_vector,
                "top_k": 5,
                "filters": {"date_range": query_context.get("date_range")},
                "namespace": "recent" if query_context.get("date_range", {}).get("recent") else "general"
            })
        
        return strategies

class OptimizedRetrievalStrategy:
    """Optimized retrieval strategy for Weaviate"""
    
    def __init__(self, index_type: IndexType, query_vector: List[float], top_k: int = 5):
        self.index_type = index_type
        self.query_vector = query_vector
        self.top_k = top_k
    
    def semantic_search(self, query_vector: List[float], top_k: int = 5):
        """Semantic search strategy"""
        return OptimizedRetrievalStrategy(IndexType.SEMANTIC, query_vector, top_k)
    
    def entity_search(self, query_vector: List[float], top_k: int = 3):
        """Entity search strategy"""
        return OptimizedRetrievalStrategy(IndexType.LEGAL_ENTITIES, query_vector, top_k)
    
    def citation_search(self, query_vector: List[float], top_k: int = 2):
        """Citation search strategy"""
        return OptimizedRetrievalStrategy(IndexType.CITATIONS, query_vector, top_k)
    
    def section_search(self, query_vector: List[float], top_k: int = 3):
        """Section search strategy"""
        return OptimizedRetrievalStrategy(IndexType.SECTIONS, query_vector, top_k)
    
    def temporal_search(self, query_vector: List[float], date_range: Dict[str, Any], top_k: int = 5):
        """Temporal search strategy"""
        return OptimizedRetrievalStrategy(IndexType.TEMPORAL, query_vector, top_k)

class HybridRetrievalStrategy:
    """Combines multiple retrieval strategies for comprehensive results"""
    
    @staticmethod
    def comprehensive_legal_search(query_vector: List[float], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Comprehensive search across multiple collections"""
        strategies = []
        
        strategies.append({
            "index_type": IndexType.SEMANTIC,
            "query_vector": query_vector,
            "top_k": 8,
            "filters": query_context.get("filters", {})
        })
        
        if query_context.get("date_range"):
            strategies.append({
                "index_type": IndexType.TEMPORAL,
                "query_vector": query_vector,
                "top_k": 5,
                "date_range": query_context["date_range"]
            })
        
        if query_context.get("entities"):
            strategies.append({
                "index_type": IndexType.LEGAL_ENTITIES,
                "query_vector": query_vector,
                "top_k": 5,
                "entity_types": query_context["entities"]
            })
        
        if query_context.get("needs_citations", False):
            strategies.append({
                "index_type": IndexType.CITATIONS,
                "query_vector": query_vector,
                "top_k": 7,
                "citation_filters": query_context.get("citation_filters", {})
            })
        
        if query_context.get("section_types"):
            strategies.append({
                "index_type": IndexType.SECTIONS,
                "query_vector": query_vector,
                "top_k": 5,
                "section_types": query_context["section_types"]
            })
        
        return strategies

class OptimizedHybridRetrievalStrategy:
    """Hybrid retrieval strategy combining multiple approaches"""
    
    def __init__(self):
        self.strategies = []
    
    def add_strategy(self, strategy: OptimizedRetrievalStrategy):
        """Add a retrieval strategy"""
        self.strategies.append(strategy)
    
    def execute(self, client: weaviate.Client) -> List[Dict[str, Any]]:
        """Execute all strategies and combine results"""
        all_results = []
        
        for strategy in self.strategies:
            try:
                collection_name = strategy.index_type.value.replace("_", "").title()
                if client.collections.exists(collection_name):
                    collection = client.collections.get(collection_name)
                    results = collection.query.near_vector(
                        near_vector=strategy.query_vector,
                        limit=strategy.top_k,
                        return_properties=["*"]
                    )
                    all_results.extend(results.objects)
            except Exception as e:
                print(f"Strategy execution failed: {e}")
        
        return all_results

# Performance optimization settings
INDEXING_PERFORMANCE_CONFIG = {
    "batch_size": 100,  # Optimal for Pinecone
    "max_retries": 3,
    "retry_delay": 1.0,
    "connection_pool_size": 10,
    "timeout": 30,
    "enable_compression": True,
    "metadata_size_limit": 40000,  # Pinecone limit
    "vector_cache_ttl": 3600,  # 1 hour
    "index_cache_ttl": 86400,  # 24 hours
}

class RetrievalStrategy:
    """Base retrieval strategy class"""
    
    def __init__(self, index_type: IndexType, query_vector: List[float], top_k: int = 5):
        self.index_type = index_type
        self.query_vector = query_vector
        self.top_k = top_k
    
    def semantic_search(self, query_vector: List[float], top_k: int = 5):
        """Semantic search strategy"""
        return {
            "index_type": IndexType.SEMANTIC,
            "query_vector": query_vector,
            "top_k": top_k
        }
    
    def entity_search(self, query_vector: List[float], top_k: int = 3):
        """Entity search strategy"""
        return {
            "index_type": IndexType.LEGAL_ENTITIES,
            "query_vector": query_vector,
            "top_k": top_k
        }
    
    def citation_search(self, query_vector: List[float], top_k: int = 2):
        """Citation search strategy"""
        return {
            "index_type": IndexType.CITATIONS,
            "query_vector": query_vector,
            "top_k": top_k
        }
    
    def section_search(self, query_vector: List[float], top_k: int = 3):
        """Section search strategy"""
        return {
            "index_type": IndexType.SECTIONS,
            "query_vector": query_vector,
            "top_k": top_k
        }
    
    def temporal_search(self, query_vector: List[float], date_range: Dict[str, Any], top_k: int = 5):
        """Temporal search strategy"""
        return {
            "index_type": IndexType.TEMPORAL,
            "query_vector": query_vector,
            "top_k": top_k,
            "date_range": date_range
        } 