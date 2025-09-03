from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict
from .base_agent import BaseAgent, AgentState
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import weaviate
import weaviate.classes as wvc
import uuid
import json
import os
from datetime import datetime
import hashlib
import time
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from src.config import config
from src.indexing_strategy import (
    IndexType,
    LegalDocumentIndexingStrategy,
    OptimizedRetrievalStrategy,
    OptimizedHybridRetrievalStrategy
)

class OptimizedWeaviateState(AgentState):
    """Optimized state for multi-collection Weaviate operations"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    indexed_documents: Dict[str, List[str]] = Field(default_factory=dict)
    index_stats: Dict[IndexType, Dict[str, Any]] = Field(default_factory=dict)
    retrieval_metrics: Dict[str, Any] = Field(default_factory=dict)
    cache_stats: Dict[str, Any] = Field(default_factory=dict)

class OptimizedWeaviateAgent(BaseAgent):
    """Optimized Weaviate agent with full 5-collection strategy"""
    
    def __init__(self):
        super().__init__("optimized_weaviate_agent")
        
        # Set up logger
        self.logger = logging.getLogger(self.name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(config.LOG_FORMAT)
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(config.LOG_LEVEL)
        
        # Initialize Weaviate client
        weaviate_port = int(os.getenv("WEAVIATE_PORT", "8080"))
        self.client = weaviate.connect_to_local(
            port= config.WEAVIATE_PORT,
            host= config.WEAVIATE_HOST,
            additional_config=wvc.init.AdditionalConfig(
                timeout=wvc.init.Timeout(
                    init=config.WEAVIATE_TIMEOUT_INIT,
                    query=config.WEAVIATE_TIMEOUT_QUERY,
                    insert=config.WEAVIATE_TIMEOUT_INSERT
                )
            ),
            skip_init_checks=True
        )
        
        # Initialize indexing strategy
        self.indexing_strategy = LegalDocumentIndexingStrategy()
        
        # Initialize collections
        self.collections = {}
        self._initialize_collections()
        
        # Initialize LLM and agent
        self.llm = ChatOpenAI(temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an advanced AI agent managing a comprehensive multi-collection Weaviate vector database "
                      "for legal document retrieval. You optimize for accuracy, performance, and "
                      "legal compliance with a complete 5-collection architecture including dedicated temporal functionality."),
            ("user", "{input}")
        ])
        
        self.agent_executor = AgentExecutor(
            agent=self.prompt,
            tools=[],
            verbose=True
        )
        
        # Performance tracking
        self.query_cache = {}
        self.performance_metrics = {
            "total_queries": 0,
            "cache_hits": 0,
            "average_latency": 0.0,
            "index_usage": {index_type: 0 for index_type in IndexType}
        }
    
    def _initialize_collections(self):
        """Initialize all required collections"""
        collection_mapping = {
            IndexType.SEMANTIC: "LegalSemanticSearch",
            IndexType.LEGAL_ENTITIES: "LegalEntitiesIndex",
            IndexType.CITATIONS: "LegalCitationsIndex",
            IndexType.SECTIONS: "LegalSectionsIndex",
            IndexType.TEMPORAL: "LegalTemporalIndex"
        }
        
        for index_type, config in self.indexing_strategy.index_configs.items():
            try:
                collection_name = collection_mapping.get(index_type)
                if collection_name is not None and self.client.collections.exists(collection_name):
                    self.collections[index_type] = self.client.collections.get(collection_name)
                    self.logger.info(f"Connected to collection: {collection_name}")
                else:
                    self.client.collections.create(
                        name=collection_name,
                        vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                        properties=[
                            wvc.config.Property(name=prop, data_type=wvc.config.DataType.TEXT)
                            for prop in config.schema_properties
                        ]
                    )
                    self.collections[index_type] = self.client.collections.get(collection_name)
                    self.logger.info(f"Created and connected to collection: {collection_name}")
            except Exception as e:
                self.logger.warning(f"Could not connect to collection {collection_name}: {e}")
    
    def multi_index_upsert(self, chunks: List[Dict[str, Any]], embeddings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Upsert data to multiple Weaviate collections based on content type"""
        results = {}
        
        for chunk, embedding in zip(chunks, embeddings):
            target_indices = self._determine_target_indices(chunk)
            
            for index_type in target_indices:
                if index_type not in self.collections:
                    continue
                    
                metadata = self.indexing_strategy.create_optimized_metadata(chunk, index_type)
                namespace = self.indexing_strategy.get_namespace_strategy(index_type, metadata)
                metadata["namespace"] = namespace
                
                vector_id = self._generate_vector_id(chunk, index_type)
                
                vector_data = {
                    "id": vector_id,
                    "vector": embedding["embedding"],
                    "properties": metadata
                }
                
                try:
                    collection = self.collections[index_type]
                    response = collection.data.insert(vector_data)
                    
                    if index_type not in results:
                        results[index_type] = []
                    results[index_type].append({
                        "vector_id": vector_id,
                        "namespace": namespace,
                        "response": response
                    })
                    
                except Exception as e:
                    self.error_counter.inc()
                    self.logger.error(f"Failed to upsert to {index_type}: {e}")
        
        return results
    
    def _determine_target_indices(self, chunk: Dict[str, Any]) -> List[IndexType]:
        """Determine which collections should store this chunk"""
        indices = [IndexType.SEMANTIC]
        
        metadata = chunk.get("metadata", {})
        
        if metadata.get("legal_entities"):
            indices.append(IndexType.LEGAL_ENTITIES)
        
        if metadata.get("citations"):
            indices.append(IndexType.CITATIONS)
        
        if metadata.get("section_type") and metadata["section_type"] != "general":
            indices.append(IndexType.SECTIONS)
        
        if any(metadata.get(field) for field in ["document_date", "filing_date", "effective_date"]):
            indices.append(IndexType.TEMPORAL)
        
        return indices
    
    def _generate_vector_id(self, chunk: Dict[str, Any], index_type: IndexType) -> str:
        """Generate unique vector ID for specific collection"""
        chunk_id = chunk["metadata"]["chunk_id"]
        unique_string = f"{chunk_id}_{index_type.value}_{datetime.now().isoformat()}"
        return hashlib.sha256(unique_string.encode()).hexdigest()[:16]
    
    def intelligent_search(self, query_vector: List[float], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform intelligent search across multiple collections"""
        start_time = time.time()
        
        cache_key = self._generate_cache_key(query_vector, query_context)
        
        if cache_key in self.query_cache:
            self.performance_metrics["cache_hits"] += 1
            return self.query_cache[cache_key]
        
        # Get optimized retrieval strategies
        strategies = self.indexing_strategy.get_optimized_retrieval_strategies(query_vector, query_context)
        
        all_results = []
        
        for strategy in strategies:
            results = self._execute_search_strategy(strategy)
            all_results.extend(results)
        
        # Deduplicate and rank results
        final_results = self._deduplicate_and_rank(all_results, query_context)
        
        # Cache results
        self.query_cache[cache_key] = final_results
        
        # Update metrics
        self.performance_metrics["total_queries"] += 1
        self.performance_metrics["average_latency"] = (
            (self.performance_metrics["average_latency"] * (self.performance_metrics["total_queries"] - 1) + 
             (time.time() - start_time)) / self.performance_metrics["total_queries"]
        )
        
        return final_results
    
    def _execute_search_strategy(self, strategy: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute a specific search strategy"""
        index_type = strategy["index_type"]
        top_k = strategy.get("top_k", 5)
        filters = strategy.get("filters", {})
        namespace = strategy.get("namespace", "")
        
        if index_type not in self.collections:
            return []
        
        try:
            collection = self.collections[index_type]
            
            # Build Weaviate filter
            weaviate_filter = self._build_weaviate_filter(filters, namespace)
            
            # Execute search
            response = collection.query.near_vector(
                near_vector=strategy["query_vector"],
                limit=top_k,
                filter=weaviate_filter,
                return_properties=["*"]
            )
            
            # Update index usage metrics
            self.performance_metrics["index_usage"][index_type] += 1
            
            return response.objects
            
        except Exception as e:
            self.logger.error(f"Search failed for {index_type}: {e}")
            return []
    
    def _build_weaviate_filter(self, filters: Dict[str, Any], namespace: str) -> Optional[wvc.query.Filter]:
        """Build Weaviate filter from query filters"""
        if not filters and not namespace:
            return None
        
        filter_conditions = []
        
        if namespace:
            filter_conditions.append(wvc.query.Filter.by_property("namespace").equal(namespace))
        
        for key, value in filters.items():
            if isinstance(value, dict):
                if "range" in value:
                    min_val = value["range"].get("min")
                    max_val = value["range"].get("max")
                    # Remove or replace within_range with correct method if not supported
                    # For now, skip range filter if not supported
                    continue
            else:
                filter_conditions.append(wvc.query.Filter.by_property(key).equal(value))
        
        if len(filter_conditions) == 1:
            return filter_conditions[0]
        elif len(filter_conditions) > 1:
            filters_combined = wvc.query.Filter.all_of(*filter_conditions)
            if isinstance(filters_combined, wvc.query.Filter):
                return filters_combined
            else:
                return None
        
        return None
    
    def _deduplicate_and_rank(self, results: List[Dict[str, Any]], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Deduplicate and rank search results"""
        seen_ids = set()
        unique_results = []
        
        for result in results:
            result_id = result.get("id")
            if result_id and result_id not in seen_ids:
                seen_ids.add(result_id)
                # Apply score weighting
                result["weighted_score"] = self._apply_score_weighting(result, query_context)
                unique_results.append(result)
        
        # Sort by weighted score
        unique_results.sort(key=lambda x: x.get("weighted_score", 0), reverse=True)
        
        return unique_results[:query_context.get("top_k", 10)]
    
    def _apply_score_weighting(self, result: Dict[str, Any], query_context: Dict[str, Any]) -> float:
        """Apply intelligent score weighting based on context"""
        base_score = result.get("score", 0.0)
        
        # Boost for document type match
        if query_context.get("document_type") == result.get("properties", {}).get("document_type"):
            base_score *= 1.2
        
        # Boost for recent documents
        if result.get("properties", {}).get("temporal_relevance", 0) > 0.8:
            base_score *= 1.1
        
        # Boost for high-quality metadata
        metadata_quality = len([k for k, v in result.get("properties", {}).items() if v])
        base_score *= (1 + metadata_quality * 0.05)
        
        return min(base_score, 1.0)
    
    def _generate_cache_key(self, query_vector: List[float], query_context: Dict[str, Any]) -> str:
        """Generate cache key for query"""
        query_str = f"{str(query_vector[:10])}_{str(query_context)}"
        return hashlib.md5(query_str.encode()).hexdigest()
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the agent"""
        stats = {
            "agent_name": self.name,
            "collections_connected": len(self.collections),
            "collection_names": list(self.collections.keys()),
            "performance_metrics": self.performance_metrics,
            "cache_size": len(self.query_cache),
            "error_count": sum(dict(self.error_counter).values()),
            "index_stats": {}
        }
        
        for index_type, collection in self.collections.items():
            try:
                count = collection.aggregate.over_all().with_fields("totalCount").do()
                stats["index_stats"][index_type.value] = {
                    "total_vectors": count.totalCount,
                    "usage_count": self.performance_metrics["index_usage"].get(index_type, 0)
                }
            except Exception as e:
                stats["index_stats"][index_type.value] = {"error": str(e)}
        
        return stats
    
    def optimize_indices(self) -> Dict[str, Any]:
        """Optimize indices for better performance"""
        optimization_results = {}
        
        for index_type, collection in self.collections.items():
            try:
                # Get current stats
                stats = collection.aggregate.over_all().with_fields("totalCount").do()
                
                # Perform optimization if needed
                if stats.totalCount > 10000:
                    # Trigger reindexing for large collections
                    optimization_results[index_type.value] = {
                        "action": "reindex_recommended",
                        "current_size": stats.totalCount
                    }
                else:
                    optimization_results[index_type.value] = {
                        "action": "no_action_needed",
                        "current_size": stats.totalCount
                    }
                    
            except Exception as e:
                optimization_results[index_type.value] = {"error": str(e)}
        
        return optimization_results
    
    def process(self, state: OptimizedWeaviateState) -> OptimizedWeaviateState:
        """Process the current state"""
        try:
            # Update state with current stats
            state.index_stats = self.get_comprehensive_stats()
            state.retrieval_metrics = self.performance_metrics
            state.cache_stats = {"cache_size": len(self.query_cache)}
            
            return state
            
        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            state.error = str(e)
            return state
    
    def validate_input(self, state: OptimizedWeaviateState) -> bool:
        """Validate input state"""
        return True
    
    def validate_output(self, state: OptimizedWeaviateState) -> bool:
        """Validate output state"""
        return state.error is None
    
    def __del__(self):
        """Cleanup method"""
        try:
            if hasattr(self, 'client'):
                self.client.close()
        except Exception as e:
            pass 