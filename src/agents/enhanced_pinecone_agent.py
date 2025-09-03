from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field
from .base_agent import BaseAgent, AgentState
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pinecone import Pinecone
import uuid
import json
from datetime import datetime
import hashlib
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
from ..config import config
from ..indexing_strategy import (
    LegalDocumentIndexingStrategy, 
    IndexType, 
    RetrievalStrategy, 
    HybridRetrievalStrategy,
    INDEXING_PERFORMANCE_CONFIG
)

class EnhancedPineconeState(AgentState):
    """Enhanced state for multi-index Pinecone operations"""
    indexed_documents: Dict[str, List[str]] = Field(default_factory=dict)  # doc_id -> index_types
    index_stats: Dict[IndexType, Dict[str, Any]] = Field(default_factory=dict)
    retrieval_metrics: Dict[str, Any] = Field(default_factory=dict)
    cache_stats: Dict[str, Any] = Field(default_factory=dict)

class EnhancedPineconeAgent(BaseAgent):
    """Enhanced Pinecone agent with multi-index strategy"""
    
    def __init__(self):
        super().__init__("enhanced_pinecone_agent")
        
        # Initialize logger
        import logging
        self.logger = logging.getLogger(self.name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        
        # Initialize indexing strategy
        self.indexing_strategy = LegalDocumentIndexingStrategy()
        
        # Initialize indices
        self.indices = {}
        self._initialize_indices()
        
        # Initialize LLM and agent
        self.llm = ChatOpenAI(temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an advanced AI agent managing a multi-index Pinecone vector database "
                      "for legal document retrieval. You optimize for accuracy, performance, and "
                      "legal compliance with sophisticated indexing strategies."),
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
    
    def _initialize_indices(self):
        """Initialize all required indices"""
        for index_type, config in self.indexing_strategy.index_configs.items():
            try:
                # Connect to existing index or create if needed
                self.indices[index_type] = self.pc.Index(config.name)
                self.logger.info(f"Connected to index: {config.name}")
            except Exception as e:
                self.logger.warning(f"Could not connect to index {config.name}: {e}")
                # In production, you might want to create the index here
    
    def multi_index_upsert(self, chunks: List[Dict[str, Any]], embeddings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Upsert data to multiple indices based on content type"""
        results = {}
        
        for chunk, embedding in zip(chunks, embeddings):
            # Determine which indices to use for this chunk
            target_indices = self._determine_target_indices(chunk)
            
            for index_type in target_indices:
                if index_type not in self.indices:
                    continue
                    
                # Create optimized metadata for this index type
                metadata = self.indexing_strategy.create_optimized_metadata(chunk, index_type)
                
                # Determine namespace
                namespace = self.indexing_strategy.get_namespace_strategy(index_type, metadata)
                
                # Generate vector ID
                vector_id = self._generate_vector_id(chunk, index_type)
                
                # Prepare vector data
                vector_data = {
                    "id": vector_id,
                    "values": embedding["embedding"],
                    "metadata": metadata
                }
                
                try:
                    # Upsert to specific index
                    response = self.indices[index_type].upsert(
                        vectors=[vector_data],
                        namespace=namespace
                    )
                    
                    if index_type not in results:
                        results[index_type] = []
                    results[index_type].append({
                        "vector_id": vector_id,
                        "namespace": namespace,
                        "response": response
                    })
                    
                except Exception as e:
                    print(f"❌ Failed to upsert to {index_type}: {e}")
                    self.logger.error(f"Failed to upsert to {index_type}: {e}")
        
        return results
    
    def _determine_target_indices(self, chunk: Dict[str, Any]) -> List[IndexType]:
        """Determine which indices should store this chunk"""
        indices = [IndexType.SEMANTIC]  # Always include semantic index
        
        metadata = chunk.get("metadata", {})
        
        # Add entity index if chunk has legal entities
        if metadata.get("legal_entities"):
            indices.append(IndexType.LEGAL_ENTITIES)
        
        # Add citation index if chunk has citations
        if metadata.get("citations"):
            indices.append(IndexType.CITATIONS)
        
        # Add section index if chunk has section information
        if metadata.get("section_type") and metadata["section_type"] != "general":
            indices.append(IndexType.SECTIONS)
        
        # Add temporal index if chunk has date information
        if any(metadata.get(field) for field in ["document_date", "filing_date", "effective_date"]):
            indices.append(IndexType.TEMPORAL)
        
        return indices
    
    def _generate_vector_id(self, chunk: Dict[str, Any], index_type: IndexType) -> str:
        """Generate unique vector ID for specific index"""
        chunk_id = chunk["metadata"]["chunk_id"]
        unique_string = f"{chunk_id}_{index_type.value}_{datetime.now().isoformat()}"
        return hashlib.sha256(unique_string.encode()).hexdigest()[:16]
    
    def intelligent_search(self, query_vector: List[float], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform intelligent search across multiple indices"""
        start_time = time.time()
        
        # Generate cache key
        cache_key = self._generate_cache_key(query_vector, query_context)
        
        # Check cache first
        if cache_key in self.query_cache:
            self.performance_metrics["cache_hits"] += 1
            return self.query_cache[cache_key]
        
        # Determine search strategies
        strategies = HybridRetrievalStrategy.comprehensive_legal_search(query_vector, query_context)
        
        # Execute searches in parallel
        all_results = []
        with ThreadPoolExecutor(max_workers=len(strategies)) as executor:
            future_to_strategy = {
                executor.submit(self._execute_search_strategy, strategy): strategy 
                for strategy in strategies
            }
            
            for future in future_to_strategy:
                try:
                    results = future.result(timeout=INDEXING_PERFORMANCE_CONFIG["timeout"])
                    all_results.extend(results)
                except Exception as e:
                    self.logger.error(f"Search strategy failed: {e}")
        
        # Deduplicate and rank results
        final_results = self._deduplicate_and_rank(all_results, query_context)
        
        # Update performance metrics
        latency = time.time() - start_time
        self.performance_metrics["total_queries"] += 1
        self.performance_metrics["average_latency"] = (
            (self.performance_metrics["average_latency"] * (self.performance_metrics["total_queries"] - 1) + latency) /
            self.performance_metrics["total_queries"]
        )
        
        # Cache results
        if len(final_results) > 0:
            self.query_cache[cache_key] = final_results
            # Implement cache TTL
            if len(self.query_cache) > 1000:  # Simple cache eviction
                oldest_key = next(iter(self.query_cache))
                del self.query_cache[oldest_key]
        
        return final_results
    
    def _execute_search_strategy(self, strategy: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute a single search strategy"""
        index_type = strategy["index_type"]
        
        if index_type not in self.indices:
            return []
        
        # Update usage metrics
        self.performance_metrics["index_usage"][index_type] += 1
        
        try:
            # Build Pinecone filter
            pinecone_filter = self._build_pinecone_filter(strategy.get("filters", {}))
            
            # Execute search
            results = self.indices[index_type].query(
                vector=strategy["query_vector"],
                top_k=strategy["top_k"],
                namespace=strategy.get("namespace", ""),
                filter=pinecone_filter if pinecone_filter else None,
                include_metadata=strategy.get("include_metadata", True),
                include_values=False
            )
            
            # Format results with index type information
            formatted_results = []
            for match in results.matches:
                formatted_results.append({
                    "id": match.id,
                    "score": float(match.score),
                    "metadata": match.metadata,
                    "index_type": index_type.value,
                    "namespace": strategy.get("namespace", "")
                })
            
            return formatted_results
            
        except Exception as e:
            self.logger.error(f"Search failed for {index_type}: {e}")
            return []
    
    def _build_pinecone_filter(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Build Pinecone-compatible filter"""
        pinecone_filter = {}
        
        for key, value in filters.items():
            if isinstance(value, str):
                pinecone_filter[key] = {"$eq": value}
            elif isinstance(value, (int, float)):
                pinecone_filter[key] = {"$eq": value}
            elif isinstance(value, list):
                pinecone_filter[key] = {"$in": value}
            elif isinstance(value, dict):
                # Handle range queries
                if "$gte" in value or "$lte" in value or "$gt" in value or "$lt" in value:
                    pinecone_filter[key] = value
                else:
                    pinecone_filter[key] = {"$eq": value}
        
        return pinecone_filter
    
    def _deduplicate_and_rank(self, results: List[Dict[str, Any]], query_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Deduplicate results and apply intelligent ranking"""
        # Group by chunk_id to deduplicate
        result_groups = {}
        for result in results:
            chunk_id = result["metadata"].get("chunk_id", result["id"])
            if chunk_id not in result_groups:
                result_groups[chunk_id] = []
            result_groups[chunk_id].append(result)
        
        # Select best result for each chunk and apply ranking
        final_results = []
        for chunk_id, group in result_groups.items():
            # Select result with highest score
            best_result = max(group, key=lambda x: x["score"])
            
            # Apply index-specific score weighting
            weighted_score = self._apply_score_weighting(best_result, query_context)
            best_result["weighted_score"] = weighted_score
            
            final_results.append(best_result)
        
        # Sort by weighted score
        final_results.sort(key=lambda x: x["weighted_score"], reverse=True)
        
        # Return top results
        max_results = query_context.get("max_results", 20)
        return final_results[:max_results]
    
    def _apply_score_weighting(self, result: Dict[str, Any], query_context: Dict[str, Any]) -> float:
        """Apply intelligent score weighting based on index type and context"""
        base_score = result["score"]
        index_type = result["index_type"]
        
        # Index-specific weights
        weights = {
            "semantic": 1.0,
            "legal_entities": 1.2 if query_context.get("entities") else 0.8,
            "citations": 1.3 if query_context.get("needs_citations") else 0.7,
            "sections": 1.1 if query_context.get("section_types") else 0.9,
            "temporal": 1.2 if query_context.get("date_range") else 0.8
        }
        
        weight = weights.get(index_type, 1.0)
        
        # Apply confidence score boost if available
        confidence = result["metadata"].get("confidence_score", 1.0)
        confidence_boost = min(confidence * 0.1, 0.2)  # Max 20% boost
        
        # Apply recency boost for temporal queries
        recency_boost = 0.0
        if query_context.get("prefer_recent", False):
            created_at = result["metadata"].get("created_at", "")
            if created_at:
                # Simple recency calculation (could be more sophisticated)
                recency_boost = 0.05
        
        return base_score * weight + confidence_boost + recency_boost
    
    def _generate_cache_key(self, query_vector: List[float], query_context: Dict[str, Any]) -> str:
        """Generate cache key for query"""
        # Use first few dimensions and context hash for cache key
        vector_sample = str(query_vector[:5])
        context_str = json.dumps(query_context, sort_keys=True)
        combined = f"{vector_sample}_{context_str}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics across all indices"""
        stats = {
            "performance_metrics": self.performance_metrics,
            "cache_stats": {
                "cache_size": len(self.query_cache),
                "hit_rate": (
                    self.performance_metrics["cache_hits"] / 
                    max(self.performance_metrics["total_queries"], 1)
                )
            },
            "index_stats": {}
        }
        
        # Get stats for each index
        for index_type, index in self.indices.items():
            try:
                index_stats = index.describe_index_stats()
                stats["index_stats"][index_type.value] = {
                    "total_vector_count": index_stats.total_vector_count,
                    "dimension": index_stats.dimension,
                    "index_fullness": index_stats.index_fullness,
                    "namespaces": dict(index_stats.namespaces) if hasattr(index_stats, 'namespaces') else {}
                }
            except Exception as e:
                self.logger.error(f"Failed to get stats for {index_type}: {e}")
                stats["index_stats"][index_type.value] = {"error": str(e)}
        
        return stats
    
    def optimize_indices(self) -> Dict[str, Any]:
        """Perform index optimization operations"""
        optimization_results = {}
        
        for index_type, index in self.indices.items():
            try:
                # Get current stats
                stats = index.describe_index_stats()
                
                # Perform optimization based on usage patterns
                if stats.index_fullness > 0.8:
                    self.logger.warning(f"Index {index_type} is {stats.index_fullness:.1%} full")
                    optimization_results[index_type.value] = {
                        "status": "needs_scaling",
                        "fullness": stats.index_fullness,
                        "recommendation": "Consider scaling up or archiving old data"
                    }
                else:
                    optimization_results[index_type.value] = {
                        "status": "healthy",
                        "fullness": stats.index_fullness
                    }
                    
            except Exception as e:
                optimization_results[index_type.value] = {
                    "status": "error",
                    "error": str(e)
                }
        
        return optimization_results
    
    def process(self, state: EnhancedPineconeState) -> EnhancedPineconeState:
        """Process enhanced Pinecone operations"""
        try:
            # Update state with current metrics
            state.index_stats = {
                index_type: self.indices[index_type].describe_index_stats().__dict__
                for index_type in self.indices.keys()
            }
            state.retrieval_metrics = self.performance_metrics.copy()
            state.cache_stats = {
                "cache_size": len(self.query_cache),
                "hit_rate": (
                    self.performance_metrics["cache_hits"] / 
                    max(self.performance_metrics["total_queries"], 1)
                )
            }
            
            return state
            
        except Exception as e:
            self.logger.error(f"Enhanced Pinecone processing failed: {e}")
            raise
    
    def validate_input(self, state: EnhancedPineconeState) -> bool:
        """Validate input state"""
        return True  # Enhanced validation logic here
    
    def validate_output(self, state: EnhancedPineconeState) -> bool:
        """Validate output state"""
        return (
            state.index_stats is not None and
            state.retrieval_metrics is not None
        ) 