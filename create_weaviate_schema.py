#!/usr/bin/env python3
"""
Script to create Weaviate schema for legal document collections
"""

import weaviate
import weaviate.classes as wvc
from src.indexing_strategy import IndexType, LegalDocumentIndexingStrategy
import logging
import requests
from src.config import config
from weaviate.classes.config import VectorDistances

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("create_weaviate_schema")

def create_weaviate_schema():
    """Create Weaviate schema for all index types"""
    client = None
    try:
        client = weaviate.connect_to_local(
            host=config.WEAVIATE_HOST,
            port=config.WEAVIATE_PORT,
            additional_config=wvc.init.AdditionalConfig(
                timeout=wvc.init.Timeout(
                    init=config.WEAVIATE_TIMEOUT_INIT,
                    query=config.WEAVIATE_TIMEOUT_QUERY,
                    insert=config.WEAVIATE_TIMEOUT_INSERT
                )
            ),
            skip_init_checks=True
        )
        
        # Verify Weaviate is ready using requests
        weaviate_url = f"http://{config.WEAVIATE_HOST}:{config.WEAVIATE_PORT}"
        response = requests.get(f"{weaviate_url}/v1/.well-known/ready")
        if response.status_code != 200:
            raise Exception(f"Weaviate not ready: {response.text}")
        logger.info("Weaviate is ready")
        
        indexing_strategy = LegalDocumentIndexingStrategy()
        index_configs = indexing_strategy.index_configs
        
        for index_type in IndexType:
            index_config = index_configs[index_type]
            collection_name = index_config.name
            
            # Delete existing collection if it exists
            if client.collections.exists(collection_name):
                client.collections.delete(collection_name)
                logger.info(f"Deleted existing collection: {collection_name}")
            
            # Define schema properties
            properties = [
                wvc.config.Property(
                    name=prop,
                    data_type=(
                        wvc.config.DataType.TEXT
                        if prop not in ["page_number", "entity_count", "financial_term_count", "cross_reference_count", "confidence_score", "temporal_relevance", "relevance_score", "entity_density"]
                        else wvc.config.DataType.INT
                        if prop in ["page_number", "entity_count", "financial_term_count", "cross_reference_count"]
                        else wvc.config.DataType.NUMBER
                    ),
                    vectorize_property_name=True
                )
                for prop in index_config.schema_properties
            ]
            
            if index_type in [IndexType.SEMANTIC, IndexType.LEGAL_ENTITIES, IndexType.CITATIONS, IndexType.SECTIONS]:
                properties.append(wvc.config.Property(
                    name="text",
                    data_type=wvc.config.DataType.TEXT,
                    vectorize_property_name=True
                ))
            
            # Create collection
            client.collections.create(
                name=collection_name,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE
                ),
                properties=properties
            )
            logger.info(f"Created collection: {collection_name} with {len(properties)} properties")
        
        logger.info("✅ All Weaviate collections created successfully")
        
    except Exception as e:
        logger.error(f"❌ Error creating Weaviate schema: {e}")
        raise
    
    finally:
        if client is not None:
            try:
                client.close()
                logger.info("Closed Weaviate client connection")
            except Exception as e:
                logger.error(f"❌ Error closing Weaviate client: {e}")

if __name__ == "__main__":
    create_weaviate_schema()
