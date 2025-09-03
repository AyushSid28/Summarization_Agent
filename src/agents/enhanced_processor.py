from typing import List, Dict, Any, Optional

class EnhancedProcessor:
    def create_embeddings(self, chunks: List[ProcessedChunk]) -> List[Dict[str, Any]]:
        embeddings = []
        for chunk in chunks:
            try:
                response = self.openai_client.embeddings.create(
                    model="text-embedding-3-small",
                    input=chunk.text,
                    dimensions=384
                )
                embedding_vector = response.data[0].embedding
                # ... rest of the method unchanged ...

    def search_similar(self, query: str, top_k: int = 5, document_type: Optional[str] = None) -> List[Dict[str, Any]]:
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=query,
                dimensions=384
            )
            query_vector = response.data[0].embedding
            # ... rest of the method unchanged ...

        except Exception as e:
            print(f"Error searching similar documents: {e}")
            return [] 