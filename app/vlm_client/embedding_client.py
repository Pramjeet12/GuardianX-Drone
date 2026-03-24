"""
Embedding client module.
Handles text embeddings using sentence-transformers for semantic search.
"""

import numpy as np
from typing import List, Optional
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """
    Text embedding client using sentence-transformers.
    Generates embeddings for semantic search in ChromaDB.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize embedding model.
        
        Args:
            model_name: Sentence transformer model to use
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Default for MiniLM
        
        self._load_model()
    
    def _load_model(self):
        """Load sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            logger.info(f"Loaded embedding model: {self.model_name} (dim={self.embedding_dim})")
            
        except ImportError:
            logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            self.model = None
    
    def get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get embedding for a text string.
        
        Args:
            text: Input text (caption, description, etc.)
            
        Returns:
            Embedding as list of floats, or None if failed
        """
        if self.model is None:
            logger.warning("Embedding model not loaded")
            return None
        
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return None
        
        try:
            # Generate embedding
            embedding = self.model.encode(text, convert_to_numpy=True)
            
            # Normalize
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding.tolist()
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None
    
    def get_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Get embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embeddings (None for failed ones)
        """
        if self.model is None:
            logger.warning("Embedding model not loaded")
            return [None] * len(texts)
        
        try:
            # Filter out empty texts
            valid_indices = [i for i, t in enumerate(texts) if t and t.strip()]
            valid_texts = [texts[i] for i in valid_indices]
            
            if not valid_texts:
                return [None] * len(texts)
            
            # Generate embeddings in batch
            embeddings = self.model.encode(valid_texts, convert_to_numpy=True)
            
            # Normalize
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / norms
            
            # Build result list
            results = [None] * len(texts)
            for i, idx in enumerate(valid_indices):
                results[idx] = embeddings[i].tolist()
            
            return results
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            return [None] * len(texts)
    
    def compute_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score (-1 to 1, higher is more similar)
        """
        try:
            arr1 = np.array(embedding1)
            arr2 = np.array(embedding2)
            
            # Normalize (should be normalized, but ensure)
            arr1 = arr1 / np.linalg.norm(arr1)
            arr2 = arr2 / np.linalg.norm(arr2)
            
            return float(np.dot(arr1, arr2))
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def get_query_embedding(self, query: str) -> Optional[List[float]]:
        """
        Get embedding for a search query.
        This is an alias for get_embedding, but can be customized
        if query-specific preprocessing is needed.
        
        Args:
            query: Search query text
            
        Returns:
            Query embedding
        """
        # Add any query preprocessing here if needed
        processed_query = query.strip().lower()
        
        return self.get_embedding(processed_query)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings from this model."""
        return self.embedding_dim


class SimulatedEmbeddingClient:
    """
    Simulated embedding client for testing without actual model.
    """
    
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize simulated client.
        
        Args:
            embedding_dim: Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self._cache = {}
        
        logger.info("Using simulated embedding client")
    
    def get_embedding(self, text: str) -> List[float]:
        """Generate deterministic embedding based on text hash."""
        if not text:
            return [0.0] * self.embedding_dim
        
        text_hash = hash(text.lower().strip())
        
        if text_hash in self._cache:
            return self._cache[text_hash]
        
        # Generate deterministic embedding
        np.random.seed(text_hash % (2**31))
        embedding = np.random.randn(self.embedding_dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        embedding = embedding.tolist()
        
        self._cache[text_hash] = embedding
        
        return embedding
    
    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        return [self.get_embedding(t) for t in texts]
    
    def compute_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """Compute cosine similarity."""
        arr1 = np.array(embedding1)
        arr2 = np.array(embedding2)
        
        arr1 = arr1 / np.linalg.norm(arr1)
        arr2 = arr2 / np.linalg.norm(arr2)
        
        return float(np.dot(arr1, arr2))
    
    def get_query_embedding(self, query: str) -> List[float]:
        """Get query embedding."""
        return self.get_embedding(query.lower().strip())
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim


def create_embedding_client(
    use_simulation: bool = False,
    model_name: str = "all-MiniLM-L6-v2"
) -> EmbeddingClient | SimulatedEmbeddingClient:
    """
    Factory function to create embedding client.
    
    Args:
        use_simulation: Force use of simulation
        model_name: Model to use
        
    Returns:
        EmbeddingClient or SimulatedEmbeddingClient instance
    """
    if use_simulation:
        return SimulatedEmbeddingClient()
    
    try:
        client = EmbeddingClient(model_name=model_name)
        if client.model is None:
            logger.warning("Embedding model failed to load, using simulation")
            return SimulatedEmbeddingClient()
        return client
    except Exception as e:
        logger.warning(f"Failed to create embedding client: {e}, using simulation")
        return SimulatedEmbeddingClient()
