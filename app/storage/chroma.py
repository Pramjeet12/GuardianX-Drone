"""
ChromaDB module for vector storage.
Handles text embeddings and image embeddings for semantic search.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Optional, Dict, Any
import logging
from datetime import datetime
import uuid

from app.config import settings

logger = logging.getLogger(__name__)


class ChromaManager:
    """Manager class for ChromaDB vector database operations."""
    
    # Collection names
    TEXT_COLLECTION = "text_embeddings"
    IMAGE_COLLECTION = "image_embeddings"
    
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        """
        Initialize ChromaDB connection.
        
        Args:
            host: ChromaDB host. Uses settings if not provided.
            port: ChromaDB port. Uses settings if not provided.
        """
        self.host = host or settings.chroma_host
        self.port = port or settings.chroma_port
        
        try:
            # Connect to ChromaDB server
            self.client = chromadb.HttpClient(
                host=self.host,
                port=self.port,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            
            # Initialize collections
            self._init_collections()
            logger.info(f"ChromaDB connected to {self.host}:{self.port}")
            
        except Exception as e:
            logger.warning(f"Could not connect to ChromaDB server: {e}")
            logger.info("Falling back to persistent local ChromaDB")
            
            # Fallback to local persistent storage
            self.client = chromadb.PersistentClient(
                path="./data/chroma_db",
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            self._init_collections()
    
    def _init_collections(self):
        """Initialize or get existing collections."""
        # Text embeddings collection (for semantic search by caption/description)
        self.text_collection = self.client.get_or_create_collection(
            name=self.TEXT_COLLECTION,
            metadata={"description": "Frame text embeddings from BLIP captions"}
        )
        
        # Image embeddings collection (for visual similarity search)
        self.image_collection = self.client.get_or_create_collection(
            name=self.IMAGE_COLLECTION,
            metadata={"description": "Frame image embeddings from CLIP for vehicle similarity"}
        )
        
        logger.info(f"Collections initialized: {self.TEXT_COLLECTION}, {self.IMAGE_COLLECTION}")
    
    # ==================== Text Embedding Operations ====================
    
    def add_text_embedding(
        self,
        frame_id: str,
        embedding: List[float],
        caption: str,
        metadata: Dict[str, Any]
    ) -> str:
        """
        Add a text embedding for a frame.
        
        Args:
            frame_id: Unique frame identifier
            embedding: Text embedding vector
            caption: Original caption text
            metadata: Additional metadata (timestamp, zone, objects, etc.)
            
        Returns:
            The embedding ID
        """
        try:
            embedding_id = f"text_{frame_id}"
            
            # Ensure metadata values are primitive types for ChromaDB
            clean_metadata = self._clean_metadata(metadata)
            clean_metadata["frame_id"] = frame_id
            clean_metadata["caption"] = caption[:500] if caption else ""  # Limit caption length
            
            self.text_collection.upsert(
                ids=[embedding_id],
                embeddings=[embedding],
                metadatas=[clean_metadata],
                documents=[caption or ""]
            )
            
            logger.debug(f"Added text embedding for frame {frame_id}")
            return embedding_id
            
        except Exception as e:
            logger.error(f"Error adding text embedding for {frame_id}: {e}")
            raise
    
    def search_by_text(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for frames by text embedding similarity.
        
        Args:
            query_embedding: Query text embedding vector
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of matching frames with similarity scores
        """
        try:
            where_filter = self._build_where_filter(filter_metadata) if filter_metadata else None
            
            results = self.text_collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["metadatas", "distances", "documents"]
            )
            
            return self._format_search_results(results)
            
        except Exception as e:
            logger.error(f"Error searching text embeddings: {e}")
            return []
    
    def get_frames_by_object_type(
        self,
        query_embedding: List[float],
        object_type: str,
        n_results: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Search for frames containing a specific object type.
        
        Args:
            query_embedding: Query embedding (e.g., for "truck")
            object_type: Object type to filter by
            n_results: Number of results
            
        Returns:
            List of matching frames
        """
        try:
            results = self.text_collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"objects": {"$contains": object_type}},
                include=["metadatas", "distances", "documents"]
            )
            
            return self._format_search_results(results)
            
        except Exception as e:
            # Fallback: search without filter and manually filter
            logger.warning(f"Filtered search failed, using fallback: {e}")
            results = self.text_collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results * 2,
                include=["metadatas", "distances", "documents"]
            )
            
            formatted = self._format_search_results(results)
            return [r for r in formatted if object_type in r.get("objects", "")]
    
    # ==================== Image Embedding Operations ====================
    
    def add_image_embedding(
        self,
        frame_id: str,
        embedding: List[float],
        object_type: str,
        metadata: Dict[str, Any]
    ) -> str:
        """
        Add an image embedding for a detected object in a frame.
        
        Args:
            frame_id: Frame identifier
            embedding: CLIP image embedding vector
            object_type: Type of object (car, truck, etc.)
            metadata: Additional metadata
            
        Returns:
            The embedding ID
        """
        try:
            embedding_id = f"img_{frame_id}_{object_type}_{uuid.uuid4().hex[:8]}"
            
            clean_metadata = self._clean_metadata(metadata)
            clean_metadata["frame_id"] = frame_id
            clean_metadata["object_type"] = object_type
            
            self.image_collection.upsert(
                ids=[embedding_id],
                embeddings=[embedding],
                metadatas=[clean_metadata]
            )
            
            logger.debug(f"Added image embedding for {object_type} in frame {frame_id}")
            return embedding_id
            
        except Exception as e:
            logger.error(f"Error adding image embedding: {e}")
            raise
    
    def find_similar_vehicles(
        self,
        query_embedding: List[float],
        vehicle_type: str,
        n_results: int = 10,
        exclude_frame_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Find visually similar vehicles.
        
        Args:
            query_embedding: CLIP embedding of the vehicle to match
            vehicle_type: Type of vehicle to search for
            n_results: Number of results
            exclude_frame_id: Frame ID to exclude from results
            
        Returns:
            List of similar vehicle matches with similarity scores
        """
        try:
            where_filter = {"object_type": vehicle_type}
            
            results = self.image_collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results + 1,  # Get extra in case we need to exclude
                where=where_filter,
                include=["metadatas", "distances"]
            )
            
            formatted = self._format_search_results(results)
            
            # Exclude the query frame if specified
            if exclude_frame_id:
                formatted = [r for r in formatted if r.get("frame_id") != exclude_frame_id]
            
            return formatted[:n_results]
            
        except Exception as e:
            logger.error(f"Error finding similar vehicles: {e}")
            return []
    
    def check_vehicle_similarity(
        self,
        query_embedding: List[float],
        vehicle_type: str,
        similarity_threshold: float = 0.85
    ) -> Optional[Dict[str, Any]]:
        """
        Check if a similar vehicle has been seen before.
        
        Args:
            query_embedding: CLIP embedding of the current vehicle
            vehicle_type: Type of vehicle
            similarity_threshold: Minimum similarity to consider a match
            
        Returns:
            Most similar vehicle if above threshold, None otherwise
        """
        try:
            results = self.find_similar_vehicles(
                query_embedding=query_embedding,
                vehicle_type=vehicle_type,
                n_results=1
            )
            
            if results:
                # ChromaDB returns distance, convert to similarity
                # For cosine distance: similarity = 1 - distance
                match = results[0]
                distance = match.get("distance", 1.0)
                similarity = 1 - distance
                
                if similarity >= similarity_threshold:
                    match["similarity"] = similarity
                    return match
            
            return None
            
        except Exception as e:
            logger.error(f"Error checking vehicle similarity: {e}")
            return None
    
    # ==================== Utility Methods ====================
    
    def _clean_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clean metadata to ensure ChromaDB compatibility.
        ChromaDB only accepts primitive types (str, int, float, bool).
        """
        clean = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, datetime):
                clean[key] = value.isoformat()
            elif isinstance(value, list):
                # Convert list to comma-separated string
                clean[key] = ",".join(str(v) for v in value)
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = str(value)
        return clean
    
    def _build_where_filter(self, filter_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Build ChromaDB where filter from metadata."""
        where = {}
        for key, value in filter_metadata.items():
            if value is not None:
                where[key] = value
        return where if where else None
    
    def _format_search_results(self, results: Dict) -> List[Dict[str, Any]]:
        """Format ChromaDB query results into a list of dictionaries."""
        formatted = []
        
        if not results or not results.get("ids") or not results["ids"][0]:
            return formatted
        
        ids = results["ids"][0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        documents = results.get("documents", [[]])[0] if results.get("documents") else [None] * len(ids)
        
        for i, id_ in enumerate(ids):
            result = {
                "id": id_,
                "distance": distances[i] if i < len(distances) else None,
                "document": documents[i] if documents and i < len(documents) else None,
            }
            
            if metadatas and i < len(metadatas):
                result.update(metadatas[i])
            
            formatted.append(result)
        
        return formatted
    
    def delete_frame_embeddings(self, frame_id: str) -> bool:
        """Delete all embeddings associated with a frame."""
        try:
            # Delete text embedding
            text_id = f"text_{frame_id}"
            self.text_collection.delete(ids=[text_id])
            
            # Delete image embeddings (query first to get IDs)
            # Note: This is a workaround since we can't delete by metadata directly
            results = self.image_collection.get(
                where={"frame_id": frame_id},
                include=["metadatas"]
            )
            
            if results and results["ids"]:
                self.image_collection.delete(ids=results["ids"])
            
            logger.debug(f"Deleted embeddings for frame {frame_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting embeddings for {frame_id}: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collections."""
        try:
            return {
                "text_embeddings_count": self.text_collection.count(),
                "image_embeddings_count": self.image_collection.count()
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    def reset_collections(self):
        """Reset (delete and recreate) all collections. Use with caution!"""
        try:
            self.client.delete_collection(self.TEXT_COLLECTION)
            self.client.delete_collection(self.IMAGE_COLLECTION)
            self._init_collections()
            logger.warning("All collections have been reset")
        except Exception as e:
            logger.error(f"Error resetting collections: {e}")
            raise


# Lazy initialization - don't create at import time
_chroma_manager: Optional[ChromaManager] = None


def get_chroma_manager() -> ChromaManager:
    """Get or create the global ChromaDB manager instance."""
    global _chroma_manager
    if _chroma_manager is None:
        _chroma_manager = ChromaManager()
    return _chroma_manager


# For backward compatibility
chroma_manager = None  # Will be initialized on first use


def create_chroma_manager(simulated: bool = False) -> ChromaManager:
    """
    Factory function to create a ChromaManager instance.
    
    Args:
        simulated: If True, returns manager (still works, just may not connect)
        
    Returns:
        ChromaManager instance
    """
    return ChromaManager()
