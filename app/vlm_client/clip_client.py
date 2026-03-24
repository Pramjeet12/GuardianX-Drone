"""
CLIP client module.
Handles image embeddings using OpenCLIP for vehicle similarity detection.
"""

import numpy as np
from typing import Optional, List, Tuple
import logging
from PIL import Image
import cv2

from app.config import settings

logger = logging.getLogger(__name__)


class CLIPClient:
    """
    CLIP client for generating image embeddings.
    Uses OpenCLIP for local inference.
    """
    
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k"
    ):
        """
        Initialize CLIP model.
        
        Args:
            model_name: CLIP model architecture
            pretrained: Pretrained weights to use
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.device = "cpu"
        
        self._load_model()
    
    def _load_model(self):
        """Load CLIP model."""
        try:
            import torch
            import open_clip
            
            # Set device
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Load model
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device
            )
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            
            # Set to evaluation mode
            self.model.eval()
            
            logger.info(f"CLIP model loaded: {self.model_name} on {self.device}")
            
        except ImportError:
            logger.error("open_clip package not installed. Run: pip install open-clip-torch")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading CLIP model: {e}")
            self.model = None
    
    def _cv2_to_pil(self, frame: np.ndarray) -> Image.Image:
        """Convert OpenCV BGR frame to PIL RGB image."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    
    def get_image_embedding(self, frame: np.ndarray) -> Optional[List[float]]:
        """
        Get image embedding for a frame or cropped object.
        
        Args:
            frame: Image as numpy array (BGR format)
            
        Returns:
            Embedding as list of floats, or None if failed
        """
        if self.model is None:
            logger.warning("CLIP model not loaded")
            return None
        
        try:
            import torch
            
            # Convert to PIL
            pil_image = self._cv2_to_pil(frame)
            
            # Preprocess
            image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            # Get embedding
            with torch.no_grad():
                image_features = self.model.encode_image(image_tensor)
                
                # Normalize
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Convert to list
            embedding = image_features.cpu().numpy().flatten().tolist()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error getting image embedding: {e}")
            return None
    
    def get_text_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get text embedding using CLIP's text encoder.
        
        Args:
            text: Input text
            
        Returns:
            Embedding as list of floats, or None if failed
        """
        if self.model is None:
            logger.warning("CLIP model not loaded")
            return None
        
        try:
            import torch
            
            # Tokenize
            text_tokens = self.tokenizer([text]).to(self.device)
            
            # Get embedding
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)
                
                # Normalize
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Convert to list
            embedding = text_features.cpu().numpy().flatten().tolist()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error getting text embedding: {e}")
            return None
    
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
            Cosine similarity score (0-1)
        """
        try:
            arr1 = np.array(embedding1)
            arr2 = np.array(embedding2)
            
            # Normalize (should already be normalized, but just in case)
            arr1 = arr1 / np.linalg.norm(arr1)
            arr2 = arr2 / np.linalg.norm(arr2)
            
            # Compute cosine similarity
            similarity = np.dot(arr1, arr2)
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def are_visually_similar(
        self,
        embedding1: List[float],
        embedding2: List[float],
        threshold: Optional[float] = None
    ) -> Tuple[bool, float]:
        """
        Check if two images are visually similar.
        
        Args:
            embedding1: First image embedding
            embedding2: Second image embedding
            threshold: Similarity threshold (uses config default if not provided)
            
        Returns:
            Tuple of (is_similar, similarity_score)
        """
        threshold = threshold or settings.clip_similarity_threshold
        similarity = self.compute_similarity(embedding1, embedding2)
        
        return (similarity >= threshold, similarity)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings from this model."""
        if self.model is None:
            return 512  # Default for ViT-B-32
        
        # Model specific dimensions
        dims = {
            "ViT-B-32": 512,
            "ViT-B-16": 512,
            "ViT-L-14": 768,
        }
        
        return dims.get(self.model_name, 512)


class SimulatedCLIPClient:
    """
    Simulated CLIP client for testing without actual CLIP model.
    Returns random but consistent embeddings.
    """
    
    def __init__(self, embedding_dim: int = 512):
        """
        Initialize simulated CLIP client.
        
        Args:
            embedding_dim: Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self._embedding_cache = {}
        self._seed_counter = 0
        
        logger.info("Using simulated CLIP client")
    
    def get_image_embedding(self, frame: np.ndarray) -> List[float]:
        """
        Generate simulated embedding based on frame hash.
        
        Args:
            frame: Input frame
            
        Returns:
            Simulated embedding
        """
        # Create a simple hash from frame
        frame_hash = hash(frame.tobytes()[:1000])  # Use first 1000 bytes
        
        # Check cache
        if frame_hash in self._embedding_cache:
            return self._embedding_cache[frame_hash]
        
        # Generate deterministic random embedding
        np.random.seed(frame_hash % (2**31))
        embedding = np.random.randn(self.embedding_dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        embedding = embedding.tolist()
        
        # Cache it
        self._embedding_cache[frame_hash] = embedding
        
        return embedding
    
    def get_text_embedding(self, text: str) -> List[float]:
        """
        Generate simulated text embedding.
        
        Args:
            text: Input text
            
        Returns:
            Simulated embedding
        """
        text_hash = hash(text)
        
        if text_hash in self._embedding_cache:
            return self._embedding_cache[text_hash]
        
        np.random.seed(text_hash % (2**31))
        embedding = np.random.randn(self.embedding_dim).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        embedding = embedding.tolist()
        
        self._embedding_cache[text_hash] = embedding
        
        return embedding
    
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
    
    def are_visually_similar(
        self,
        embedding1: List[float],
        embedding2: List[float],
        threshold: Optional[float] = None
    ) -> Tuple[bool, float]:
        """Check visual similarity."""
        threshold = threshold or settings.clip_similarity_threshold
        similarity = self.compute_similarity(embedding1, embedding2)
        return (similarity >= threshold, similarity)
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim


def create_clip_client(
    use_simulation: bool = False,
    model_name: str = "ViT-B-32"
) -> CLIPClient | SimulatedCLIPClient:
    """
    Factory function to create CLIP client.
    
    Args:
        use_simulation: Force use of simulation
        model_name: CLIP model to use
        
    Returns:
        CLIPClient or SimulatedCLIPClient instance
    """
    if use_simulation:
        return SimulatedCLIPClient()
    
    try:
        client = CLIPClient(model_name=model_name)
        if client.model is None:
            logger.warning("CLIP model failed to load, using simulation")
            return SimulatedCLIPClient()
        return client
    except Exception as e:
        logger.warning(f"Failed to create CLIP client: {e}, using simulation")
        return SimulatedCLIPClient()
