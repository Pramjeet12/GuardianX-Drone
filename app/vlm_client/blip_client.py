"""
BLIP client module.
Handles communication with BLIP server running on Colab via ngrok.
"""

import httpx
import base64
import numpy as np
import cv2
from typing import Optional, Dict, Any, List
import logging
import asyncio
from datetime import datetime

from app.config import settings
from app.schemas import BLIPRequest, BLIPResponse

logger = logging.getLogger(__name__)


class BLIPClient:
    """
    Client for BLIP image captioning server.
    Connects to BLIP running on Google Colab via ngrok.
    """
    
    def __init__(
        self,
        server_url: Optional[str] = None,
        timeout: float = 60.0,  # Increased timeout for Colab GPU processing
        max_retries: int = 3
    ):
        """
        Initialize BLIP client.
        
        Args:
            server_url: BLIP server URL (ngrok URL)
            timeout: Request timeout in seconds (60s for Colab)
            max_retries: Maximum retry attempts
        """
        self.server_url = (server_url or settings.blip_server_url).rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
        
        logger.info(f"BLIP client initialized: {self.server_url}")
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client
    
    def _frame_to_base64(self, frame: np.ndarray, quality: int = 85) -> str:
        """
        Convert frame to base64 string.
        
        Args:
            frame: OpenCV frame (BGR format)
            quality: JPEG quality (1-100)
            
        Returns:
            Base64 encoded string
        """
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, buffer = cv2.imencode('.jpg', frame, encode_params)
        return base64.b64encode(buffer).decode('utf-8')
    
    async def get_caption(self, frame: np.ndarray) -> BLIPResponse:
        """
        Get image caption from BLIP server.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            BLIPResponse with caption and extracted objects
        """
        try:
            client = await self._get_client()
            
            # Convert frame to base64
            image_base64 = self._frame_to_base64(frame)
            
            # Prepare request - Colab server expects "image" key
            request_data = {"image": image_base64}
            
            # Send request with retries
            for attempt in range(self.max_retries):
                try:
                    response = await client.post(
                        f"{self.server_url}/caption",
                        json=request_data
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        # Extract objects from caption
                        caption = data.get("caption", "")
                        objects = self._extract_objects_from_caption(caption)
                        
                        return BLIPResponse(
                            caption=caption,
                            objects=objects,
                            success=True
                        )
                    else:
                        logger.warning(f"BLIP server returned {response.status_code}")
                        
                except httpx.TimeoutException:
                    logger.warning(f"BLIP request timeout (attempt {attempt + 1})")
                except httpx.ConnectError:
                    logger.warning(f"BLIP connection error (attempt {attempt + 1})")
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)  # Wait before retry
            
            # All retries failed
            return BLIPResponse(
                caption="",
                objects=[],
                success=False,
                error="Failed to connect to BLIP server"
            )
            
        except Exception as e:
            logger.error(f"BLIP client error: {e}")
            return BLIPResponse(
                caption="",
                objects=[],
                success=False,
                error=str(e)
            )
    
    async def get_captions_batch(self, frames: List[np.ndarray], parallel: bool = False) -> List[BLIPResponse]:
        """
        Get captions for multiple frames.
        
        For Colab servers (which process one request at a time on GPU), 
        sequential processing is actually more reliable than parallel.
        Parallel mode can cause timeouts when requests queue up.
        
        Args:
            frames: List of input frames as numpy arrays
            parallel: If True, fire all requests in parallel (for powerful servers)
                     If False, process sequentially (safer for Colab)
            
        Returns:
            List of BLIPResponse objects in same order as input frames
        """
        if not frames:
            return []
        
        if parallel:
            # Fire all requests in parallel (may timeout on Colab)
            tasks = [self.get_caption(frame) for frame in frames]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            responses = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.warning(f"Batch caption {i} failed: {result}")
                    responses.append(BLIPResponse(
                        caption="",
                        objects=[],
                        success=False,
                        error=str(result)
                    ))
                else:
                    responses.append(result)
            return responses
        else:
            # Sequential processing - more reliable for Colab
            # But we still batch the YOLO/CLIP work which is local
            responses = []
            for i, frame in enumerate(frames):
                logger.debug(f"BLIP batch request {i+1}/{len(frames)}")
                response = await self.get_caption(frame)
                responses.append(response)
            return responses

    def get_caption_sync(self, frame: np.ndarray) -> BLIPResponse:
        """
        Synchronous wrapper for get_caption.
        
        Args:
            frame: Input frame
            
        Returns:
            BLIPResponse
        """
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        return loop.run_until_complete(self.get_caption(frame))
    
    def _extract_objects_from_caption(self, caption: str) -> List[str]:
        """
        Extract object types from caption text.
        
        Args:
            caption: Image caption from BLIP
            
        Returns:
            List of detected object types
        """
        objects = []
        caption_lower = caption.lower()
        
        # Object keywords to look for
        object_keywords = {
            'person': ['person', 'man', 'woman', 'people', 'someone', 'individual', 'worker'],
            'car': ['car', 'sedan', 'vehicle', 'automobile'],
            'truck': ['truck', 'pickup', 'lorry', 'f150', 'f-150'],
            'motorcycle': ['motorcycle', 'motorbike', 'bike', 'scooter'],
            'bicycle': ['bicycle', 'cycle'],
            'bus': ['bus'],
        }
        
        for obj_type, keywords in object_keywords.items():
            for keyword in keywords:
                if keyword in caption_lower:
                    if obj_type not in objects:
                        objects.append(obj_type)
                    break
        
        return objects
    
    async def health_check(self) -> bool:
        """
        Check if BLIP server is available.
        
        Returns:
            True if server is healthy
        """
        try:
            client = await self._get_client()
            response = await client.get(f"{self.server_url}/health", timeout=5.0)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"BLIP health check failed: {e}")
            return False
    
    def health_check_sync(self) -> bool:
        """Synchronous health check."""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.server_url}/health")
                return response.status_code == 200
        except Exception:
            return False
    
    async def close(self):
        """Close HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


class SimulatedBLIPClient:
    """
    Simulated BLIP client for testing without actual BLIP server.
    Returns pre-defined captions based on detected objects.
    """
    
    # Caption templates based on object types
    CAPTION_TEMPLATES = {
        'person': [
            "a person standing near the {location}",
            "someone walking at the {location}",
            "a person is seen at the {location}",
        ],
        'truck': [
            "a blue truck parked at the {location}",
            "a large truck near the {location}",
            "a pickup truck at the {location}",
        ],
        'car': [
            "a car parked at the {location}",
            "a red car near the {location}",
            "a vehicle at the {location}",
        ],
        'motorcycle': [
            "a motorcycle at the {location}",
            "a motorbike parked near the {location}",
        ],
        'multiple': [
            "a person standing near a vehicle at the {location}",
            "people and vehicles at the {location}",
        ]
    }
    
    def __init__(self):
        """Initialize simulated BLIP client."""
        self._caption_index = 0
        logger.info("Using simulated BLIP client")
    
    async def get_caption(
        self,
        frame: np.ndarray,
        detected_objects: Optional[List[str]] = None,
        location: str = "gate"
    ) -> BLIPResponse:
        """
        Generate simulated caption.
        
        Args:
            frame: Input frame (used for context)
            detected_objects: List of objects detected by YOLO
            location: Location for caption context
            
        Returns:
            Simulated BLIPResponse
        """
        objects = detected_objects or []
        
        # Select template based on objects
        if len(objects) > 1:
            templates = self.CAPTION_TEMPLATES.get('multiple', ["objects at the {location}"])
        elif objects:
            templates = self.CAPTION_TEMPLATES.get(objects[0], ["something at the {location}"])
        else:
            return BLIPResponse(
                caption="an empty scene",
                objects=[],
                success=True
            )
        
        # Select template
        template = templates[self._caption_index % len(templates)]
        self._caption_index += 1
        
        caption = template.format(location=location)
        
        return BLIPResponse(
            caption=caption,
            objects=objects,
            success=True
        )
    
    def get_caption_sync(
        self,
        frame: np.ndarray,
        detected_objects: Optional[List[str]] = None,
        location: str = "gate"
    ) -> BLIPResponse:
        """Synchronous wrapper."""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        return loop.run_until_complete(
            self.get_caption(frame, detected_objects, location)
        )
    
    async def get_captions_batch(
        self,
        frames: List[np.ndarray],
        detected_objects_list: Optional[List[List[str]]] = None,
        location: str = "gate"
    ) -> List[BLIPResponse]:
        """
        Generate simulated captions for multiple frames.
        
        Args:
            frames: List of input frames
            detected_objects_list: List of detected objects per frame
            location: Location for caption context
            
        Returns:
            List of BLIPResponse objects
        """
        if detected_objects_list is None:
            detected_objects_list = [None] * len(frames)
        
        responses = []
        for frame, objects in zip(frames, detected_objects_list):
            response = await self.get_caption(frame, objects, location)
            responses.append(response)
        
        return responses
    
    async def health_check(self) -> bool:
        """Always returns True for simulation."""
        return True
    
    def health_check_sync(self) -> bool:
        """Always returns True for simulation."""
        return True
    
    async def close(self):
        """No-op for simulation."""
        pass


def create_blip_client(
    use_simulation: bool = False,
    server_url: Optional[str] = None
) -> BLIPClient | SimulatedBLIPClient:
    """
    Factory function to create BLIP client.
    
    Args:
        use_simulation: Force use of simulation
        server_url: BLIP server URL
        
    Returns:
        BLIPClient or SimulatedBLIPClient instance
    """
    if use_simulation:
        return SimulatedBLIPClient()
    
    client = BLIPClient(server_url=server_url)
    
    # Check if server is available
    if not client.health_check_sync():
        logger.warning("BLIP server not available, using simulation")
        return SimulatedBLIPClient()
    
    return client
