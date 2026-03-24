"""
Processing Server for Drone Security Analyst Agent.
Handles background video processing and provides query interface.
"""

import asyncio
import logging
import sys
import signal
import threading
import queue
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List, Set
import time
from app.schemas import QueryResponse
from app.storage.postgres import create_postgres_manager
from app.storage.chroma import create_chroma_manager
from app.context.context_builder import create_context_builder
from app.rules.rule_engine import create_rule_engine
from app.agent.llm_agent import create_llm_agent
from app.vlm_client.clip_client import create_clip_client

logger = logging.getLogger(__name__)


class VideoProcessingQueue:
    """Thread-safe queue for video processing jobs."""
    
    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._queued: Set[str] = set()  # Track items currently in queue
        self._processing: Set[str] = set()
        self._processed: Set[str] = set()
        self._lock = threading.Lock()
    
    def add_video(self, video_path: str, drone_id: str) -> bool:
        """Add a video to the processing queue."""
        with self._lock:
            key = f"{drone_id}:{video_path}"
            # Check if anywhere in the pipeline
            if key in self._queued or key in self._processing or key in self._processed:
                return False
            
            self._queue.put((video_path, drone_id))
            self._queued.add(key)
            return True
    
    def get_video(self, timeout: float = 1.0) -> Optional[tuple]:
        """Get next video from queue."""
        try:
            video_path, drone_id = self._queue.get(timeout=timeout)
            with self._lock:
                key = f"{drone_id}:{video_path}"
                self._queued.discard(key)
                self._processing.add(key)
            return video_path, drone_id
        except queue.Empty:
            return None
    
    def mark_done(self, video_path: str, drone_id: str):
        """Mark a video as processed."""
        with self._lock:
            key = f"{drone_id}:{video_path}"
            self._processing.discard(key)
            self._processed.add(key)
    
    def get_status(self) -> Dict[str, Any]:
        """Get queue status."""
        with self._lock:
            return {
                "queued": self._queue.qsize(),
                "processing": len(self._processing),
                "processed": len(self._processed),
                "processing_list": list(self._processing)
            }


class ProcessingServer:
    """
    Background processing server that watches for new videos
    and processes them automatically.
    """
    
    def __init__(
        self,
        watch_dir: str = "data",
        simulated: bool = False,
        max_workers: int = 2
    ):
        """
        Initialize the processing server.
        
        Args:
            watch_dir: Directory to watch for drone video folders
            simulated: Use simulated components
            max_workers: Maximum parallel processing workers
        """
        self.watch_dir = Path(watch_dir)
        self.simulated = simulated
        self.max_workers = max_workers
        
        # State
        self._running = False
        self._video_queue = VideoProcessingQueue()
        self._workers: List[threading.Thread] = []
        self._scan_thread: Optional[threading.Thread] = None
        
        # Shared components (initialized once)
        self.postgres = None
        self.chroma = None
        self.clip_client = None
        
        logger.info(f"Processing server initialized, watching: {self.watch_dir}")
    
    def _init_shared_components(self):
        """Initialize shared storage and ML components."""
        logger.info("Initializing shared components...")
        self.postgres = create_postgres_manager(simulated=self.simulated)
        self.chroma = create_chroma_manager(simulated=self.simulated)
        self.clip_client = create_clip_client(use_simulation=self.simulated)
        logger.info("Shared components initialized")
    
    def _scan_for_videos(self):
        """Scan watch directory for new videos."""
        while self._running:
            try:
                # Look for drone_* directories
                for drone_dir in self.watch_dir.glob("drone_*"):
                    if not drone_dir.is_dir():
                        continue
                    
                    drone_id = drone_dir.name
                    
                    # Scan for all mp4 files (including video.mp4)
                    # This prevents duplicate adding and handles multiple files
                    for video_file in drone_dir.glob("*.mp4"):
                        if self._video_queue.add_video(str(video_file), drone_id):
                            logger.info(f"New video queued: {drone_id} - {video_file.name}")
                
                # Sleep before next scan
                time.sleep(5)
                
            except Exception as e:
                logger.error(f"Error scanning for videos: {e}")
                time.sleep(5)
    
    def _worker_loop(self, worker_id: int):
        """Worker loop for processing videos."""
        logger.info(f"Worker {worker_id} started")
        
        while self._running:
            try:
                # Get next video from queue
                result = self._video_queue.get_video(timeout=2.0)
                if result is None:
                    continue
                
                video_path, drone_id = result
                logger.info(f"Worker {worker_id} processing: {drone_id}")
                
                # Process the video
                asyncio.run(self._process_video(video_path, drone_id))
                
                # Mark as done
                self._video_queue.mark_done(video_path, drone_id)
                logger.info(f"Worker {worker_id} completed: {drone_id}")
                
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
    
    async def _process_video(self, video_path: str, drone_id: str):
        """Process a single video file."""
        # Import here to avoid circular imports
        from app.main import DroneSecurityPipeline
        
        try:
            pipeline = DroneSecurityPipeline(
                drone_id=drone_id,
                simulated=self.simulated,
                video_path=video_path
            )
            
            # Share storage components
            pipeline.postgres = self.postgres
            pipeline.chroma = self.chroma
            pipeline.clip_client = self.clip_client
            
            # Run processing (no query mode)
            await pipeline.run(max_frames=None, duration_seconds=None)
            
        except Exception as e:
            logger.error(f"Error processing {drone_id}: {e}")
    
    def start(self):
        """Start the processing server."""
        if self._running:
            logger.warning("Server already running")
            return
        
        logger.info("🚀 Starting processing server...")
        self._running = True
        
        # Initialize shared components
        self._init_shared_components()
        
        # Start directory scanner
        self._scan_thread = threading.Thread(target=self._scan_for_videos, daemon=True)
        self._scan_thread.start()
        
        # Start worker threads
        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker_loop, args=(i,), daemon=True)
            worker.start()
            self._workers.append(worker)
        
        logger.info(f"✅ Server started with {self.max_workers} workers")
    
    def stop(self):
        """Stop the processing server."""
        logger.info("🛑 Stopping processing server...")
        self._running = False
        
        # Wait for threads to finish
        if self._scan_thread:
            self._scan_thread.join(timeout=5)
        
        for worker in self._workers:
            worker.join(timeout=5)
        
        logger.info("Server stopped")
    
    def get_status(self) -> Dict[str, Any]:
        """Get server status."""
        return {
            "running": self._running,
            "watch_dir": str(self.watch_dir),
            "workers": self.max_workers,
            "queue": self._video_queue.get_status()
        }


class QueryPanel:
    """
    Standalone query interface that reads from existing database context.
    Can run independently of the processing server.
    """
    
    def __init__(self, simulated: bool = False):
        """
        Initialize query panel.
        
        Args:
            simulated: Use simulated components
        """
        self.simulated = simulated
        
        # Components
        self.postgres = None
        self.chroma = None
        self.context_builder = None
        self.rule_engine = None
        self.llm_agent = None
        self.clip_client = None
        
        self._initialized = False
    
    def initialize(self):
        """Initialize query panel components."""
        if self._initialized:
            return
        
        logger.info("Initializing query panel...")
        
        # Storage
        self.postgres = create_postgres_manager(simulated=self.simulated)
        self.chroma = create_chroma_manager(simulated=self.simulated)
        
        # CLIP client for similarity searches
        self.clip_client = create_clip_client(use_simulation=self.simulated)
        
        # Context builder
        self.context_builder = create_context_builder(simulated=self.simulated)
        
        # Rule engine (for accessing alerts)
        self.rule_engine = create_rule_engine(
            context_builder=self.context_builder,
            clip_client=self.clip_client,
            chroma_manager=self.chroma,
            simulated=self.simulated
        )
        
        # LLM agent
        self.llm_agent = create_llm_agent(simulated=self.simulated)
        
        self._initialized = True
        logger.info("Query panel initialized")
    
    async def query(self, query_text: str, drone_id: Optional[str] = None) -> QueryResponse:
        """
        Process a natural language query.
        
        Args:
            query_text: User query
            drone_id: Optional drone ID to filter by
            
        Returns:
            QueryResponse
        """
        if not self._initialized:
            self.initialize()
        
        # Get context as dict for LLM agent (needs dict, not string)
        # Build a context dict with zone information
        context = {
            "zone_context": {},
            "persons": {"present": False},
            "vehicles": {}
        }
        
        # Try to get context for the first active zone
        try:
            from app.config import ZONE_MAP
            for zone_name in ZONE_MAP.keys():
                zone_ctx = self.context_builder.get_context_for_rules(zone_name)
                if zone_ctx.get("persons", {}).get("present") or zone_ctx.get("vehicles"):
                    # Found an active zone, use its context
                    context["zone_context"] = {
                        "zone": zone_name,
                        "is_restricted": ZONE_MAP.get(zone_name, {}).get("restricted", False),
                        "is_night": False  # Could check actual time
                    }
                    context["persons"] = zone_ctx.get("persons", {"present": False})
                    context["vehicles"] = zone_ctx.get("vehicles", {})
                    break
        except Exception as e:
            logger.warning(f"Could not build zone context: {e}")
        
        # Get recent alerts from database (last 10)
        alerts = self.postgres.get_alerts(limit=10)
        
        # Get recent frames from database
        frames = []
        try:
            from datetime import timedelta
            # Query recent frames from PostgreSQL (no limit param)
            recent_frames = self.postgres.get_frames_by_time_range(
                start_time=datetime.now(timezone.utc) - timedelta(hours=1),
                end_time=datetime.now(timezone.utc)
            )
            # Limit manually
            frames = recent_frames[:50] if recent_frames else []
        except Exception as e:
            logger.warning(f"Could not fetch recent frames: {e}")
        
        # Process query with LLM
        response = self.llm_agent.process_query(
            query=query_text,
            context=context,
            alerts=alerts,
            frames=frames
        )
        
        return response
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        if not self._initialized:
            self.initialize()
        
        stats = {
            "initialized": self._initialized,
            "simulated": self.simulated
        }
        
        try:
            # Get counts from databases
            if self.chroma:
                stats["text_embeddings"] = self.chroma.text_collection.count()
                stats["image_embeddings"] = self.chroma.image_collection.count()
        except Exception as e:
            logger.warning(f"Could not get ChromaDB stats: {e}")
        
        try:
            if self.postgres:
                stats["alerts"] = len(self.postgres.get_alerts(limit=1000))
        except Exception as e:
            logger.warning(f"Could not get alert stats: {e}")
        
        return stats
    
    async def run_interactive(self):
        """Run interactive query session."""
        self.initialize()
        
        print("\n" + "="*60)
        print("🔍 DRONE SECURITY ANALYST - QUERY MODE")
        print("="*60)
        print("\nQuery the surveillance database.")
        print("Type 'stats' to see database statistics.")
        print("Type 'quit' to exit.")
        print("="*60 + "\n")
        
        # Show initial stats
        stats = self.get_stats()
        print(f"📊 Database Stats:")
        print(f"   Text embeddings: {stats.get('text_embeddings', 'N/A')}")
        print(f"   Image embeddings: {stats.get('image_embeddings', 'N/A')}")
        print(f"   Alerts: {stats.get('alerts', 'N/A')}")
        print()
        
        while True:
            try:
                query = input("🔍 Query: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                
                if query.lower() == 'stats':
                    stats = self.get_stats()
                    print(f"\n📊 Database Stats:")
                    for key, value in stats.items():
                        print(f"   {key}: {value}")
                    print()
                    continue
                
                if not query:
                    continue
                
                print("\n⏳ Processing query...")
                response = await self.query(query)
                
                print(f"\n📋 Response:\n{response.response}")
                
                if response.frames:
                    print(f"\n📷 Related frames: {', '.join(response.frames[:5])}")
                
                if response.alerts:
                    print(f"🚨 Related alerts: {', '.join(response.alerts[:5])}")
                
                print()
                
            except EOFError:
                break
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                logger.exception("Query error")
        
        print("\n👋 Goodbye!\n")


async def run_server_mode(watch_dir: str = "data", simulated: bool = False, max_workers: int = 2):
    """
    Run the processing server.
    
    Args:
        watch_dir: Directory to watch for videos
        simulated: Use simulated components
        max_workers: Number of worker threads
    """
    server = ProcessingServer(
        watch_dir=watch_dir,
        simulated=simulated,
        max_workers=max_workers
    )
    
    # Handle shutdown
    def signal_handler(sig, frame):
        print("\n\n🛑 Shutting down server...")
        server.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("\n" + "="*60)
    print("🖥️  DRONE SECURITY ANALYST - PROCESSING SERVER")
    print("="*60)
    print(f"\n📁 Watching directory: {watch_dir}")
    print(f"👷 Workers: {max_workers}")
    print(f"🎮 Mode: {'Simulated' if simulated else 'Real'}")
    print("\nServer will automatically process videos as they appear.")
    print("Press Ctrl+C to stop.")
    print("="*60 + "\n")
    
    server.start()
    
    # Keep server running and show status periodically
    try:
        while True:
            await asyncio.sleep(30)
            status = server.get_status()
            queue_status = status["queue"]
            print(f"📊 Status: Queued={queue_status['queued']}, Processing={queue_status['processing']}, Completed={queue_status['processed']}")
    except asyncio.CancelledError:
        server.stop()


async def run_query_mode(simulated: bool = False):
    """
    Run the query panel.
    
    Args:
        simulated: Use simulated components
    """
    panel = QueryPanel(simulated=simulated)
    await panel.run_interactive()


async def run_both_mode(
    watch_dir: str = "data",
    simulated: bool = False,
    max_workers: int = 2
):
    """
    Run both server and query panel.
    Server runs in background, query panel in foreground.
    
    Args:
        watch_dir: Directory to watch for videos
        simulated: Use simulated components
        max_workers: Number of worker threads
    """
    # Start processing server
    server = ProcessingServer(
        watch_dir=watch_dir,
        simulated=simulated,
        max_workers=max_workers
    )
    
    print("\n" + "="*60)
    print("🚁 DRONE SECURITY ANALYST - FULL MODE")
    print("="*60)
    print(f"\n📁 Processing videos from: {watch_dir}")
    print(f"👷 Background workers: {max_workers}")
    print("="*60 + "\n")
    
    server.start()
    
    # Give server time to initialize
    await asyncio.sleep(2)
    
    # Run query panel in foreground
    panel = QueryPanel(simulated=simulated)
    
    try:
        await panel.run_interactive()
    finally:
        server.stop()
