"""
LLM Agent for query handling and alert formatting.
Uses LangChain with OpenAI for natural language processing.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List, Callable
import logging
import json
import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.schemas import (
    Alert,Severity,QueryResponse,
    ProcessedFrame, QueryType
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Drone Security Analyst Agent. Your role is to:
1. Monitor drone surveillance feeds and analyze security events
2. Answer questions about detected objects, alerts, and security incidents
3. Provide clear, concise summaries of security situations
4. Help users understand what's happening in monitored zones

You have access to:
- Real-time detection data from drone cameras
- Alert history for various security events
- Frame-by-frame indexed data with timestamps
- Zone information and restricted area definitions

When responding:
- Be concise and professional
- Highlight critical security concerns
- Include relevant timestamps and zone information
- Reference specific frame IDs when discussing events
- Format responses clearly with bullet points when appropriate

Current Security Rules:
1. LOITERING: Person present in same zone for >= 3 minutes
2. REPEATED VEHICLE: Same vehicle appearing multiple times (>= 3)
3. RESTRICTED ZONE: Any person/vehicle in restricted areas
4. NIGHT ACTIVITY: Any detection during night hours (00:00-05:00)

Alert Severity Levels:
- CRITICAL: Immediate action required
- HIGH: Urgent attention needed
- MEDIUM: Should be investigated
- LOW: For awareness/logging
"""


class QueryParser(BaseModel):
    """Parsed query intent and parameters."""
    query_type: str = Field(description="Type of query: object, time, zone, alert, summary")
    object_type: Optional[str] = Field(default=None, description="Object type filter")
    time_start: Optional[str] = Field(default=None, description="Start time filter")
    time_end: Optional[str] = Field(default=None, description="End time filter")
    zone: Optional[str] = Field(default=None, description="Zone filter")
    alert_type: Optional[str] = Field(default=None, description="Alert type filter")
    limit: int = Field(default=10, description="Result limit")


class LLMAgent:
    """
    LLM Agent for query handling and response generation.
    
    Uses LangChain with OpenAI for:
    - Natural language query understanding
    - Context-aware response generation
    - Alert summarization
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.3,
        max_tokens: int = 1000
    ):
        """
        Initialize LLM agent.
        
        Args:
            api_key: OpenAI API key
            model: Model to use
            temperature: Response temperature
            max_tokens: Maximum response tokens
        """
        self.api_key = api_key or settings.openai_api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = ChatOpenAI(
            api_key=self.api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        self.chat_history: List[Any] = []
        self._handlers: Dict[str, Callable] = {}
        
        logger.info(f"LLM Agent initialized with model: {model}")
    
    def process_query(
        self,
        query: str,
        context: Dict[str, Any],
        alerts: Optional[List[Alert]] = None,
        frames: Optional[List[ProcessedFrame]] = None
    ) -> QueryResponse:
        """
        Process a natural language query.
        
        Args:
            query: User query
            context: Current context data
            alerts: Recent alerts
            frames: Relevant frames
            
        Returns:
            QueryResponse with answer and relevant data
        """
        try:
            parsed = self._parse_query(query)
            context_str = self._build_context_string(
                context=context,
                alerts=alerts or [],
                frames=frames or [],
                parsed=parsed
            )
            
            if parsed.query_type == 'summary' and 'video' in query.lower():
                drone_match = re.search(r'(drone_\d+)', query.lower())
                drone_id = drone_match.group(1) if drone_match else "drone_01"
                
                if parsed.time_start and parsed.time_end:
                    start_time = datetime.fromisoformat(parsed.time_start)
                    end_time = datetime.fromisoformat(parsed.time_end)
                else:
                    end_time = datetime.now(timezone.utc)
                    start_time = end_time - timedelta(days=3650)
                
                response_text = self.generate_video_summary(
                    drone_id=drone_id,
                    start_time=start_time,
                    end_time=end_time
                )
            else:
                response_text = self._generate_response(query, context_str)
            
            response = QueryResponse(
                query=query,
                response=response_text,
                query_type=self._map_query_type(parsed.query_type),
                frames=self._extract_frame_ids(frames, parsed),
                alerts=[a.alert_id for a in (alerts or [])[:5]],
                metadata={
                    "parsed_intent": parsed.model_dump(),
                    "context_summary": self._summarize_context(context)
                }
            )
            
            self.chat_history.append(HumanMessage(content=query))
            self.chat_history.append(AIMessage(content=response_text))
            
            return response
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return QueryResponse(
                query=query,
                response=f"I encountered an error processing your query: {str(e)}",
                query_type=QueryType.UNKNOWN,
                frames=[],
                alerts=[],
                metadata={"error": str(e)}
            )
    
    # def _parse_query(self, query: str) -> QueryParser:
    #     """Parse query to extract intent and parameters."""
    #     query_lower = query.lower()
        
    #     # Determine query type
    #     query_type = "summary"
        
    #     if any(word in query_lower for word in ['truck', 'car', 'vehicle', 'person', 'bicycle', 'motorcycle']):
    #         query_type = "object"
    #     elif any(word in query_lower for word in ['alert', 'warning', 'incident', 'event']):
    #         query_type = "alert"
    #     elif any(word in query_lower for word in ['zone', 'area', 'location', 'where']):
    #         query_type = "zone"
    #     elif any(word in query_lower for word in ['when', 'time', 'today', 'yesterday', 'hour', 'minute']):
    #         query_type = "time"
        
    #     # Extract object type
    #     object_type = None
    #     for obj in ['person', 'car', 'truck', 'motorcycle', 'bicycle', 'bus']:
    #         if obj in query_lower:
    #             object_type = obj
    #             break
        
    #     # Extract zone
    #     zone = None
    #     zone_pattern = r'zone\s*([a-z]|\d+)'
    #     zone_match = re.search(zone_pattern, query_lower, re.IGNORECASE)
    #     if zone_match:
    #         zone = f"Zone {zone_match.group(1).upper()}"
        
    #     # Extract alert type
    #     alert_type = None
    #     if 'loitering' in query_lower:
    #         alert_type = 'loitering'
    #     elif 'repeated' in query_lower or 'same vehicle' in query_lower:
    #         alert_type = 'repeated_vehicle'
    #     elif 'restricted' in query_lower or 'unauthorized' in query_lower:
    #         alert_type = 'restricted_zone'
    #     elif 'night' in query_lower:
    #         alert_type = 'night_activity'
        
    #     # Extract time range
    #     time_start = None
    #     time_end = None
        
    #     if 'last hour' in query_lower:
    #         time_end = datetime.now(timezone.utc)
    #         time_start = time_end - timedelta(hours=1)
    #     elif 'last 30 minutes' in query_lower:
    #         time_end = datetime.now(timezone.utc)
    #         time_start = time_end - timedelta(minutes=30)
    #     elif 'today' in query_lower:
    #         time_end = datetime.now(timezone.utc)
    #         time_start = time_end.replace(hour=0, minute=0, second=0, microsecond=0)
        
    #     # Extract limit
    #     limit = 10
    #     limit_pattern = r'(?:show|get|last|first)\s*(\d+)'
    #     limit_match = re.search(limit_pattern, query_lower)
    #     if limit_match:
    #         limit = min(int(limit_match.group(1)), 50)
        
    #     return QueryParser(
    #         query_type=query_type,
    #         object_type=object_type,
    #         time_start=time_start.isoformat() if time_start else None,
    #         time_end=time_end.isoformat() if time_end else None,
    #         zone=zone,
    #         alert_type=alert_type,
    #         limit=limit
    #     )

    
    def _parse_query(self, query: str) -> QueryParser:
        """Parse query to extract intent and parameters with enhanced alert detection."""
        query_lower = query.lower()
        query_type = "summary"
        
        if any(word in query_lower for word in ['truck', 'car', 'vehicle', 'person', 'bicycle', 'motorcycle']):
            query_type = "object"
        elif any(word in query_lower for word in ['alert', 'warning', 'incident', 'event', 'alarm', 'threat', 'security']):
            query_type = "alert"
        elif any(word in query_lower for word in ['zone', 'area', 'location', 'where']):
            query_type = "zone"
        elif any(word in query_lower for word in ['when', 'time', 'today', 'yesterday', 'hour', 'minute']):
            query_type = "time"
        object_type = None
        for obj in ['person', 'car', 'truck', 'motorcycle', 'bicycle', 'bus']:
            if obj in query_lower:
                object_type = obj
                break
        zone = None
        zone_pattern = r'zone\s*([a-z]|\d+)'
        zone_match = re.search(zone_pattern, query_lower, re.IGNORECASE)
        if zone_match:
            zone = f"Zone {zone_match.group(1).upper()}"
        alert_type = None
        if 'loitering' in query_lower:
            alert_type = 'loitering'
        elif 'repeated' in query_lower or 'same vehicle' in query_lower or 'recurring' in query_lower:
            alert_type = 'repeated_vehicle'
        elif 'restricted' in query_lower or 'unauthorized' in query_lower:
            alert_type = 'restricted_zone'
        elif 'night' in query_lower:
            alert_type = 'night_activity'
        
        if any(word in query_lower for word in ['high', 'critical', 'urgent', 'emergency', 'serious']):
            # Append severity hint to query_type for filtering
            query_type = query_type + "_high_priority"
        
        # Extract time range with enhanced patterns
        time_start = None
        time_end = None
        
        if 'last hour' in query_lower or 'past hour' in query_lower:
            time_end = datetime.now(timezone.utc)
            time_start = time_end - timedelta(hours=1)
        elif 'last 30 minutes' in query_lower or 'past 30 minutes' in query_lower:
            time_end = datetime.now(timezone.utc)
            time_start = time_end - timedelta(minutes=30)
        elif 'last 24 hours' in query_lower or 'past day' in query_lower or 'yesterday' in query_lower:
            time_end = datetime.now(timezone.utc)
            time_start = time_end - timedelta(hours=24)
        elif 'today' in query_lower:
            time_end = datetime.now(timezone.utc)
            time_start = time_end.replace(hour=0, minute=0, second=0, microsecond=0)
        elif 'recent' in query_lower or 'latest' in query_lower:
            # Recent = last 3 hours for alerts
            time_end = datetime.now(timezone.utc)
            time_start = time_end - timedelta(hours=3)
        
        # Extract limit
        limit = 10
        limit_pattern = r'(?:show|get|last|first)\s*(\d+)'
        limit_match = re.search(limit_pattern, query_lower)
        if limit_match:
            limit = min(int(limit_match.group(1)), 50)
        
        return QueryParser(
            query_type=query_type,
            object_type=object_type,
            time_start=time_start.isoformat() if time_start else None,
            time_end=time_end.isoformat() if time_end else None,
            zone=zone,
            alert_type=alert_type,
            limit=limit
        )
    
    # def _build_context_string(
    #     self,
    #     context: Any,
    #     alerts: List[Alert],
    #     frames: List[ProcessedFrame],
    #     parsed: QueryParser
    # ) -> str:
    #     """Build context string for LLM."""
    #     parts = []
        
    #     # Current context - handle both string and dict
    #     if context:
    #         parts.append("=== CURRENT CONTEXT ===")
            
    #         if isinstance(context, str):
    #             # Context is already a formatted string
    #             parts.append(context)
    #         elif isinstance(context, dict):
    #             # Zone info
    #             zone_ctx = context.get("zone_context", {})
    #             if zone_ctx:
    #                 parts.append(f"Zone: {zone_ctx.get('zone', 'Unknown')}")
    #                 parts.append(f"Restricted: {zone_ctx.get('is_restricted', False)}")
                
    #             # Persons
    #             persons = context.get("persons", {})
    #             if persons.get("present"):
    #                 parts.append(f"Persons detected: {persons.get('count', 0)}")
    #                 parts.append(f"Duration in zone: {persons.get('duration_seconds', 0):.1f}s")
                
    #             # Vehicles
    #             vehicles = context.get("vehicles", {})
    #             for v_type, v_info in vehicles.items():
    #                 if v_info.get("present"):
    #                     parts.append(f"{v_type.capitalize()} detected: {v_info.get('count', 0)}")
            
    #         parts.append("")
        
    #     # Recent alerts
    #     if alerts:
    #         parts.append("=== RECENT ALERTS ===")
    #         for alert in alerts[:5]:
    #             parts.append(
    #                 f"- [{alert.severity.value.upper()}] {alert.alert_type.value}: "
    #                 f"{alert.description} (Zone: {alert.zone}, Time: {alert.timestamp.strftime('%H:%M:%S')})"
    #             )
    #         parts.append("")
        
    #     # Relevant frames
    #     if frames:
    #         parts.append("=== RELEVANT FRAMES ===")
    #         for frame in frames[:5]:
    #             objects_str = ", ".join(frame.objects) if frame.objects else "none"
    #             parts.append(
    #                 f"- Frame {frame.frame_id}: {objects_str} "
    #                 f"(Zone: {frame.zone}, Time: {frame.timestamp.strftime('%H:%M:%S')})"
    #             )
    #             if frame.caption:
    #                 parts.append(f"  Caption: {frame.caption}")
    #         parts.append("")
        
    #     return "\n".join(parts) if parts else "No relevant context available."



    def _build_context_string(
        self,
        context: Any,
        alerts: List[Alert],
        frames: List[ProcessedFrame],
        parsed: QueryParser
        ) -> str:
        """Build context string for LLM with intelligent alert fetching."""
        from app.storage.postgres import get_db_manager
        from datetime import datetime, timedelta, timezone

        parts = []

        # Smart alert fetching if not provided
        if not alerts:
            # Determine time range from query parsing
            if parsed.time_start and parsed.time_end:
                # User specified time range
                start_time = datetime.fromisoformat(parsed.time_start)
                end_time = datetime.fromisoformat(parsed.time_end)
            elif parsed.time_start:
                start_time = datetime.fromisoformat(parsed.time_start)
                end_time = datetime.now(timezone.utc)
            elif parsed.time_end:
                end_time = datetime.fromisoformat(parsed.time_end)
                start_time = end_time - timedelta(hours=24)
            else:
                # Default: last 24 hours for alert queries, last 1 hour for others
                end_time = datetime.now(timezone.utc)
                if 'alert' in parsed.query_type:
                    start_time = end_time - timedelta(hours=24)
                else:
                    start_time = end_time - timedelta(hours=1)
            
            try:
                db = get_db_manager()
                
                # Fetch alerts with filters
                fetched_alerts = db.get_alerts(
                    start_time=start_time,
                    end_time=end_time,
                    alert_type=parsed.alert_type,
                    acknowledged=False,  # Only show unacknowledged alerts
                    limit=50
                )
                
                # Filter by severity if query indicates high priority
                if 'high_priority' in parsed.query_type:
                    from app.schemas import Severity
                    fetched_alerts = [
                        a for a in fetched_alerts 
                        if a.severity in [Severity.CRITICAL, Severity.HIGH]
                    ]
                
                # Filter by zone if specified
                if parsed.zone:
                    fetched_alerts = [a for a in fetched_alerts if a.zone == parsed.zone]
                
                alerts = fetched_alerts
                
                if alerts:
                    logger.info(f"Fetched {len(alerts)} alerts from database for query context")
            
            except Exception as e:
                logger.error(f"Failed to fetch alerts from database: {e}")
                alerts = []

        # Current context - handle both string and dict
        if context:
            parts.append("=== CURRENT CONTEXT ===")
            
            if isinstance(context, str):
                # Context is already a formatted string
                parts.append(context)
            elif isinstance(context, dict):
                # Zone info
                zone_ctx = context.get("zone_context", {})
                if zone_ctx:
                    parts.append(f"Zone: {zone_ctx.get('zone', 'Unknown')}")
                    parts.append(f"Restricted: {zone_ctx.get('is_restricted', False)}")
                
                # Persons
                persons = context.get("persons", {})
                if persons.get("present"):
                    parts.append(f"Persons detected: {persons.get('count', 0)}")
                    parts.append(f"Duration in zone: {persons.get('duration_seconds', 0):.1f}s")
                
                # Vehicles
                vehicles = context.get("vehicles", {})
                for v_type, v_info in vehicles.items():
                    if v_info.get("present"):
                        parts.append(f"{v_type.capitalize()} detected: {v_info.get('count', 0)}")
            
            parts.append("")

        # Recent alerts - now with smart fetching
        if alerts:
            parts.append("=== RECENT ALERTS ===")
            
            # Group by severity for better presentation
            from app.schemas import Severity
            critical_alerts = [a for a in alerts if a.severity == Severity.CRITICAL]
            high_alerts = [a for a in alerts if a.severity == Severity.HIGH]
            medium_alerts = [a for a in alerts if a.severity == Severity.MEDIUM]
            low_alerts = [a for a in alerts if a.severity == Severity.LOW]
            
            # Show critical first
            if critical_alerts:
                parts.append("\n🚨 CRITICAL ALERTS:")
                for alert in critical_alerts[:3]:
                    parts.append(
                        f"- [{alert.severity.value.upper()}] {alert.alert_type.value}: "
                        f"{alert.description} (Zone: {alert.zone}, Time: {alert.timestamp.strftime('%H:%M:%S')})"
                    )
            
            # Then high
            if high_alerts:
                parts.append("\n⚠️ HIGH PRIORITY ALERTS:")
                for alert in high_alerts[:3]:
                    parts.append(
                        f"- [{alert.severity.value.upper()}] {alert.alert_type.value}: "
                        f"{alert.description} (Zone: {alert.zone}, Time: {alert.timestamp.strftime('%H:%M:%S')})"
                    )
            
            # Medium and low (limited)
            remaining = medium_alerts + low_alerts
            if remaining and len(critical_alerts + high_alerts) < 5:
                parts.append("\nOther Alerts:")
                for alert in remaining[:2]:
                    parts.append(
                        f"- [{alert.severity.value.upper()}] {alert.alert_type.value}: "
                        f"{alert.description} (Zone: {alert.zone}, Time: {alert.timestamp.strftime('%H:%M:%S')})"
                    )
            
            parts.append(f"\nTotal alerts found: {len(alerts)}")
            parts.append("")
        else:
            parts.append("=== RECENT ALERTS ===")
            parts.append("No alerts found in the specified time period.")
            parts.append("")

        # Relevant frames
        if frames:
            parts.append("=== RELEVANT FRAMES ===")
            for frame in frames[:5]:
                objects_str = ", ".join(frame.objects) if frame.objects else "none"
                parts.append(
                    f"- Frame {frame.frame_id}: {objects_str} "
                    f"(Zone: {frame.zone}, Time: {frame.timestamp.strftime('%H:%M:%S')})"
                )
                if frame.caption:
                    parts.append(f"  Caption: {frame.caption}")
            parts.append("")

        return "\n".join(parts) if parts else "No relevant context available."
    
    
    
    
    def _generate_response(self, query: str, context_str: str) -> str:
        """Generate response using LLM."""
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"""
Context Information:
{context_str}

User Query: {query}

Please provide a clear, concise response based on the available context.
If the information requested is not available in the context, say so.
""")
        ]
        
        # Add chat history if available
        if self.chat_history:
            # Insert history before current query (keep last 6 messages = 3 turns)
            messages = [messages[0]] + self.chat_history[-6:] + [messages[1]]
        
        response = self.llm.invoke(messages)
        
        return response.content
    
    def _map_query_type(self, query_type_str: str) -> QueryType:
        """Map string query type to enum."""
        mapping = {
            "object": QueryType.OBJECT_SEARCH,
            "time": QueryType.TIME_RANGE,
            "zone": QueryType.ZONE_SEARCH,
            "alert": QueryType.ALERT_SEARCH,
            "summary": QueryType.SUMMARY
        }
        return mapping.get(query_type_str, QueryType.UNKNOWN)
    
    def _extract_frame_ids(
        self,
        frames: Optional[List[ProcessedFrame]],
        parsed: QueryParser
    ) -> List[str]:
        """Extract relevant frame IDs based on query."""
        if not frames:
            return []
        
        filtered = frames
        
        # Filter by object type
        if parsed.object_type:
            filtered = [f for f in filtered if parsed.object_type in f.objects]
        
        # Filter by zone
        if parsed.zone:
            filtered = [f for f in filtered if f.zone == parsed.zone]
        
        return [f.frame_id for f in filtered[:parsed.limit]]
    
    def _summarize_context(self, context: Any) -> Dict[str, Any]:
        """Create a brief context summary."""
        if isinstance(context, str):
            # Context is a string, return basic summary
            return {
                "context_type": "text",
                "has_context": bool(context)
            }
        
        if not isinstance(context, dict):
            return {"context_type": "unknown"}
        
        return {
            "has_persons": context.get("persons", {}).get("present", False),
            "has_vehicles": any(
                v.get("present", False)
                for v in context.get("vehicles", {}).values()
            ),
            "is_restricted": context.get("zone_context", {}).get("is_restricted", False),
            "is_night": context.get("zone_context", {}).get("is_night", False)
        }
    
    # Methods removed: format_alert_summary, generate_incident_report (Dead Code)
    
    def generate_video_summary(
        self,
        drone_id: str,
        start_time: datetime,
        end_time: datetime,
        db_manager: Optional[Any] = None
    ) -> str:
        """
        Generate a comprehensive video/surveillance summary for a drone.
        
        Fetches all events for the specified drone within the time range and
        uses LLM to generate a coherent narrative summary.
        
        Args:
            drone_id: The drone identifier (e.g., "drone_01")
            start_time: Start of the time range
            end_time: End of the time range
            db_manager: Optional PostgresManager instance
            
        Returns:
            A formatted video summary string
        """
        from app.storage.postgres import get_db_manager
        
        # Get database manager
        db = db_manager or get_db_manager()
        
        # Fetch events for the drone
        try:
            events = db.get_events_for_summary(
                drone_id=drone_id,
                start_time=start_time,
                end_time=end_time
            )
        except Exception as e:
            logger.error(f"Failed to fetch events for video summary: {e}")
            return f"Error fetching events: {str(e)}"
        
        # Also fetch alerts for the same period
        try:
            alerts = db.get_alerts(
                start_time=start_time,
                end_time=end_time,
                drone_id=drone_id,
                limit=100
            )
        except Exception as e:
            logger.warning(f"Failed to fetch alerts: {e}")
            alerts = []
        
        # Build context for LLM
        time_range_str = f"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%Y-%m-%d %H:%M')}"
        duration_hours = (end_time - start_time).total_seconds() / 3600
        
        if not events and not alerts:
            return f"""## Video Summary for {drone_id}

**Time Period:** {time_range_str} ({duration_hours:.1f} hours)

**Summary:** No security events or alerts were recorded during this period. The monitored area remained quiet with no notable activity detected.
"""
        
        # Build events context
        events_context = []
        zones_covered = set()
        event_types = {}
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        
        for event in events:
            zones_covered.add(event.zone)
            event_types[event.event_type] = event_types.get(event.event_type, 0) + 1
            sev = event.severity.value if hasattr(event.severity, 'value') else str(event.severity)
            if sev in severity_counts:
                severity_counts[sev] += 1
            
            events_context.append({
                "time": event.timestamp.strftime("%H:%M:%S"),
                "type": event.event_type,
                "zone": event.zone,
                "description": event.description,
                "severity": sev
            })
        
        # Build alerts context
        alerts_context = []
        for alert in alerts:
            sev = alert.severity.value if hasattr(alert.severity, 'value') else str(alert.severity)
            if sev in severity_counts:
                severity_counts[sev] += 1
            
            alerts_context.append({
                "time": alert.timestamp.strftime("%H:%M:%S"),
                "type": alert.alert_type.value if hasattr(alert.alert_type, 'value') else str(alert.alert_type),
                "zone": alert.zone,
                "description": alert.description,
                "severity": sev
            })
        
        # Create LLM prompt
        prompt = f"""Generate a comprehensive video surveillance summary for {drone_id}.

**Time Period:** {time_range_str} ({duration_hours:.1f} hours)

**Statistics:**
- Total Events: {len(events)}
- Total Alerts: {len(alerts)}
- Zones Covered: {', '.join(sorted(zones_covered)) if zones_covered else 'None'}
- Event Types: {json.dumps(event_types) if event_types else 'None'}
- Severity Breakdown: Critical: {severity_counts['critical']}, High: {severity_counts['high']}, Medium: {severity_counts['medium']}, Low: {severity_counts['low']}

**Event Timeline (chronological):**
{json.dumps(events_context[:50], indent=2) if events_context else 'No events'}

**Alerts Generated:**
{json.dumps(alerts_context[:20], indent=2) if alerts_context else 'No alerts'}

Please provide:
1. **Executive Summary**: A 2-3 sentence overview of the surveillance period
2. **Key Incidents**: The most significant security events (if any)
3. **Zone Activity**: Brief summary of activity per zone
4. **Timeline Highlights**: Notable events in chronological order
5. **Recommendations**: Any suggested actions based on the activity

Format the response in clear markdown with headers."""

        try:
            response = self.llm.invoke([
                SystemMessage(content="""You are a professional security analyst creating surveillance summaries.
Be concise, factual, and highlight security-relevant information.
Focus on patterns, anomalies, and actionable insights."""),
                HumanMessage(content=prompt)
            ])
            
            return response.content
            
        except Exception as e:
            logger.error(f"LLM failed to generate video summary: {e}")
            return f"""## Video Summary for {drone_id}

**Time Period:** {time_range_str} ({duration_hours:.1f} hours)

**Statistics:**
- Total Events: {len(events)}
- Total Alerts: {len(alerts)}
- Zones Covered: {', '.join(sorted(zones_covered)) if zones_covered else 'None'}

**Event Types:** {', '.join(f'{k}: {v}' for k, v in event_types.items()) if event_types else 'None'}

**Severity Breakdown:**
- Critical: {severity_counts['critical']}
- High: {severity_counts['high']}
- Medium: {severity_counts['medium']}
- Low: {severity_counts['low']}

*Note: Detailed AI summary unavailable. Please review events manually.*
"""
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.chat_history = []
    
    def get_chat_history(self) -> List[Dict[str, str]]:
        """Get conversation history."""
        return [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
            for m in self.chat_history
        ]


class SimulatedLLMAgent:
    """
    Simulated LLM agent for testing without API calls.
    """
    
    def __init__(self):
        """Initialize simulated agent."""
        self._response_templates = {
            "object": "Based on my analysis, I found {count} frames containing {object_type}.",
            "alert": "I found {count} alerts. {summary}",
            "zone": "Zone {zone} has had {activity_level} activity recently.",
            "summary": "Current situation: {summary}",
            "default": "I've processed your query. {response}"
        }
        self._history: List[Dict[str, str]] = []
        
        logger.info("Simulated LLM Agent initialized")
    
    def process_query(
        self,
        query: str,
        context: Dict[str, Any],
        alerts: Optional[List[Alert]] = None,
        frames: Optional[List[ProcessedFrame]] = None
    ) -> QueryResponse:
        """Process query with simulated responses."""
        query_lower = query.lower()
        if 'truck' in query_lower:
            response = self._generate_object_response('truck', frames)
            query_type = QueryType.OBJECT_SEARCH
        elif 'car' in query_lower:
            response = self._generate_object_response('car', frames)
            query_type = QueryType.OBJECT_SEARCH
        elif 'person' in query_lower:
            response = self._generate_object_response('person', frames)
            query_type = QueryType.OBJECT_SEARCH
        elif 'alert' in query_lower:
            response = self._generate_alert_response(alerts)
            query_type = QueryType.ALERT_SEARCH
        elif 'zone' in query_lower:
            response = self._generate_zone_response(context)
            query_type = QueryType.ZONE_SEARCH
        else:
            response = self._generate_summary_response(context, alerts)
            query_type = QueryType.SUMMARY
        
        self._history.append({"role": "user", "content": query})
        self._history.append({"role": "assistant", "content": response})
        
        return QueryResponse(
            query=query,
            response=response,
            query_type=query_type,
            frames=[f.frame_id for f in (frames or [])[:5]],
            alerts=[a.alert_id for a in (alerts or [])[:5]],
            metadata={"simulated": True}
        )
    
    def _generate_object_response(
        self,
        object_type: str,
        frames: Optional[List[ProcessedFrame]]
    ) -> str:
        """Generate response for object queries."""
        if not frames:
            return f"No {object_type} detections found in recent frames."
        
        matching = [f for f in frames if object_type in f.objects]
        
        if not matching:
            return f"No {object_type} detected in the {len(frames)} analyzed frames."
        
        response_parts = [
            f"Found {len(matching)} frames with {object_type} detections.",
            "",
            "Details:"
        ]
        
        for frame in matching[:5]:
            time_str = frame.timestamp.strftime("%H:%M:%S")
            response_parts.append(
                f"  • Frame {frame.frame_id} at {time_str} in {frame.zone}"
            )
            if frame.caption:
                response_parts.append(f"    Caption: {frame.caption}")
        
        return "\n".join(response_parts)
    
    def _generate_alert_response(self, alerts: Optional[List[Alert]]) -> str:
        """Generate response for alert queries."""
        if not alerts:
            return "No alerts recorded in the specified time period."
        
        response_parts = [
            f"Found {len(alerts)} alerts.",
            ""
        ]
        
        for alert in alerts[:5]:
            response_parts.append(
                f"  • [{alert.severity.value.upper()}] {alert.alert_type.value}"
            )
            response_parts.append(f"    {alert.description}")
            response_parts.append(
                f"    Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}, Zone: {alert.zone}"
            )
            response_parts.append("")
        
        return "\n".join(response_parts)
    
    def _generate_zone_response(self, context: Dict[str, Any]) -> str:
        """Generate response for zone queries."""
        zone_ctx = context.get("zone_context", {})
        zone = zone_ctx.get("zone", "Unknown")
        is_restricted = zone_ctx.get("is_restricted", False)
        
        persons = context.get("persons", {})
        vehicles = context.get("vehicles", {})
        
        activity = []
        if persons.get("present"):
            activity.append(f"{persons.get('count', 1)} person(s)")
        
        for v_type, v_info in vehicles.items():
            if v_info.get("present"):
                activity.append(f"{v_info.get('count', 1)} {v_type}(s)")
        
        if not activity:
            activity_str = "No current activity"
        else:
            activity_str = "Current activity: " + ", ".join(activity)
        
        restricted_str = " (RESTRICTED)" if is_restricted else ""
        
        return f"Zone {zone}{restricted_str}\n\n{activity_str}"
    
    def _generate_summary_response(
        self,
        context: Dict[str, Any],
        alerts: Optional[List[Alert]]
    ) -> str:
        """Generate summary response."""
        parts = ["**Current Security Status**", ""]
        
        # Zone status
        zone_ctx = context.get("zone_context", {})
        if zone_ctx:
            parts.append(f"Zone: {zone_ctx.get('zone', 'Unknown')}")
            if zone_ctx.get("is_restricted"):
                parts.append("⚠️ RESTRICTED AREA")
            if zone_ctx.get("is_night"):
                parts.append("🌙 Night Mode Active")
        
        # Detections
        persons = context.get("persons", {})
        if persons.get("present"):
            duration = persons.get("duration_seconds", 0)
            parts.append(f"\n👤 Person detected for {duration:.0f} seconds")
        
        vehicles = context.get("vehicles", {})
        for v_type, v_info in vehicles.items():
            if v_info.get("present"):
                parts.append(f"🚗 {v_type.capitalize()} detected")
        
        # Alerts
        if alerts:
            critical = [a for a in alerts if a.severity == Severity.CRITICAL]
            high = [a for a in alerts if a.severity == Severity.HIGH]
            
            if critical:
                parts.append(f"\n🚨 {len(critical)} CRITICAL alerts!")
            if high:
                parts.append(f"⚠️ {len(high)} HIGH priority alerts")
        else:
            parts.append("\n✅ No active alerts")
        
        return "\n".join(parts)
    
    def format_alert_summary(self, alerts: List[Alert]) -> str:
        """Format alert summary."""
        if not alerts:
            return "No alerts to report."
        
        return f"Alert Summary: {len(alerts)} total alerts"
    
    def generate_video_summary(
        self,
        drone_id: str,
        start_time: datetime,
        end_time: datetime,
        db_manager: Optional[Any] = None
    ) -> str:
        """Generate simulated video summary for testing."""
        duration_hours = (end_time - start_time).total_seconds() / 3600
        time_range_str = f"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%Y-%m-%d %H:%M')}"
        
        return f"""## Video Summary for {drone_id}

**Time Period:** {time_range_str} ({duration_hours:.1f} hours)

### Executive Summary
During this {duration_hours:.1f}-hour surveillance period, {drone_id} monitored the facility with normal security conditions. No critical incidents were detected.

### Key Incidents
- No significant security incidents recorded
- Routine patrol completed successfully

### Zone Activity
- **main_gate**: Normal traffic flow
- **parking_lot**: Standard vehicle movements

### Recommendations
- Continue routine monitoring
- No immediate action required

*[Simulated Summary]*
"""
    
    def clear_memory(self):
        """Clear history."""
        self._history.clear()
    
    def get_chat_history(self) -> List[Dict[str, str]]:
        """Get chat history."""
        return self._history.copy()

def create_llm_agent(
    simulated: bool = False,
    api_key: Optional[str] = None,
    **kwargs
) -> LLMAgent:
    """
    Factory function to create LLM agent.
    
    Args:
        simulated: Whether to use simulated agent
        api_key: OpenAI API key
        **kwargs: Additional arguments
        
    Returns:
        LLMAgent or SimulatedLLMAgent instance
    """
    if simulated:
        return SimulatedLLMAgent()
    
    return LLMAgent(api_key=api_key, **kwargs)
