"""
Scheduler Integration Module - Connects user_id, request_id with vLLM scheduling queue

Features:
1. Register user_id <-> request_id mapping when request enters scheduling queue
2. Provide API to query running requests and their user info
3. Apply priority during scheduling decisions

Integration Method:
- Import and call functions in this module from vLLM's LLMEngine or Scheduler
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Any, Tuple
from collections import defaultdict, deque
from enum import Enum

from vllm.logger import init_logger

logger = init_logger(__name__)


# ============================================
# Request State Enum
# ============================================

class RequestState(Enum):
    """Request State"""
    WAITING = "waiting"       # In waiting queue
    RUNNING = "running"       # Running inference
    SWAPPED = "swapped"       # Swapped to CPU
    COMPLETED = "completed"   # Completed
    ABORTED = "aborted"       # Aborted


# ============================================
# Request Tracking Info
# ============================================

@dataclass
class TrackedRequest:
    """Tracked Request Info"""
    request_id: str                      # vLLM generated request_id (e.g., cmpl-xxx)
    user_id: str                         # Client provided user_id
    arrival_time: float                  # Arrival time
    state: RequestState                  # Current state
    
    # Sequence info
    seq_ids: Set[int] = field(default_factory=set)  # Associated sequence IDs
    
    # Scheduling info
    priority: Optional[int] = None       # Priority (1=LOW, 2=MEDIUM, 3=HIGH)
    scheduled_time: Optional[float] = None  # Inference start time
    completed_time: Optional[float] = None  # Completion time
    
    # Resource usage
    kv_blocks_allocated: int = 0         # Allocated KV blocks
    prompt_tokens: int = 0               # Prompt tokens
    output_tokens: int = 0               # Output tokens
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "state": self.state.value,
            "priority": self.priority,
            "arrival_time": self.arrival_time,
            "scheduled_time": self.scheduled_time,
            "completed_time": self.completed_time,
            "kv_blocks_allocated": self.kv_blocks_allocated,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "seq_ids": list(self.seq_ids),
        }


# ============================================
# Global Request Tracker
# ============================================

class RequestTracker:
    """
    Global Request Tracker
    
    Tracks all request states and maintains the following mappings:
    - request_id <-> user_id
    - request_id <-> seq_ids
    - user_id -> [request_ids]
    """
    
    def __init__(self, max_history: int = 10000):
        self._lock = threading.RLock()
        
        # request_id -> TrackedRequest
        self._requests: Dict[str, TrackedRequest] = {}
        
        # user_id -> Set[request_id] (active requests)
        self._user_active_requests: Dict[str, Set[str]] = defaultdict(set)
        
        # seq_id -> request_id
        self._seq_to_request: Dict[int, str] = {}
        
        # History records
        self._completed_requests: deque = deque(maxlen=max_history)
        
        # Statistics
        self._stats = {
            "total_requests": 0,
            "completed_requests": 0,
            "aborted_requests": 0,
        }
    
    # ==========================================
    # Request Lifecycle Management
    # ==========================================
    
    def on_request_arrival(
        self,
        request_id: str,
        user_id: Optional[str] = None,
        prompt_tokens: int = 0,
        priority: Optional[int] = None,
    ) -> TrackedRequest:
        """
        Called when request arrives
        
        Args:
            request_id: vLLM generated request_id
            user_id: Client provided user_id
            prompt_tokens: Prompt token count
            priority: Priority (from PAA)
        
        Returns:
            TrackedRequest
        """
        if user_id is None:
            user_id = "anonymous"
        
        with self._lock:
            req = TrackedRequest(
                request_id=request_id,
                user_id=user_id,
                arrival_time=time.time(),
                state=RequestState.WAITING,
                priority=priority,
                prompt_tokens=prompt_tokens,
            )
            
            self._requests[request_id] = req
            self._user_active_requests[user_id].add(request_id)
            self._stats["total_requests"] += 1
            
            logger.debug(f"Request arrived: {request_id} (user={user_id})")
            
            return req
    
    def on_request_scheduled(
        self,
        request_id: str,
        seq_ids: Optional[List[int]] = None,
    ) -> bool:
        """
        Called when request starts inference
        
        Args:
            request_id: Request ID
            seq_ids: Associated sequence IDs
        """
        with self._lock:
            req = self._requests.get(request_id)
            if not req:
                return False
            
            req.state = RequestState.RUNNING
            req.scheduled_time = time.time()
            
            if seq_ids:
                req.seq_ids.update(seq_ids)
                for seq_id in seq_ids:
                    self._seq_to_request[seq_id] = request_id
            
            logger.debug(f"Request scheduled: {request_id}")
            return True
    
    def on_request_preempted(self, request_id: str) -> bool:
        """Called when request is preempted"""
        with self._lock:
            req = self._requests.get(request_id)
            if not req:
                return False
            
            req.state = RequestState.WAITING
            logger.debug(f"Request preempted: {request_id}")
            return True
    
    def on_request_swapped(self, request_id: str) -> bool:
        """Called when request is swapped to CPU"""
        with self._lock:
            req = self._requests.get(request_id)
            if not req:
                return False
            
            req.state = RequestState.SWAPPED
            logger.debug(f"Request swapped: {request_id}")
            return True
    
    def on_request_completed(
        self,
        request_id: str,
        output_tokens: int = 0,
    ) -> Optional[TrackedRequest]:
        """Called when request completes"""
        with self._lock:
            req = self._requests.get(request_id)
            if not req:
                return None
            
            req.state = RequestState.COMPLETED
            req.completed_time = time.time()
            req.output_tokens = output_tokens
            
            # Clean up mappings
            self._user_active_requests[req.user_id].discard(request_id)
            for seq_id in req.seq_ids:
                self._seq_to_request.pop(seq_id, None)
            
            # Move to history
            self._completed_requests.append(req)
            del self._requests[request_id]
            
            self._stats["completed_requests"] += 1
            
            logger.debug(f"Request completed: {request_id}")
            return req
    
    def on_request_aborted(self, request_id: str) -> Optional[TrackedRequest]:
        """Called when request is aborted"""
        with self._lock:
            req = self._requests.get(request_id)
            if not req:
                return None
            
            req.state = RequestState.ABORTED
            req.completed_time = time.time()
            
            # Clean up mappings
            self._user_active_requests[req.user_id].discard(request_id)
            for seq_id in req.seq_ids:
                self._seq_to_request.pop(seq_id, None)
            
            del self._requests[request_id]
            self._stats["aborted_requests"] += 1
            
            logger.debug(f"Request aborted: {request_id}")
            return req
    
    def update_kv_blocks(self, request_id: str, kv_blocks: int) -> None:
        """Update request KV block usage"""
        with self._lock:
            req = self._requests.get(request_id)
            if req:
                req.kv_blocks_allocated = kv_blocks
    
    def add_seq_id(self, request_id: str, seq_id: int) -> None:
        """Add sequence ID mapping"""
        with self._lock:
            req = self._requests.get(request_id)
            if req:
                req.seq_ids.add(seq_id)
                self._seq_to_request[seq_id] = request_id
    
    # ==========================================
    # Query API
    # ==========================================
    
    def get_request(self, request_id: str) -> Optional[TrackedRequest]:
        """Get request info"""
        with self._lock:
            return self._requests.get(request_id)
    
    def get_user_by_request(self, request_id: str) -> Optional[str]:
        """Get user_id by request_id"""
        with self._lock:
            req = self._requests.get(request_id)
            return req.user_id if req else None
    
    def get_request_by_seq(self, seq_id: int) -> Optional[str]:
        """Get request_id by sequence ID"""
        with self._lock:
            return self._seq_to_request.get(seq_id)
    
    def get_user_by_seq(self, seq_id: int) -> Optional[str]:
        """Get user_id by sequence ID"""
        request_id = self.get_request_by_seq(seq_id)
        if request_id:
            return self.get_user_by_request(request_id)
        return None
    
    def get_requests_by_user(self, user_id: str) -> List[str]:
        """Get all active requests for a user"""
        with self._lock:
            return list(self._user_active_requests.get(user_id, set()))
    
    def get_running_requests(self) -> List[TrackedRequest]:
        """Get all running requests"""
        with self._lock:
            return [
                req for req in self._requests.values()
                if req.state == RequestState.RUNNING
            ]
    
    def get_waiting_requests(self) -> List[TrackedRequest]:
        """Get all waiting requests"""
        with self._lock:
            return [
                req for req in self._requests.values()
                if req.state == RequestState.WAITING
            ]
    
    def get_all_active_requests(self) -> Dict[str, TrackedRequest]:
        """Get all active requests"""
        with self._lock:
            return dict(self._requests)
    
    def get_user_request_mapping(self) -> Dict[str, List[str]]:
        """Get user_id -> request_ids mapping"""
        with self._lock:
            return {
                uid: list(reqs)
                for uid, reqs in self._user_active_requests.items()
                if reqs
            }
    
    # ==========================================
    # Statistics and Debugging
    # ==========================================
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        with self._lock:
            state_counts = defaultdict(int)
            user_counts = defaultdict(int)
            total_kv = 0
            
            for req in self._requests.values():
                state_counts[req.state.value] += 1
                user_counts[req.user_id] += 1
                total_kv += req.kv_blocks_allocated
            
            return {
                "active_requests": len(self._requests),
                "by_state": dict(state_counts),
                "by_user": dict(user_counts),
                "total_kv_blocks": total_kv,
                "total_users": len(self._user_active_requests),
                **self._stats,
            }
    
    def get_running_summary(self) -> List[Dict[str, Any]]:
        """Get running requests summary"""
        with self._lock:
            return [
                req.to_dict()
                for req in self._requests.values()
                if req.state == RequestState.RUNNING
            ]
    
    def print_status(self) -> None:
        """Print current status"""
        stats = self.get_stats()
        running = self.get_running_summary()
        
        print("\n" + "=" * 60)
        print("[BTDefense] Request Tracker Status")
        print("=" * 60)
        print(f"Active requests: {stats['active_requests']}")
        print(f"By state: {stats['by_state']}")
        print(f"Total KV blocks: {stats['total_kv_blocks']}")
        
        if running:
            print("\n[Running] Running requests:")
            for req in running:
                print(f"  - {req['request_id']} (user={req['user_id']}, "
                      f"kv={req['kv_blocks_allocated']})")
        
        print("=" * 60)


# ============================================
# Global Singleton
# ============================================

_global_tracker: Optional[RequestTracker] = None


def get_request_tracker() -> RequestTracker:
    """Get global request tracker"""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = RequestTracker()
    return _global_tracker


def init_request_tracker(max_history: int = 10000) -> RequestTracker:
    """Initialize global request tracker"""
    global _global_tracker
    _global_tracker = RequestTracker(max_history=max_history)
    return _global_tracker


# ============================================
# Convenience Query Functions
# ============================================

def get_user_by_request(request_id: str) -> Optional[str]:
    """Get user_id by request_id"""
    return get_request_tracker().get_user_by_request(request_id)


def get_user_by_seq(seq_id: int) -> Optional[str]:
    """Get user_id by sequence ID"""
    return get_request_tracker().get_user_by_seq(seq_id)


def get_running_requests() -> List[Dict[str, Any]]:
    """Get list of running requests"""
    return get_request_tracker().get_running_summary()


def get_user_requests(user_id: str) -> List[str]:
    """Get all requests for a user"""
    return get_request_tracker().get_requests_by_user(user_id)
