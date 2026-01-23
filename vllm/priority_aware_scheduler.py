"""
Priority-Aware Scheduler (PAS) - Priority-Aware Scheduling Module

Features:
1. Sort request queue by priority (replaces FCFS)
2. High priority requests get KV block allocation first
3. When resources are insufficient, preempt low priority requests first

Core Strategies:
- High priority (Priority.HIGH) -> Scheduled first
- Low priority (Priority.LOW) -> Scheduled later, preempted first
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable, Deque, Set
from collections import deque
from enum import Enum

from vllm.logger import init_logger
from vllm.priority_adaptive_allocation import (
    Priority,
    PriorityAdaptiveAllocation,
    get_global_paa,
)

logger = init_logger(__name__)

# BTDefense debug logging
try:
    from vllm.btdefense_debug import get_debugger, DEBUG_PREFIX
    _HAS_DEBUG = True
except ImportError:
    _HAS_DEBUG = False
    def get_debugger():
        return None


# ============================================
# Configuration Class
# ============================================

@dataclass
class PASConfig:
    """PAS Configuration Parameters"""
    # Enable priority scheduling
    enabled: bool = True
    
    # Preemption strategy
    enable_priority_preemption: bool = True    # Enable priority-aware preemption
    preemption_threshold: float = 0.2          # Trigger priority preemption when KV availability below this
    
    # Scheduling strategy
    max_low_priority_batch: int = 2            # Max low priority requests per batch
    low_priority_delay: float = 0.1            # Extra delay for low priority requests (seconds)
    
    # Update interval
    priority_update_interval: float = 0.5      # Priority update interval (seconds)


@dataclass
class RequestPriorityInfo:
    """Request Priority Information"""
    request_id: str
    user_id: str
    priority: Priority
    arrival_time: float
    last_priority_update: float = 0.0
    
    # Priority score for sorting (higher value = higher priority)
    @property
    def priority_score(self) -> float:
        """Compute sorting score: priority * 1000 - wait_time (higher = more priority)"""
        wait_time = time.time() - self.arrival_time
        # Higher priority scheduled first, same priority by arrival time (FCFS)
        return self.priority.value * 1000 - wait_time * 0.001


# ============================================
# Priority Queue
# ============================================

class PriorityQueue:
    """
    Priority Queue
    
    Supports request queue sorted by priority, same priority uses FCFS
    """
    
    def __init__(self):
        self._lock = threading.RLock()
        
        # Queues by priority
        self._high_queue: Deque[str] = deque()
        self._medium_queue: Deque[str] = deque()
        self._low_queue: Deque[str] = deque()
        
        # request_id -> RequestPriorityInfo
        self._request_info: Dict[str, RequestPriorityInfo] = {}
    
    def add(self, request_id: str, user_id: str, priority: Priority) -> None:
        """Add request to queue"""
        with self._lock:
            info = RequestPriorityInfo(
                request_id=request_id,
                user_id=user_id,
                priority=priority,
                arrival_time=time.time(),
            )
            self._request_info[request_id] = info
            
            if priority == Priority.HIGH:
                self._high_queue.append(request_id)
            elif priority == Priority.MEDIUM:
                self._medium_queue.append(request_id)
            else:
                self._low_queue.append(request_id)
    
    def remove(self, request_id: str) -> Optional[RequestPriorityInfo]:
        """Remove request from queue"""
        with self._lock:
            info = self._request_info.pop(request_id, None)
            if info:
                if info.priority == Priority.HIGH:
                    self._remove_from_deque(self._high_queue, request_id)
                elif info.priority == Priority.MEDIUM:
                    self._remove_from_deque(self._medium_queue, request_id)
                else:
                    self._remove_from_deque(self._low_queue, request_id)
            return info
    
    def _remove_from_deque(self, q: Deque[str], request_id: str) -> None:
        """Remove element from deque"""
        try:
            q.remove(request_id)
        except ValueError:
            pass
    
    def update_priority(self, request_id: str, new_priority: Priority) -> bool:
        """Update request priority"""
        with self._lock:
            info = self._request_info.get(request_id)
            if not info:
                return False
            
            old_priority = info.priority
            if old_priority == new_priority:
                return True
            
            # Remove from old queue
            if old_priority == Priority.HIGH:
                self._remove_from_deque(self._high_queue, request_id)
            elif old_priority == Priority.MEDIUM:
                self._remove_from_deque(self._medium_queue, request_id)
            else:
                self._remove_from_deque(self._low_queue, request_id)
            
            # Add to new queue
            info.priority = new_priority
            info.last_priority_update = time.time()
            
            if new_priority == Priority.HIGH:
                self._high_queue.append(request_id)
            elif new_priority == Priority.MEDIUM:
                self._medium_queue.append(request_id)
            else:
                self._low_queue.append(request_id)
            
            return True
    
    def pop_highest(self) -> Optional[str]:
        """Pop highest priority request (FCFS within priority)"""
        with self._lock:
            if self._high_queue:
                request_id = self._high_queue.popleft()
                self._request_info.pop(request_id, None)
                return request_id
            elif self._medium_queue:
                request_id = self._medium_queue.popleft()
                self._request_info.pop(request_id, None)
                return request_id
            elif self._low_queue:
                request_id = self._low_queue.popleft()
                self._request_info.pop(request_id, None)
                return request_id
            return None
    
    def pop_lowest(self) -> Optional[str]:
        """Pop lowest priority request (for preemption)"""
        with self._lock:
            if self._low_queue:
                request_id = self._low_queue.pop()
                self._request_info.pop(request_id, None)
                return request_id
            elif self._medium_queue:
                request_id = self._medium_queue.pop()
                self._request_info.pop(request_id, None)
                return request_id
            elif self._high_queue:
                request_id = self._high_queue.pop()
                self._request_info.pop(request_id, None)
                return request_id
            return None
    
    def get_ordered_requests(self, max_count: Optional[int] = None) -> List[str]:
        """Get request list sorted by priority"""
        with self._lock:
            result = []
            count = 0
            
            # High priority first
            for req_id in self._high_queue:
                if max_count and count >= max_count:
                    break
                result.append(req_id)
                count += 1
            
            # Then medium priority
            for req_id in self._medium_queue:
                if max_count and count >= max_count:
                    break
                result.append(req_id)
                count += 1
            
            # Finally low priority
            for req_id in self._low_queue:
                if max_count and count >= max_count:
                    break
                result.append(req_id)
                count += 1
            
            return result
    
    def get_lowest_priority_requests(self, count: int) -> List[str]:
        """Get lowest priority requests (for preemption selection)"""
        with self._lock:
            result = []
            
            # Start from low priority
            for req_id in reversed(self._low_queue):
                if len(result) >= count:
                    break
                result.append(req_id)
            
            if len(result) < count:
                for req_id in reversed(self._medium_queue):
                    if len(result) >= count:
                        break
                    result.append(req_id)
            
            return result
    
    def get_request_info(self, request_id: str) -> Optional[RequestPriorityInfo]:
        """Get request info"""
        with self._lock:
            return self._request_info.get(request_id)
    
    def __len__(self) -> int:
        with self._lock:
            return len(self._request_info)
    
    def get_stats(self) -> Dict[str, int]:
        """Get queue statistics"""
        with self._lock:
            return {
                "total": len(self._request_info),
                "high": len(self._high_queue),
                "medium": len(self._medium_queue),
                "low": len(self._low_queue),
            }


# ============================================
# PAS Core Class
# ============================================

class PriorityAwareScheduler:
    """
    Priority-Aware Scheduler (PAS) - Priority-Aware Scheduler
    
    Features:
    1. Sort request queue by priority
    2. High priority gets KV block allocation first
    3. When resources are insufficient, preempt low priority requests first
    
    Usage:
    1. Initialize PAS (works with PAA)
    2. add_request() to add request
    3. get_scheduling_order() to get scheduling order
    4. select_for_preemption() to select preemption targets
    """
    
    def __init__(
        self,
        config: Optional[PASConfig] = None,
        paa: Optional[PriorityAdaptiveAllocation] = None,
    ):
        """
        Args:
            config: PAS configuration
            paa: PAA instance for getting user priority
        """
        self.config = config or PASConfig()
        self._paa = paa
        
        # Waiting queue (with priority)
        self.waiting_queue = PriorityQueue()
        
        # Running queue (with priority info)
        self._running_requests: Dict[str, RequestPriorityInfo] = {}
        
        # Thread lock
        self._lock = threading.RLock()
        
        # Last priority update time
        self._last_priority_update = 0.0
        
        logger.info(f"PAS initialized: enabled={self.config.enabled}")
    
    def set_paa(self, paa: PriorityAdaptiveAllocation) -> None:
        """Set PAA instance"""
        self._paa = paa
    
    def _get_paa(self) -> PriorityAdaptiveAllocation:
        """Get PAA instance"""
        if self._paa:
            return self._paa
        return get_global_paa()
    
    def add_request(
        self,
        request_id: str,
        user_id: str,
        priority: Optional[Priority] = None,
    ) -> Priority:
        """
        Add request to waiting queue
        
        Args:
            request_id: Request ID
            user_id: User ID
            priority: Priority (if None, get from PAA)
        
        Returns:
            Assigned priority
        """
        if priority is None:
            paa = self._get_paa()
            priority = paa.get_user_priority(user_id)
            paa.register_request(request_id, user_id)
        
        with self._lock:
            self.waiting_queue.add(request_id, user_id, priority)
        
        logger.debug(f"PAS: Added request {request_id} (user={user_id}) with priority {priority.name}")
        
        # [BTDEFENSE_DEBUG] PAS scheduling decision log
        if _HAS_DEBUG:
            debugger = get_debugger()
            if debugger and debugger.is_enabled:
                debugger.log_pas_scheduling_decision(
                    request_id=request_id,
                    user_id=user_id,
                    priority=priority.value,
                    action="added_to_queue",
                )
        
        return priority
    
    def start_request(self, request_id: str) -> bool:
        """Move request from waiting queue to running state"""
        with self._lock:
            info = self.waiting_queue.remove(request_id)
            if info:
                self._running_requests[request_id] = info
                return True
            return False
    
    def complete_request(self, request_id: str) -> None:
        """Request completed"""
        with self._lock:
            self._running_requests.pop(request_id, None)
            self.waiting_queue.remove(request_id)
        
        paa = self._get_paa()
        paa.unregister_request(request_id)
    
    def update_priorities(self) -> None:
        """Update all request priorities"""
        current_time = time.time()
        if current_time - self._last_priority_update < self.config.priority_update_interval:
            return
        
        self._last_priority_update = current_time
        
        paa = self._get_paa()
        paa.update()  # Update PAA thresholds and user priorities
        
        with self._lock:
            # Update priorities in waiting queue
            for req_id, info in list(self.waiting_queue._request_info.items()):
                new_priority = paa.get_user_priority(info.user_id)
                if new_priority != info.priority:
                    self.waiting_queue.update_priority(req_id, new_priority)
                    logger.debug(
                        f"PAS: Updated priority for {req_id}: "
                        f"{info.priority.name} -> {new_priority.name}"
                    )
    
    def get_scheduling_order(
        self,
        waiting_seq_groups: List[Any],
        max_count: Optional[int] = None,
    ) -> List[Any]:
        """
        Get scheduling order sorted by priority
        
        Args:
            waiting_seq_groups: Original waiting queue (SequenceGroup list)
            max_count: Maximum return count
        
        Returns:
            SequenceGroup list sorted by priority
        """
        if not self.config.enabled:
            # When disabled, return original order (FCFS)
            return waiting_seq_groups[:max_count] if max_count else waiting_seq_groups
        
        # Update priorities
        self.update_priorities()
        
        # Create request_id -> SequenceGroup mapping
        seq_group_map = {}
        for sg in waiting_seq_groups:
            req_id = sg.request_id
            seq_group_map[req_id] = sg
        
        # Get priority order
        ordered_ids = self.waiting_queue.get_ordered_requests(max_count)
        
        # Return in priority order
        result = []
        remaining = set(seq_group_map.keys())
        
        for req_id in ordered_ids:
            if req_id in seq_group_map:
                result.append(seq_group_map[req_id])
                remaining.discard(req_id)
        
        # Add those not in priority queue (new requests)
        for req_id in remaining:
            result.append(seq_group_map[req_id])
            if max_count and len(result) >= max_count:
                break
        
        # [BTDEFENSE_DEBUG] PAS queue sorting log
        if _HAS_DEBUG:
            debugger = get_debugger()
            if debugger and debugger.is_enabled:
                before_ids = [sg.request_id for sg in waiting_seq_groups[:10]]
                after_ids = [sg.request_id for sg in result[:10]]
                priorities = {}
                paa = self._get_paa()
                for sg in result[:10]:
                    priorities[sg.request_id] = paa.get_request_priority(sg.request_id).value
                debugger.log_pas_queue_sorted(
                    queue_type="waiting",
                    before_order=before_ids,
                    after_order=after_ids,
                    priorities=priorities,
                )
                # Record scheduling event to file
                all_ids = [sg.request_id for sg in result]
                all_priorities = {sg.request_id: paa.get_request_priority(sg.request_id).value for sg in result}
                debugger.record_scheduling_event(
                    event_type="waiting_sorted",
                    request_ids=all_ids,
                    priorities=all_priorities,
                )
        
        return result
    
    def select_for_preemption(
        self,
        running_seq_groups: List[Any],
        num_to_preempt: int,
        exclude_high_priority: bool = True,
    ) -> List[Any]:
        """
        Select requests for preemption (prefer low priority)
        
        Args:
            running_seq_groups: Running SequenceGroup list
            num_to_preempt: Number to preempt
            exclude_high_priority: Whether to exclude high priority requests
        
        Returns:
            Suggested SequenceGroup list for preemption
        """
        if not self.config.enable_priority_preemption:
            # When priority preemption disabled, use default strategy (last in)
            return running_seq_groups[-num_to_preempt:]
        
        paa = self._get_paa()
        
        # Group by priority
        priority_groups = {
            Priority.LOW: [],
            Priority.MEDIUM: [],
            Priority.HIGH: [],
        }
        
        for sg in running_seq_groups:
            req_id = sg.request_id
            priority = paa.get_request_priority(req_id)
            priority_groups[priority].append(sg)
        
        # Preempt low priority first
        result = []
        
        for p in [Priority.LOW, Priority.MEDIUM]:
            for sg in priority_groups[p]:
                if len(result) >= num_to_preempt:
                    break
                result.append(sg)
        
        # If not enough and high priority preemption allowed
        if len(result) < num_to_preempt and not exclude_high_priority:
            for sg in priority_groups[Priority.HIGH]:
                if len(result) >= num_to_preempt:
                    break
                result.append(sg)
        
        logger.debug(
            f"PAS: Selected {len(result)} requests for preemption "
            f"(requested {num_to_preempt})"
        )
        
        # [BTDEFENSE_DEBUG] PAS preemption selection log
        if _HAS_DEBUG and result:
            debugger = get_debugger()
            if debugger and debugger.is_enabled:
                for sg in result:
                    priority = paa.get_request_priority(sg.request_id)
                    # Get user ID
                    user_id = "unknown"
                    if hasattr(paa, '_request_to_user'):
                        user_id = paa._request_to_user.get(sg.request_id, "unknown")
                    debugger.log_pas_preemption(
                        victim_request_id=sg.request_id,
                        victim_user_id=user_id,
                        victim_priority=priority.value,
                        reason="resource_shortage",
                    )
                # Record preemption event to file
                preempted_ids = [sg.request_id for sg in result]
                preempted_priorities = {sg.request_id: paa.get_request_priority(sg.request_id).value for sg in result}
                debugger.record_scheduling_event(
                    event_type="preempted",
                    request_ids=preempted_ids,
                    priorities=preempted_priorities,
                    details={"num_requested": num_to_preempt},
                )
        
        return result
    
    def should_delay_request(self, request_id: str) -> float:
        """
        Determine if request should be delayed
        
        Args:
            request_id: Request ID
        
        Returns:
            Delay time (seconds), 0 means no delay
        """
        if not self.config.enabled:
            return 0.0
        
        paa = self._get_paa()
        priority = paa.get_request_priority(request_id)
        
        if priority == Priority.LOW:
            return self.config.low_priority_delay
        
        return 0.0
    
    def get_request_priority(self, request_id: str) -> Priority:
        """Get request priority"""
        paa = self._get_paa()
        return paa.get_request_priority(request_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get PAS statistics"""
        with self._lock:
            waiting_stats = self.waiting_queue.get_stats()
            
            running_priorities = {Priority.HIGH: 0, Priority.MEDIUM: 0, Priority.LOW: 0}
            paa = self._get_paa()
            for req_id in self._running_requests:
                p = paa.get_request_priority(req_id)
                running_priorities[p] += 1
            
            return {
                "enabled": self.config.enabled,
                "waiting_queue": waiting_stats,
                "running_requests": len(self._running_requests),
                "running_priorities": {
                    "high": running_priorities[Priority.HIGH],
                    "medium": running_priorities[Priority.MEDIUM],
                    "low": running_priorities[Priority.LOW],
                },
                "priority_preemption_enabled": self.config.enable_priority_preemption,
            }


# ============================================
# Scheduler Integration Helper
# ============================================

class SchedulerIntegration:
    """
    Scheduler Integration Helper
    
    Used to integrate PAS into vLLM native scheduler
    """
    
    def __init__(
        self,
        paa: Optional[PriorityAdaptiveAllocation] = None,
        pas: Optional[PriorityAwareScheduler] = None,
    ):
        self.paa = paa or get_global_paa()
        self.pas = pas or PriorityAwareScheduler(paa=self.paa)
    
    def on_request_arrival(
        self,
        request_id: str,
        user_id: str,
    ) -> Priority:
        """Called when request arrives"""
        return self.pas.add_request(request_id, user_id)
    
    def on_request_scheduled(self, request_id: str) -> None:
        """Called when request is scheduled"""
        self.pas.start_request(request_id)
    
    def on_request_complete(self, request_id: str) -> None:
        """Called when request completes"""
        self.pas.complete_request(request_id)
    
    def sort_waiting_queue(
        self,
        waiting: List[Any],
        max_count: Optional[int] = None,
    ) -> List[Any]:
        """Sort waiting queue by priority"""
        return self.pas.get_scheduling_order(waiting, max_count)
    
    def select_preemption_victims(
        self,
        running: List[Any],
        num_to_preempt: int,
    ) -> List[Any]:
        """Select preemption targets"""
        return self.pas.select_for_preemption(running, num_to_preempt)
    
    def update(self, kv_avail: Optional[float] = None) -> None:
        """Update PAA thresholds and PAS priorities"""
        self.paa.update(kv_avail)
        self.pas.update_priorities()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        return {
            "paa": self.paa.get_stats(),
            "pas": self.pas.get_stats(),
        }


# ============================================
# Global Singleton
# ============================================

_global_pas: Optional[PriorityAwareScheduler] = None
_global_integration: Optional[SchedulerIntegration] = None


def get_global_pas() -> PriorityAwareScheduler:
    """Get global PAS instance"""
    global _global_pas
    if _global_pas is None:
        _global_pas = PriorityAwareScheduler()
    return _global_pas


def init_global_pas(
    config: Optional[PASConfig] = None,
    paa: Optional[PriorityAdaptiveAllocation] = None,
) -> PriorityAwareScheduler:
    """Initialize global PAS instance"""
    global _global_pas
    _global_pas = PriorityAwareScheduler(config=config, paa=paa)
    return _global_pas


def get_scheduler_integration() -> SchedulerIntegration:
    """Get scheduler integration helper"""
    global _global_integration
    if _global_integration is None:
        _global_integration = SchedulerIntegration()
    return _global_integration


def init_scheduler_integration(
    paa: Optional[PriorityAdaptiveAllocation] = None,
    pas: Optional[PriorityAwareScheduler] = None,
) -> SchedulerIntegration:
    """Initialize scheduler integration helper"""
    global _global_integration
    _global_integration = SchedulerIntegration(paa=paa, pas=pas)
    return _global_integration
