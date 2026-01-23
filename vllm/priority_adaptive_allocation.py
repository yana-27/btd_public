"""
Priority Adaptive Allocation (PAA) - Priority Adaptive Allocation Module

Features:
1. Based on UFM user behavior score -> dynamically assign priority
2. Dynamically adjust thresholds based on KV block availability
3. User priority is divided into High / Medium / Low

Core Formulas:
- Threshold dynamic adjustment: T_low_new = T_low_0 * (1 - beta * sigmoid((B_avail - B_ref) / B_ref))
- T_high_new = max(T_low_new + delta_min, T_high_0)

Priority Assignment:
- score < T_low  -> High priority (normal user)
- T_low <= score <= T_high -> Medium priority
- score > T_high -> Low priority (high-risk user)
"""

import math
import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Callable

from vllm.logger import init_logger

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
# Priority Enum
# ============================================

class Priority(Enum):
    """User/Request Priority"""
    HIGH = 3      # High priority (normal user)
    MEDIUM = 2    # Medium priority
    LOW = 1       # Low priority (high-risk user)
    
    def __lt__(self, other):
        if isinstance(other, Priority):
            return self.value < other.value
        return NotImplemented
    
    def __le__(self, other):
        if isinstance(other, Priority):
            return self.value <= other.value
        return NotImplemented
    
    def __gt__(self, other):
        if isinstance(other, Priority):
            return self.value > other.value
        return NotImplemented
    
    def __ge__(self, other):
        if isinstance(other, Priority):
            return self.value >= other.value
        return NotImplemented


# ============================================
# Configuration Class
# ============================================

@dataclass
class PAAConfig:
    """PAA Configuration Parameters"""
    # Initial thresholds
    t_low_init: float = 0.3            # Initial T_low
    t_high_init: float = 0.6           # Initial T_high
    
    # Threshold adjustment parameters
    beta: float = 0.5                  # Adjustment intensity factor
    b_ref: float = 0.5                 # Reference KV block availability
    delta_min: float = 0.1             # Minimum difference between T_high and T_low
    
    # Threshold boundaries
    t_low_min: float = 0.1             # T_low lower bound
    t_low_max: float = 0.5             # T_low upper bound
    t_high_min: float = 0.3            # T_high lower bound
    t_high_max: float = 0.8            # T_high upper bound
    
    # Update interval
    update_interval: float = 1.0       # Threshold update interval (seconds)
    
    # Enable flag
    enabled: bool = True


@dataclass
class UserPriorityInfo:
    """User Priority Information"""
    user_id: str
    behavior_score: float              # Behavior score from UFM
    priority: Priority                 # Assigned priority
    kv_blocks_retained: int = 0        # Currently retained KV blocks
    active_requests: int = 0           # Number of active requests
    last_updated: float = field(default_factory=time.time)


# ============================================
# Threshold Computation
# ============================================

def sigmoid(x: float) -> float:
    """Sigmoid function"""
    return 1.0 / (1.0 + math.exp(-x))


def compute_adaptive_thresholds(
    t_low_init: float,
    t_high_init: float,
    b_avail: float,
    b_ref: float,
    beta: float,
    delta_min: float,
    t_low_min: float = 0.1,
    t_low_max: float = 0.5,
    t_high_min: float = 0.3,
    t_high_max: float = 0.8,
) -> Tuple[float, float]:
    """
    Compute adaptive thresholds
    
    Formula:
    T_low_new = T_low_0 * (1 - beta * sigmoid((B_avail - B_ref) / B_ref))
    T_high_new = max(T_low_new + delta_min, T_high_0)
    
    When KV block availability is low (resource tight):
    - sigmoid value becomes smaller -> T_low becomes larger -> more users judged as high-risk
    
    When KV block availability is high (resource abundant):
    - sigmoid value becomes larger -> T_low becomes smaller -> more lenient
    
    Args:
        t_low_init: Initial T_low
        t_high_init: Initial T_high
        b_avail: Current KV block availability (0-1)
        b_ref: Reference availability
        beta: Adjustment intensity
        delta_min: Minimum difference between T_high and T_low
        t_low_min/max: T_low boundaries
        t_high_min/max: T_high boundaries
    
    Returns:
        (T_low_new, T_high_new)
    """
    # Avoid division by zero
    if b_ref <= 0:
        b_ref = 0.5
    
    # Compute sigmoid input
    x = (b_avail - b_ref) / b_ref
    sig = sigmoid(x)
    
    # Compute new T_low
    # Paper formula: T_low_new = T_low_0 * (1 - beta * sigma((B_avail - B_ref) / B_ref))
    # When resource tight (b_avail < b_ref) -> x < 0 -> sig < 0.5 -> (1 - beta*sig) larger -> T_low larger
    # When resource abundant (b_avail > b_ref) -> x > 0 -> sig > 0.5 -> (1 - beta*sig) smaller -> T_low smaller
    t_low_new = t_low_init * (1 - beta * sig)
    
    # Clamp within boundaries
    t_low_new = max(t_low_min, min(t_low_max, t_low_new))
    
    # Compute new T_high
    t_high_new = max(t_low_new + delta_min, t_high_init)
    t_high_new = max(t_high_min, min(t_high_max, t_high_new))
    
    return t_low_new, t_high_new


def assign_priority(
    user_score: float,
    t_low: float,
    t_high: float,
) -> Priority:
    """
    Assign priority based on user score
    
    Args:
        user_score: User behavior score (from UFM)
        t_low: Low threshold
        t_high: High threshold
    
    Returns:
        Priority enum value
    """
    if user_score < t_low:
        return Priority.HIGH      # Low score = normal user = high priority
    elif user_score <= t_high:
        return Priority.MEDIUM    # Medium score = medium priority
    else:
        return Priority.LOW       # High score = high-risk user = low priority


# ============================================
# PAA Core Class
# ============================================

class PriorityAdaptiveAllocation:
    """
    Priority Adaptive Allocation (PAA) - Priority Adaptive Allocation
    
    Features:
    1. Get user behavior score from UFM
    2. Dynamically adjust thresholds based on KV block availability
    3. Assign priority to each user
    
    Usage:
    1. Initialize PAA
    2. Call update() to update thresholds and priorities
    3. Call get_user_priority() to get user priority
    4. Call get_request_priority() to get request priority
    """
    
    def __init__(
        self,
        config: Optional[PAAConfig] = None,
        ufm_getter: Optional[Callable] = None,
        kv_usage_getter: Optional[Callable[[], float]] = None,
    ):
        """
        Args:
            config: PAA configuration
            ufm_getter: Function to get UFM instance
            kv_usage_getter: Function to get KV block usage ratio, returns 0-1
        """
        self.config = config or PAAConfig()
        self._ufm_getter = ufm_getter
        self._kv_usage_getter = kv_usage_getter
        
        # Current thresholds
        self.t_low = self.config.t_low_init
        self.t_high = self.config.t_high_init
        
        # User priority cache
        self._user_priorities: Dict[str, UserPriorityInfo] = {}
        
        # Request -> User mapping
        self._request_to_user: Dict[str, str] = {}
        
        # Thread lock
        self._lock = threading.RLock()
        
        # Last update time
        self._last_update_time = 0.0
        
        # Current KV block availability
        self._current_kv_avail = 1.0
        
        logger.info(
            f"PAA initialized: t_low={self.t_low:.3f}, t_high={self.t_high:.3f}, "
            f"beta={self.config.beta}, b_ref={self.config.b_ref}"
        )
    
    def set_ufm_getter(self, getter: Callable) -> None:
        """Set UFM getter function"""
        self._ufm_getter = getter
    
    def set_kv_usage_getter(self, getter: Callable[[], float]) -> None:
        """Set KV block usage ratio getter function"""
        self._kv_usage_getter = getter
    
    def _get_ufm(self):
        """Get UFM instance"""
        if self._ufm_getter:
            return self._ufm_getter()
        
        # Default: get global UFM
        try:
            from vllm.user_feature_monitor import get_global_monitor
            return get_global_monitor()
        except ImportError:
            return None
    
    def _get_kv_availability(self) -> float:
        """Get KV block availability"""
        if self._kv_usage_getter:
            usage = self._kv_usage_getter()
            return max(0.0, min(1.0, 1.0 - usage))
        return 1.0  # Default: assume fully available
    
    def update_thresholds(self, kv_avail: Optional[float] = None) -> Tuple[float, float]:
        """
        Update thresholds
        
        Args:
            kv_avail: KV block availability, auto-fetch if None
        
        Returns:
            (T_low, T_high)
        """
        if not self.config.enabled:
            return self.t_low, self.t_high
        
        if kv_avail is None:
            kv_avail = self._get_kv_availability()
        
        with self._lock:
            self._current_kv_avail = kv_avail
            
            self.t_low, self.t_high = compute_adaptive_thresholds(
                t_low_init=self.config.t_low_init,
                t_high_init=self.config.t_high_init,
                b_avail=kv_avail,
                b_ref=self.config.b_ref,
                beta=self.config.beta,
                delta_min=self.config.delta_min,
                t_low_min=self.config.t_low_min,
                t_low_max=self.config.t_low_max,
                t_high_min=self.config.t_high_min,
                t_high_max=self.config.t_high_max,
            )
            
            logger.debug(
                f"PAA thresholds updated: t_low={self.t_low:.3f}, "
                f"t_high={self.t_high:.3f}, kv_avail={kv_avail:.3f}"
            )
            
            # [BTDEFENSE_DEBUG] PAA threshold update log
            if _HAS_DEBUG:
                debugger = get_debugger()
                if debugger and debugger.is_enabled:
                    debugger.log_paa_threshold_update(
                        kv_avail_ratio=kv_avail,
                        t_low_old=self.config.t_low_init,
                        t_low_new=self.t_low,
                        t_high_old=self.config.t_high_init,
                        t_high_new=self.t_high,
                    )
            
            return self.t_low, self.t_high
    
    def update_user_priorities(self) -> Dict[str, Priority]:
        """
        Update all user priorities
        
        Returns:
            {user_id: Priority}
        """
        if not self.config.enabled:
            return {}
        
        ufm = self._get_ufm()
        if ufm is None:
            return {}
        
        with self._lock:
            # Get score info from UFM
            scores_info = ufm.get_scores_for_scheduling()
            
            result = {}
            for user_id, info in scores_info.items():
                score = info.get("ewma_score", 0.0)
                kv_retained = info.get("kv_retained", 0)
                
                # Assign priority
                priority = assign_priority(score, self.t_low, self.t_high)
                
                # Update cache
                self._user_priorities[user_id] = UserPriorityInfo(
                    user_id=user_id,
                    behavior_score=score,
                    priority=priority,
                    kv_blocks_retained=kv_retained,
                    last_updated=time.time(),
                )
                
                result[user_id] = priority
                
                # [BTDEFENSE_DEBUG] PAA priority assignment log
                if _HAS_DEBUG:
                    debugger = get_debugger()
                    if debugger and debugger.is_enabled:
                        debugger.log_paa_priority_assign(
                            user_id=user_id,
                            behavior_score=score,
                            t_low=self.t_low,
                            t_high=self.t_high,
                            priority=priority.name,
                        )
            
            return result
    
    def update(self, kv_avail: Optional[float] = None) -> Tuple[Tuple[float, float], Dict[str, Priority]]:
        """
        Full update: update thresholds + update user priorities
        
        Args:
            kv_avail: KV block availability
        
        Returns:
            ((T_low, T_high), {user_id: Priority})
        """
        current_time = time.time()
        
        # Check update interval
        if current_time - self._last_update_time < self.config.update_interval:
            with self._lock:
                return (self.t_low, self.t_high), {
                    uid: info.priority 
                    for uid, info in self._user_priorities.items()
                }
        
        self._last_update_time = current_time
        
        # Update thresholds
        thresholds = self.update_thresholds(kv_avail)
        
        # Update user priorities
        priorities = self.update_user_priorities()
        
        return thresholds, priorities
    
    def register_request(self, request_id: str, user_id: str) -> None:
        """Register request-user association"""
        with self._lock:
            self._request_to_user[request_id] = user_id
            
            # [BTDEFENSE_DEBUG] PAA request registration log
            if _HAS_DEBUG:
                debugger = get_debugger()
                if debugger and debugger.is_enabled:
                    priority = self.get_user_priority(user_id)
                    debugger.log_paa_request_register(
                        request_id=request_id,
                        user_id=user_id,
                        priority=priority.name,
                    )
    
    def unregister_request(self, request_id: str) -> None:
        """Unregister request"""
        with self._lock:
            self._request_to_user.pop(request_id, None)
    
    def get_user_priority(self, user_id: str) -> Priority:
        """
        Get user priority
        
        Args:
            user_id: User ID
        
        Returns:
            Priority enum value
        """
        with self._lock:
            info = self._user_priorities.get(user_id)
            if info:
                return info.priority
            
            # New user defaults to high priority
            return Priority.HIGH
    
    def get_request_priority(self, request_id: str) -> Priority:
        """
        Get request priority
        
        Args:
            request_id: Request ID
        
        Returns:
            Priority enum value
        """
        with self._lock:
            user_id = self._request_to_user.get(request_id)
            if user_id:
                return self.get_user_priority(user_id)
            
            # Unknown request defaults to high priority
            return Priority.HIGH
    
    def get_user_info(self, user_id: str) -> Optional[UserPriorityInfo]:
        """Get user priority details"""
        with self._lock:
            return self._user_priorities.get(user_id)
    
    def get_all_priorities(self) -> Dict[str, UserPriorityInfo]:
        """Get all user priority information"""
        with self._lock:
            return dict(self._user_priorities)
    
    def get_thresholds(self) -> Tuple[float, float]:
        """Get current thresholds"""
        with self._lock:
            return self.t_low, self.t_high
    
    def get_kv_availability(self) -> float:
        """Get current KV block availability"""
        with self._lock:
            return self._current_kv_avail
    
    def get_stats(self) -> Dict[str, Any]:
        """Get PAA statistics"""
        with self._lock:
            priority_counts = {Priority.HIGH: 0, Priority.MEDIUM: 0, Priority.LOW: 0}
            for info in self._user_priorities.values():
                priority_counts[info.priority] += 1
            
            return {
                "enabled": self.config.enabled,
                "t_low": self.t_low,
                "t_high": self.t_high,
                "kv_availability": self._current_kv_avail,
                "num_users": len(self._user_priorities),
                "num_requests": len(self._request_to_user),
                "priority_distribution": {
                    "high": priority_counts[Priority.HIGH],
                    "medium": priority_counts[Priority.MEDIUM],
                    "low": priority_counts[Priority.LOW],
                },
                "last_update_time": self._last_update_time,
            }
    
    def set_enabled(self, enabled: bool) -> None:
        """Enable/disable PAA"""
        self.config.enabled = enabled
        logger.info(f"PAA {'enabled' if enabled else 'disabled'}")


# ============================================
# Global Singleton
# ============================================

_global_paa: Optional[PriorityAdaptiveAllocation] = None


def get_global_paa() -> PriorityAdaptiveAllocation:
    """Get global PAA instance"""
    global _global_paa
    if _global_paa is None:
        _global_paa = PriorityAdaptiveAllocation()
    return _global_paa


def init_global_paa(
    config: Optional[PAAConfig] = None,
    **kwargs
) -> PriorityAdaptiveAllocation:
    """Initialize global PAA instance"""
    global _global_paa
    _global_paa = PriorityAdaptiveAllocation(config=config, **kwargs)
    return _global_paa
