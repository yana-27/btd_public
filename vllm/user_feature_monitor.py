"""
User Feature Monitor (UFM) - User Feature Monitoring and Evaluation System

Features:
1. User-level behavior monitoring
2. Prefill phase feature collection (request frequency, prompt length, pre-allocated KV blocks)
3. Decode phase feature collection (KV block allocation/release)
4. Feature normalization and weighted scoring
5. EWMA smoothed scoring (current score vs historical score)
6. Periodic evaluation, output for PAA/PAS use

Core Flow: Request -> UserState -> Feature Aggregation -> Raw Score -> EWMA Smoothing -> Final Score

Monitored Features:
- prompt_len: Prompt token count (at request arrival)
- prefill_kv_blocks: Prefill pre-allocated KV blocks (prefill phase)
- kv_allocated: Decode incremental KV block allocation (decode phase)
- kv_retained: Currently retained KV blocks (key attack signal)
"""

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Deque, Tuple, Any, Callable
from enum import Enum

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
# Constants Definition
# ============================================

# Sliding window size
DEFAULT_WINDOW_SIZE = 100

# Default EWMA smoothing factor
DEFAULT_EWMA_ALPHA = 0.3

# Feature normalization parameters
NORMALIZATION_PARAMS = {
    "req_freq": {"min": 0.0, "max": 10.0},            # Request frequency (req/s)
    "prompt_len": {"min": 0, "max": 4096},            # Prompt length (tokens)
    "prefill_kv_blocks": {"min": 0, "max": 500},      # Prefill pre-allocated KV blocks
    "kv_allocated": {"min": 0, "max": 1000},          # Decode incremental KV blocks
    "kv_retained": {"min": 0, "max": 500},            # Currently retained KV blocks
    "decode_speed": {"min": 0.0, "max": 100.0},       # Decode speed (tokens/s)
    "avg_output_len": {"min": 0, "max": 2048},        # Average output length
}

# Default feature weights
DEFAULT_FEATURE_WEIGHTS = {
    "req_freq": 0.15,             # Request frequency
    "prompt_len": 0.10,           # Prompt length
    "prefill_kv_blocks": 0.15,    # Prefill pre-allocation
    "kv_allocated": 0.10,         # Decode incremental allocation
    "kv_retained": 0.30,          # Current KV retention (key feature)
    "decode_speed": 0.10,         # Decode speed
    "avg_output_len": 0.10,       # Average output length
}


# ============================================
# Data Structure Definition
# ============================================

class RequestPhase(Enum):
    """Request Phase Enum"""
    PREFILL = "prefill"
    DECODE = "decode"
    COMPLETED = "completed"


@dataclass
class RequestRecord:
    """Single Request Record"""
    request_id: str
    arrival_time: float                    # Request arrival time
    prompt_length: int = 0                 # Prompt token count
    output_length: int = 0                 # Output token count
    
    # Prefill phase KV blocks (pre-allocation)
    prefill_kv_blocks: int = 0
    
    # Decode phase KV blocks (incremental allocation/release)
    kv_blocks_allocated: int = 0
    kv_blocks_released: int = 0
    
    prefill_time: float = 0.0              # Prefill duration
    decode_time: float = 0.0               # Decode duration
    phase: RequestPhase = RequestPhase.PREFILL
    completion_time: Optional[float] = None


@dataclass
class UserState:
    """
    User-level State Object - Core Entity of UFM
    
    Design Principles:
    - Use deque for sliding window statistics
    - Focus on recording block behavior rather than token-level details
    - kv_blocks_retained is the key attack signal
    - EWMA smoothed scoring, combining current and historical scores
    """
    user_id: str
    
    # Sliding window: recent request records
    request_history: Deque[RequestRecord] = field(
        default_factory=lambda: deque(maxlen=DEFAULT_WINDOW_SIZE)
    )
    
    # Request timestamp queue (for computing request frequency)
    request_timestamps: Deque[float] = field(
        default_factory=lambda: deque(maxlen=DEFAULT_WINDOW_SIZE)
    )
    
    # KV Block Statistics
    # Prefill phase
    total_prefill_kv_blocks: int = 0       # Total prefill phase pre-allocation
    
    # Decode phase
    total_kv_blocks_allocated: int = 0     # Historical total allocation in decode phase
    total_kv_blocks_released: int = 0      # Historical total release
    
    # Real-time state
    current_kv_blocks_retained: int = 0    # Currently retained (key attack signal)
    peak_kv_blocks_retained: int = 0       # Peak retention
    
    # Aggregated statistics
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0
    
    # Active requests (being processed)
    active_requests: Dict[str, RequestRecord] = field(default_factory=dict)
    
    # ==========================================
    # Scoring Related (EWMA Smoothing)
    # ==========================================
    raw_score: float = 0.0                 # Current raw score
    ewma_score: float = 0.0                # EWMA smoothed score
    ewma_initialized: bool = False         # Whether EWMA is initialized
    
    # Score history (timestamp, raw_score, ewma_score)
    score_history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=100)
    )
    
    # Timestamps
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    
    def update_score_with_ewma(self, new_raw_score: float, alpha: float) -> float:
        """
        Update user score using EWMA
        
        EWMA Formula: ewma_score = (1 - alpha) * old_ewma_score + alpha * new_raw_score
        
        Args:
            new_raw_score: Newly computed raw score
            alpha: EWMA smoothing factor (0 < alpha < 1)
        
        Returns:
            Updated EWMA score
        """
        self.raw_score = new_raw_score
        
        if not self.ewma_initialized:
            self.ewma_score = new_raw_score
            self.ewma_initialized = True
        else:
            self.ewma_score = (1 - alpha) * self.ewma_score + alpha * new_raw_score
        
        self.score_history.append((time.time(), self.raw_score, self.ewma_score))
        return self.ewma_score
    
    def get_score_trend(self, n: int = 10) -> str:
        """Get score trend: 'rising', 'falling', 'stable'"""
        if len(self.score_history) < 2:
            return "stable"
        
        recent = list(self.score_history)[-n:]
        if len(recent) < 2:
            return "stable"
        
        diff = recent[-1][2] - recent[0][2]
        if diff > 0.05:
            return "rising"
        elif diff < -0.05:
            return "falling"
        return "stable"


# ============================================
# Feature Weight Configuration
# ============================================

class FeatureWeights:
    """Feature Weight Configurator (Fixed Weights)"""
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or DEFAULT_FEATURE_WEIGHTS.copy()
        self._lock = threading.RLock()
    
    def set_weights(self, new_weights: Dict[str, float]) -> None:
        """Set weights"""
        with self._lock:
            for k, v in new_weights.items():
                if k in self.weights:
                    self.weights[k] = v
    
    def get_weights(self) -> Dict[str, float]:
        """Get weights"""
        with self._lock:
            return self.weights.copy()
    
    def normalize_weights(self) -> None:
        """Normalize weights so they sum to 1"""
        with self._lock:
            total = sum(self.weights.values())
            if total > 0:
                for k in self.weights:
                    self.weights[k] /= total


# ============================================
# EWMA Score Smoother
# ============================================

class EWMAScorer:
    """
    EWMA Score Smoother
    
    Used to smooth user scores, combining current and historical scores
    
    Formula: ewma_score = (1 - alpha) * historical_score + alpha * current_score
    """
    
    def __init__(self, alpha: float = DEFAULT_EWMA_ALPHA):
        if not (0 < alpha < 1):
            raise ValueError("Alpha must be between 0 and 1")
        self.alpha = alpha
    
    def compute_ewma_score(
        self,
        current_raw_score: float,
        previous_ewma_score: float,
        is_first: bool = False
    ) -> float:
        """Compute EWMA smoothed score"""
        if is_first:
            return current_raw_score
        return (1 - self.alpha) * previous_ewma_score + self.alpha * current_raw_score
    
    def set_alpha(self, alpha: float) -> None:
        if 0 < alpha < 1:
            self.alpha = alpha
        else:
            raise ValueError("Alpha must be between 0 and 1")


# ============================================
# Feature Extraction and Normalization
# ============================================

class FeatureExtractor:
    """Feature Extractor"""
    
    @staticmethod
    def extract_features(user: UserState, time_window: float = 60.0) -> Dict[str, float]:
        """
        Extract features from user state
        
        Args:
            user: User state object
            time_window: Time window (seconds)
        
        Returns:
            Feature dictionary
        """
        current_time = time.time()
        
        # 1. Request frequency (req/s)
        recent_timestamps = [
            ts for ts in user.request_timestamps 
            if current_time - ts <= time_window
        ]
        req_freq = len(recent_timestamps) / time_window if time_window > 0 else 0.0
        
        # 2. Average prompt length
        recent_requests = [
            r for r in user.request_history
            if current_time - r.arrival_time <= time_window
        ]
        avg_prompt_len = (
            sum(r.prompt_length for r in recent_requests) / len(recent_requests)
            if recent_requests else 0.0
        )
        
        # 3. Prefill KV Blocks (pre-allocation)
        prefill_kv_blocks = sum(r.prefill_kv_blocks for r in recent_requests)
        
        # 4. Decode KV Blocks (incremental allocation)
        kv_allocated = sum(r.kv_blocks_allocated for r in recent_requests)
        
        # 5. Currently retained KV Blocks (key attack signal)
        kv_retained = user.current_kv_blocks_retained
        
        # 6. Decode speed (tokens/s)
        completed_requests = [
            r for r in recent_requests 
            if r.phase == RequestPhase.COMPLETED and r.decode_time > 0
        ]
        decode_speed = (
            sum(r.output_length / r.decode_time for r in completed_requests) 
            / len(completed_requests)
            if completed_requests else 0.0
        )
        
        # 7. Average output length
        avg_output_len = (
            sum(r.output_length for r in completed_requests) / len(completed_requests)
            if completed_requests else 0.0
        )
        
        return {
            "req_freq": req_freq,
            "prompt_len": avg_prompt_len,
            "prefill_kv_blocks": prefill_kv_blocks,
            "kv_allocated": kv_allocated,
            "kv_retained": kv_retained,
            "decode_speed": decode_speed,
            "avg_output_len": avg_output_len,
        }
    
    @staticmethod
    def normalize_features(
        features: Dict[str, float],
        params: Dict[str, Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        Feature normalization (Min-Max Normalization)
        
        Returns:
            Normalized features (0-1 range)
        """
        if params is None:
            params = NORMALIZATION_PARAMS
        
        normalized = {}
        for key, value in features.items():
            if key in params:
                min_val = params[key]["min"]
                max_val = params[key]["max"]
                if max_val > min_val:
                    norm_value = (value - min_val) / (max_val - min_val)
                    normalized[key] = max(0.0, min(1.0, norm_value))
                else:
                    normalized[key] = 0.0
            else:
                normalized[key] = value
        
        return normalized


# ============================================
# User Behavior Scoring
# ============================================

def compute_user_score(
    features: Dict[str, float],
    weights: Dict[str, float],
    normalize: bool = True
) -> float:
    """
    Compute user composite behavior score
    
    Args:
        features: Feature dictionary
        weights: Weight dictionary
        normalize: Whether to normalize features first
    
    Returns:
        Composite score (0-1 range, higher = more likely attack behavior)
    """
    if normalize:
        features = FeatureExtractor.normalize_features(features)
    
    score = 0.0
    total_weight = 0.0
    
    for key, value in features.items():
        weight = weights.get(key, 0.0)
        score += weight * value
        total_weight += weight
    
    if total_weight > 0:
        score = score / total_weight
    
    return score


# ============================================
# User Feature Monitor (UFM Core)
# ============================================

class UserFeatureMonitor:
    """
    User Feature Monitor - Core Class of UFM
    
    Features:
    - Manage all user states
    - Collect Prefill/Decode phase features
    - EWMA smooth user scores
    - Periodic user behavior evaluation
    - Output scores for PAA/PAS use
    """
    
    def __init__(
        self,
        alpha: float = DEFAULT_EWMA_ALPHA,
        evaluation_interval: float = 5.0,
        time_window: float = 60.0,
        auto_cleanup: bool = True,
        inactive_timeout: float = 300.0,
        feature_weights: Optional[Dict[str, float]] = None,
        score_callback: Optional[Callable[[Dict[str, float]], None]] = None,
    ):
        """
        Args:
            alpha: EWMA smoothing factor (for smoothing user scores)
            evaluation_interval: Periodic evaluation interval (seconds)
            time_window: Feature computation time window (seconds)
            auto_cleanup: Whether to auto-cleanup inactive users
            inactive_timeout: Inactive timeout (seconds)
            feature_weights: Feature weight configuration
            score_callback: Score callback function, for notifying PAA/PAS
        """
        self.users: Dict[str, UserState] = {}
        self.feature_weights = FeatureWeights(feature_weights)
        self.ewma_scorer = EWMAScorer(alpha)
        self.alpha = alpha
        
        self.evaluation_interval = evaluation_interval
        self.time_window = time_window
        self.auto_cleanup = auto_cleanup
        self.inactive_timeout = inactive_timeout
        self.score_callback = score_callback
        
        self._lock = threading.RLock()
        self._running = False
        self._eval_thread: Optional[threading.Thread] = None
        
        # Evaluation result cache
        self._latest_scores: Dict[str, float] = {}
        self._latest_raw_scores: Dict[str, float] = {}
        self._latest_eval_time: float = 0.0
        
        logger.info(
            f"UserFeatureMonitor initialized: alpha={alpha}, "
            f"eval_interval={evaluation_interval}s, time_window={time_window}s"
        )
    
    # ==========================================
    # User Management
    # ==========================================
    
    def get_or_create_user(self, user_id: str) -> UserState:
        """Get or create user state"""
        with self._lock:
            if user_id not in self.users:
                self.users[user_id] = UserState(user_id=user_id)
                logger.debug(f"Created new user state: {user_id}")
            return self.users[user_id]
    
    def get_user(self, user_id: str) -> Optional[UserState]:
        """Get user state"""
        with self._lock:
            return self.users.get(user_id)
    
    def remove_user(self, user_id: str) -> bool:
        """Remove user"""
        with self._lock:
            if user_id in self.users:
                del self.users[user_id]
                return True
            return False
    
    def get_all_users(self) -> List[str]:
        """Get all user IDs"""
        with self._lock:
            return list(self.users.keys())
    
    # ==========================================
    # Prefill Phase Feature Collection
    # ==========================================
    
    def on_request_arrival(
        self,
        user_id: str,
        request_id: str,
        prompt_length: int,
        prefill_kv_blocks: Optional[int] = None,
    ) -> None:
        """
        Called when request arrives (prefill phase starts)
        
        Collected features:
        - Request frequency
        - Prompt length
        - Prefill pre-allocated KV blocks
        """
        current_time = time.time()
        
        with self._lock:
            user = self.get_or_create_user(user_id)
            
            record = RequestRecord(
                request_id=request_id,
                arrival_time=current_time,
                prompt_length=prompt_length,
                prefill_kv_blocks=prefill_kv_blocks or 0,
                phase=RequestPhase.PREFILL,
            )
            
            user.request_timestamps.append(current_time)
            user.active_requests[request_id] = record
            user.total_requests += 1
            user.total_prompt_tokens += prompt_length
            user.last_active_at = current_time
            
            if prefill_kv_blocks:
                user.total_prefill_kv_blocks += prefill_kv_blocks
                user.current_kv_blocks_retained += prefill_kv_blocks
                user.peak_kv_blocks_retained = max(
                    user.peak_kv_blocks_retained,
                    user.current_kv_blocks_retained
                )
            
            logger.debug(
                f"Request arrival: user={user_id}, request={request_id}, "
                f"prompt_len={prompt_length}, prefill_kv={prefill_kv_blocks}"
            )
            
            # [BTDEFENSE_DEBUG] UFM request arrival log
            if _HAS_DEBUG:
                debugger = get_debugger()
                if debugger and debugger.is_enabled:
                    debugger.log_ufm_request_arrival(
                        user_id=user_id,
                        request_id=request_id,
                        prompt_length=prompt_length,
                        prefill_kv_blocks=prefill_kv_blocks or 0,
                    )
    
    def on_prefill_complete(
        self,
        user_id: str,
        request_id: str,
        prefill_time: float,
        prefill_kv_blocks: Optional[int] = None,
    ) -> None:
        """Called when prefill completes"""
        with self._lock:
            user = self.get_user(user_id)
            if user and request_id in user.active_requests:
                record = user.active_requests[request_id]
                record.prefill_time = prefill_time
                record.phase = RequestPhase.DECODE
                
                if prefill_kv_blocks and record.prefill_kv_blocks == 0:
                    record.prefill_kv_blocks = prefill_kv_blocks
                    user.total_prefill_kv_blocks += prefill_kv_blocks
                    user.current_kv_blocks_retained += prefill_kv_blocks
                    user.peak_kv_blocks_retained = max(
                        user.peak_kv_blocks_retained,
                        user.current_kv_blocks_retained
                    )
                
                logger.debug(
                    f"Prefill complete: user={user_id}, request={request_id}, "
                    f"time={prefill_time:.3f}s"
                )
    
    # ==========================================
    # Decode Phase Feature Collection
    # ==========================================
    
    def on_kv_block_alloc(
        self,
        user_id: str,
        request_id: str,
        num_blocks: int,
    ) -> None:
        """Called when KV blocks are allocated (decode phase incremental allocation)"""
        with self._lock:
            user = self.get_user(user_id)
            if user:
                if request_id in user.active_requests:
                    user.active_requests[request_id].kv_blocks_allocated += num_blocks
                
                user.total_kv_blocks_allocated += num_blocks
                user.current_kv_blocks_retained += num_blocks
                user.peak_kv_blocks_retained = max(
                    user.peak_kv_blocks_retained,
                    user.current_kv_blocks_retained
                )
                user.last_active_at = time.time()
                
                logger.debug(
                    f"KV block alloc: user={user_id}, blocks={num_blocks}, "
                    f"retained={user.current_kv_blocks_retained}"
                )
                
                # [BTDEFENSE_DEBUG] UFM KV block allocation log
                if _HAS_DEBUG:
                    debugger = get_debugger()
                    if debugger and debugger.is_enabled:
                        debugger.log_ufm_kv_block_alloc(
                            user_id=user_id,
                            request_id=request_id,
                            num_blocks=num_blocks,
                            total_retained=user.current_kv_blocks_retained,
                        )
    
    def on_kv_block_release(
        self,
        user_id: str,
        request_id: str,
        num_blocks: int,
    ) -> None:
        """Called when KV blocks are released"""
        with self._lock:
            user = self.get_user(user_id)
            if user:
                if request_id in user.active_requests:
                    user.active_requests[request_id].kv_blocks_released += num_blocks
                
                user.total_kv_blocks_released += num_blocks
                user.current_kv_blocks_retained = max(
                    0, user.current_kv_blocks_retained - num_blocks
                )
                user.last_active_at = time.time()
                
                logger.debug(
                    f"KV block release: user={user_id}, blocks={num_blocks}, "
                    f"retained={user.current_kv_blocks_retained}"
                )
    
    def on_decode_step(
        self,
        user_id: str,
        request_id: str,
        output_tokens: int = 1,
    ) -> None:
        """Called when decode step completes"""
        with self._lock:
            user = self.get_user(user_id)
            if user and request_id in user.active_requests:
                user.active_requests[request_id].output_length += output_tokens
                user.total_output_tokens += output_tokens
    
    def on_request_complete(
        self,
        user_id: str,
        request_id: str,
        output_length: Optional[int] = None,
    ) -> None:
        """Called when request completes"""
        current_time = time.time()
        
        with self._lock:
            user = self.get_user(user_id)
            if user and request_id in user.active_requests:
                record = user.active_requests[request_id]
                record.completion_time = current_time
                record.phase = RequestPhase.COMPLETED
                record.decode_time = current_time - record.arrival_time - record.prefill_time
                
                if output_length is not None:
                    record.output_length = output_length
                
                user.request_history.append(record)
                del user.active_requests[request_id]
                user.last_active_at = current_time
                
                logger.debug(
                    f"Request complete: user={user_id}, output_len={record.output_length}"
                )
                
                # [BTDEFENSE_DEBUG] UFM request complete log
                if _HAS_DEBUG:
                    debugger = get_debugger()
                    if debugger and debugger.is_enabled:
                        debugger.log_ufm_request_complete(
                            user_id=user_id,
                            request_id=request_id,
                            output_length=record.output_length,
                            kv_blocks_released=record.kv_blocks_allocated + record.prefill_kv_blocks,
                        )
    
    # ==========================================
    # Feature Extraction and Scoring
    # ==========================================
    
    def get_user_features(self, user_id: str) -> Optional[Dict[str, float]]:
        """Get user features"""
        with self._lock:
            user = self.get_user(user_id)
            if user:
                return FeatureExtractor.extract_features(user, self.time_window)
            return None
    
    def get_user_raw_score(self, user_id: str) -> Optional[float]:
        """Get user raw score (without EWMA smoothing)"""
        features = self.get_user_features(user_id)
        if features:
            return compute_user_score(features, self.feature_weights.get_weights())
        return None
    
    def get_user_score(self, user_id: str) -> Optional[float]:
        """Get user EWMA smoothed score"""
        with self._lock:
            user = self.get_user(user_id)
            if user:
                return user.ewma_score
            return None
    
    def get_user_scores_detail(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user score details"""
        with self._lock:
            user = self.get_user(user_id)
            if user:
                return {
                    "raw_score": user.raw_score,
                    "ewma_score": user.ewma_score,
                    "trend": user.get_score_trend(),
                }
            return None
    
    def evaluate_user(self, user_id: str) -> Optional[float]:
        """Evaluate single user"""
        with self._lock:
            user = self.get_user(user_id)
            if not user:
                return None
            
            features = FeatureExtractor.extract_features(user, self.time_window)
            raw_score = compute_user_score(features, self.feature_weights.get_weights())
            ewma_score = user.update_score_with_ewma(raw_score, self.alpha)
            
            return ewma_score
    
    def evaluate_users(self) -> Dict[str, float]:
        """
        Evaluate all users, return EWMA smoothed score dictionary
        
        EWMA Formula: ewma_score = (1 - alpha) * old_ewma + alpha * new_raw
        
        Returns:
            {user_id: ewma_score}
        """
        scores = {}
        raw_scores = {}
        current_time = time.time()
        
        with self._lock:
            for uid, user in self.users.items():
                features = FeatureExtractor.extract_features(user, self.time_window)
                raw_score = compute_user_score(features, self.feature_weights.get_weights())
                raw_scores[uid] = raw_score
                
                ewma_score = user.update_score_with_ewma(raw_score, self.alpha)
                scores[uid] = ewma_score
                
                logger.debug(
                    f"User {uid}: raw={raw_score:.4f}, ewma={ewma_score:.4f}, "
                    f"trend={user.get_score_trend()}"
                )
                
                # [BTDEFENSE_DEBUG] UFM score update log
                if _HAS_DEBUG:
                    debugger = get_debugger()
                    if debugger and debugger.is_enabled:
                        debugger.log_ufm_score_update(
                            user_id=uid,
                            raw_score=raw_score,
                            ewma_score=ewma_score,
                            features=features,
                        )
            
            self._latest_scores = scores.copy()
            self._latest_raw_scores = raw_scores.copy()
            self._latest_eval_time = current_time
        
        # Trigger callback to notify PAA/PAS
        if self.score_callback:
            self.score_callback(scores)
        
        return scores
    
    def get_latest_scores(self) -> Tuple[Dict[str, float], float]:
        """Get latest EWMA score cache"""
        with self._lock:
            return self._latest_scores.copy(), self._latest_eval_time
    
    def get_latest_raw_scores(self) -> Tuple[Dict[str, float], float]:
        """Get latest raw score cache"""
        with self._lock:
            return self._latest_raw_scores.copy(), self._latest_eval_time
    
    def get_scores_for_scheduling(self) -> Dict[str, Dict[str, Any]]:
        """
        Get score info for scheduler use
        
        Returns:
            {user_id: {"ewma_score": x, "raw_score": y, "trend": z, "kv_retained": n}}
        """
        with self._lock:
            result = {}
            for uid, user in self.users.items():
                result[uid] = {
                    "ewma_score": user.ewma_score,
                    "raw_score": user.raw_score,
                    "trend": user.get_score_trend(),
                    "kv_retained": user.current_kv_blocks_retained,
                }
            return result
    
    # ==========================================
    # Periodic Evaluation
    # ==========================================
    
    def start_periodic_evaluation(self) -> None:
        """Start periodic evaluation thread"""
        if self._running:
            return
        
        self._running = True
        self._eval_thread = threading.Thread(
            target=self._evaluation_loop,
            daemon=True,
            name="UFM-Evaluation"
        )
        self._eval_thread.start()
        logger.info("Started periodic evaluation thread")
    
    def stop_periodic_evaluation(self) -> None:
        """Stop periodic evaluation thread"""
        self._running = False
        if self._eval_thread:
            self._eval_thread.join(timeout=5.0)
            self._eval_thread = None
        logger.info("Stopped periodic evaluation thread")
    
    def _evaluation_loop(self) -> None:
        """Evaluation loop"""
        while self._running:
            try:
                scores = self.evaluate_users()
                
                if self.auto_cleanup:
                    self._cleanup_inactive_users()
                
                self._on_evaluation_complete(scores)
                
            except Exception as e:
                logger.error(f"Error in evaluation loop: {e}")
            
            time.sleep(self.evaluation_interval)
    
    def _cleanup_inactive_users(self) -> None:
        """Cleanup inactive users"""
        current_time = time.time()
        inactive_users = []
        
        with self._lock:
            for uid, user in self.users.items():
                if (current_time - user.last_active_at > self.inactive_timeout
                    and not user.active_requests):
                    inactive_users.append(uid)
            
            for uid in inactive_users:
                del self.users[uid]
        
        if inactive_users:
            logger.info(f"Cleaned up {len(inactive_users)} inactive users")
    
    def _on_evaluation_complete(self, scores: Dict[str, float]) -> None:
        """Evaluation complete callback"""
        # Can do the following here:
        # - Send scores to PAA/PAS
        # - Trigger high-risk user alerts
        # - Record metrics
        pass
    
    # ==========================================
    # Weight and Parameter Management
    # ==========================================
    
    def set_feature_weights(self, new_weights: Dict[str, float]) -> None:
        """Set feature weights"""
        self.feature_weights.set_weights(new_weights)
    
    def get_weights(self) -> Dict[str, float]:
        """Get feature weights"""
        return self.feature_weights.get_weights()
    
    def set_ewma_alpha(self, alpha: float) -> None:
        """Set EWMA smoothing factor"""
        if 0 < alpha < 1:
            self.alpha = alpha
            self.ewma_scorer.set_alpha(alpha)
        else:
            raise ValueError("Alpha must be between 0 and 1")
    
    def get_ewma_alpha(self) -> float:
        """Get EWMA smoothing factor"""
        return self.alpha
    
    # ==========================================
    # Statistics and Debugging
    # ==========================================
    
    def get_stats(self) -> Dict[str, Any]:
        """Get monitor statistics"""
        with self._lock:
            total_requests = sum(u.total_requests for u in self.users.values())
            total_active = sum(len(u.active_requests) for u in self.users.values())
            total_kv_retained = sum(u.current_kv_blocks_retained for u in self.users.values())
            
            return {
                "num_users": len(self.users),
                "total_requests": total_requests,
                "active_requests": total_active,
                "total_kv_blocks_retained": total_kv_retained,
                "latest_eval_time": self._latest_eval_time,
                "evaluation_running": self._running,
                "ewma_alpha": self.alpha,
                "feature_weights": self.feature_weights.get_weights(),
            }
    
    def get_user_summary(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user summary info"""
        with self._lock:
            user = self.get_user(user_id)
            if not user:
                return None
            
            return {
                "user_id": user.user_id,
                "total_requests": user.total_requests,
                "active_requests": len(user.active_requests),
                "total_prompt_tokens": user.total_prompt_tokens,
                "total_output_tokens": user.total_output_tokens,
                "prefill_kv_blocks": user.total_prefill_kv_blocks,
                "decode_kv_allocated": user.total_kv_blocks_allocated,
                "current_kv_retained": user.current_kv_blocks_retained,
                "peak_kv_retained": user.peak_kv_blocks_retained,
                "raw_score": user.raw_score,
                "ewma_score": user.ewma_score,
                "score_trend": user.get_score_trend(),
                "last_active": user.last_active_at,
                "features": FeatureExtractor.extract_features(user, self.time_window),
            }


# ============================================
# Global Singleton
# ============================================

_global_monitor: Optional[UserFeatureMonitor] = None


def get_global_monitor() -> UserFeatureMonitor:
    """Get global UFM instance"""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = UserFeatureMonitor()
    return _global_monitor


def init_global_monitor(**kwargs) -> UserFeatureMonitor:
    """Initialize global UFM instance"""
    global _global_monitor
    _global_monitor = UserFeatureMonitor(**kwargs)
    return _global_monitor
