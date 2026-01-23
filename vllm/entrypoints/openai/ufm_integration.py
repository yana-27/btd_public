"""
UFM and vLLM OpenAI API Integration Module

Features:
1. Associate user_id with request_id
2. Trigger UFM callbacks at each request phase
3. Provide user_id -> request_id mapping queries

Usage:
1. Import and use in serving_completion.py
2. Or use as standalone middleware
"""

import time
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Any, Tuple
from collections import deque

from vllm.logger import init_logger

# Lazy import UFM to avoid circular dependency
_ufm_module = None

logger = init_logger(__name__)


def _get_ufm_module():
    """Lazy import UFM module"""
    global _ufm_module
    if _ufm_module is None:
        try:
            from vllm import user_feature_monitor
            _ufm_module = user_feature_monitor
        except ImportError:
            logger.warning("UFM module not found, UFM integration disabled")
    return _ufm_module


# ============================================
# User-Request Mapping Manager
# ============================================

@dataclass
class RequestInfo:
    """Request Information"""
    request_id: str                         # Server generated request_id
    user_id: str                            # Client provided user_id
    arrival_time: float                     # Request arrival time
    prompt_length: int = 0                  # Prompt token count
    status: str = "pending"                 # pending, prefilling, decoding, completed
    prefill_time: float = 0.0
    decode_start_time: float = 0.0
    completion_time: float = 0.0
    output_length: int = 0
    prefill_kv_blocks: int = 0
    decode_kv_blocks: int = 0


class UserRequestMapper:
    """
    User-Request Mapping Manager
    
    Manages bidirectional mapping between user_id and request_id
    """
    
    def __init__(self, max_history: int = 1000):
        self._lock = threading.RLock()
        
        # request_id -> RequestInfo
        self._requests: Dict[str, RequestInfo] = {}
        
        # user_id -> Set[request_id] (currently active requests)
        self._user_active_requests: Dict[str, Set[str]] = defaultdict(set)
        
        # user_id -> deque[request_id] (request history for queries)
        self._user_request_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=max_history)
        )
        
        # Global request history (in time order)
        self._global_history: deque = deque(maxlen=max_history * 10)
    
    def register_request(
        self,
        request_id: str,
        user_id: Optional[str],
        prompt_length: int = 0,
    ) -> RequestInfo:
        """
        Register new request, establish user_id <-> request_id mapping
        
        Args:
            request_id: Server generated request_id
            user_id: Client provided user_id (optional)
            prompt_length: Prompt token count
        
        Returns:
            RequestInfo object
        """
        if user_id is None:
            user_id = "anonymous"
        
        with self._lock:
            info = RequestInfo(
                request_id=request_id,
                user_id=user_id,
                arrival_time=time.time(),
                prompt_length=prompt_length,
                status="pending",
            )
            
            self._requests[request_id] = info
            self._user_active_requests[user_id].add(request_id)
            self._user_request_history[user_id].append(request_id)
            self._global_history.append((time.time(), request_id, user_id))
            
            logger.debug(f"Registered request: {request_id} -> user: {user_id}")
            
            return info
    
    def get_request_info(self, request_id: str) -> Optional[RequestInfo]:
        """Get request info"""
        with self._lock:
            return self._requests.get(request_id)
    
    def get_user_by_request(self, request_id: str) -> Optional[str]:
        """Get user_id by request_id"""
        with self._lock:
            info = self._requests.get(request_id)
            return info.user_id if info else None
    
    def get_requests_by_user(self, user_id: str, active_only: bool = True) -> List[str]:
        """Get user's request list"""
        with self._lock:
            if active_only:
                return list(self._user_active_requests.get(user_id, set()))
            else:
                return list(self._user_request_history.get(user_id, []))
    
    def update_request_status(
        self,
        request_id: str,
        status: str,
        **kwargs
    ) -> bool:
        """Update request status"""
        with self._lock:
            info = self._requests.get(request_id)
            if info:
                info.status = status
                for k, v in kwargs.items():
                    if hasattr(info, k):
                        setattr(info, k, v)
                return True
            return False
    
    def complete_request(self, request_id: str, output_length: int = 0) -> Optional[RequestInfo]:
        """Mark request as completed"""
        with self._lock:
            info = self._requests.get(request_id)
            if info:
                info.status = "completed"
                info.completion_time = time.time()
                info.output_length = output_length
                
                # Remove from active requests
                self._user_active_requests[info.user_id].discard(request_id)
                
                return info
            return None
    
    def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Get user statistics"""
        with self._lock:
            active = self._user_active_requests.get(user_id, set())
            history = self._user_request_history.get(user_id, [])
            
            return {
                "user_id": user_id,
                "active_requests": len(active),
                "total_requests": len(history),
                "active_request_ids": list(active),
            }
    
    def get_all_mappings(self) -> Dict[str, List[str]]:
        """Get all user_id -> request_ids mappings"""
        with self._lock:
            return {
                uid: list(reqs) 
                for uid, reqs in self._user_active_requests.items()
                if reqs
            }
    
    def cleanup_old_requests(self, max_age: float = 3600.0) -> int:
        """Cleanup expired requests"""
        current_time = time.time()
        cleaned = 0
        
        with self._lock:
            expired = [
                rid for rid, info in self._requests.items()
                if info.status == "completed" and 
                   current_time - info.completion_time > max_age
            ]
            
            for rid in expired:
                del self._requests[rid]
                cleaned += 1
        
        return cleaned


# ============================================
# UFM Integration Helper
# ============================================

class UFMIntegration:
    """
    UFM Integration Helper
    
    Provides convenient methods to trigger UFM callbacks in vLLM server
    """
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.mapper = UserRequestMapper()
        self._ufm = None
    
    def _get_ufm(self):
        """Get UFM instance"""
        if self._ufm is None:
            ufm_module = _get_ufm_module()
            if ufm_module:
                self._ufm = ufm_module.get_global_monitor()
        return self._ufm
    
    def on_request_arrival(
        self,
        request_id: str,
        user_id: Optional[str],
        prompt_length: int,
        prefill_kv_blocks: int = 0,
    ) -> RequestInfo:
        """
        Called when request arrives
        
        Args:
            request_id: Server generated request_id (e.g., cmpl-xxx)
            user_id: Client provided user_id (from request.user)
            prompt_length: Prompt token count
            prefill_kv_blocks: Estimated prefill KV blocks
        
        Returns:
            RequestInfo object
        """
        # Register mapping
        info = self.mapper.register_request(request_id, user_id, prompt_length)
        info.prefill_kv_blocks = prefill_kv_blocks
        
        # Trigger UFM callback
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_request_arrival(
                    user_id=info.user_id,
                    request_id=request_id,
                    prompt_length=prompt_length,
                    prefill_kv_blocks=prefill_kv_blocks,
                )
        
        logger.info(f"Request arrival: request_id={request_id}, user_id={info.user_id}, "
                   f"prompt_len={prompt_length}")
        
        return info
    
    def on_prefill_complete(
        self,
        request_id: str,
        prefill_time: float,
        prefill_kv_blocks: Optional[int] = None,
    ) -> None:
        """Called when prefill completes"""
        info = self.mapper.get_request_info(request_id)
        if not info:
            return
        
        self.mapper.update_request_status(
            request_id, 
            "decoding",
            prefill_time=prefill_time,
            decode_start_time=time.time(),
        )
        
        if prefill_kv_blocks:
            info.prefill_kv_blocks = prefill_kv_blocks
        
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_prefill_complete(
                    user_id=info.user_id,
                    request_id=request_id,
                    prefill_time=prefill_time,
                    prefill_kv_blocks=prefill_kv_blocks,
                )
    
    def on_kv_block_alloc(
        self,
        request_id: str,
        num_blocks: int,
    ) -> None:
        """Called when KV blocks are allocated"""
        info = self.mapper.get_request_info(request_id)
        if not info:
            return
        
        info.decode_kv_blocks += num_blocks
        
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_kv_block_alloc(
                    user_id=info.user_id,
                    request_id=request_id,
                    num_blocks=num_blocks,
                )
    
    def on_kv_block_release(
        self,
        request_id: str,
        num_blocks: int,
    ) -> None:
        """Called when KV blocks are released"""
        info = self.mapper.get_request_info(request_id)
        if not info:
            return
        
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_kv_block_release(
                    user_id=info.user_id,
                    request_id=request_id,
                    num_blocks=num_blocks,
                )
    
    def on_decode_step(
        self,
        request_id: str,
        output_tokens: int = 1,
    ) -> None:
        """Called when decode step completes"""
        info = self.mapper.get_request_info(request_id)
        if not info:
            return
        
        info.output_length += output_tokens
        
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_decode_step(
                    user_id=info.user_id,
                    request_id=request_id,
                    output_tokens=output_tokens,
                )
    
    def on_request_complete(
        self,
        request_id: str,
        output_length: Optional[int] = None,
    ) -> Optional[RequestInfo]:
        """Called when request completes"""
        info = self.mapper.complete_request(request_id, output_length or 0)
        if not info:
            return None
        
        if self.enabled:
            ufm = self._get_ufm()
            if ufm:
                ufm.on_request_complete(
                    user_id=info.user_id,
                    request_id=request_id,
                    output_length=info.output_length,
                )
        
        logger.info(f"Request complete: request_id={request_id}, user_id={info.user_id}, "
                   f"output_len={info.output_length}")
        
        return info
    
    def get_user_by_request(self, request_id: str) -> Optional[str]:
        """Get user_id by request_id"""
        return self.mapper.get_user_by_request(request_id)
    
    def get_requests_by_user(self, user_id: str) -> List[str]:
        """Get all request_ids by user_id"""
        return self.mapper.get_requests_by_user(user_id)
    
    def get_request_info(self, request_id: str) -> Optional[RequestInfo]:
        """Get request detailed info"""
        return self.mapper.get_request_info(request_id)
    
    def get_all_mappings(self) -> Dict[str, List[str]]:
        """Get all user_id -> request_ids mappings"""
        return self.mapper.get_all_mappings()


# ============================================
# Global Instance
# ============================================

_global_ufm_integration: Optional[UFMIntegration] = None


def get_ufm_integration() -> UFMIntegration:
    """Get global UFM integration instance"""
    global _global_ufm_integration
    if _global_ufm_integration is None:
        _global_ufm_integration = UFMIntegration(enabled=True)
    return _global_ufm_integration


def init_ufm_integration(enabled: bool = True) -> UFMIntegration:
    """Initialize global UFM integration instance"""
    global _global_ufm_integration
    _global_ufm_integration = UFMIntegration(enabled=enabled)
    return _global_ufm_integration
