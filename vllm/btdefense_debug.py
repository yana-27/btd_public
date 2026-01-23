"""
BTDefense Debug Logging Module

Features:
1. When UFM/PAA/PAS is enabled, output debug logs with identifiers at key points
2. Record scheduling request methods, order and inference order to temporary files

Usage:
    from vllm.btdefense_debug import BTDefenseDebugger, get_debugger

    # Get global debugger instance
    debugger = get_debugger()
    
    # Enable debugging
    debugger.enable()
    
    # Log at key points
    debugger.log_ufm("on_request_arrival", user_id="user_1", request_id="req_1")
    debugger.log_paa("compute_thresholds", t_low=0.3, t_high=0.6)
    debugger.log_pas("schedule_order", order=["req_1", "req_2"])
    
    # Record scheduling order
    debugger.record_scheduling_event("waiting_queue_sorted", [...])
    debugger.record_inference_order("batch_1", [...])
"""

import os
import json
import time
import threading
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

# ============================================
# Debug Log Prefix Identifiers
# ============================================

# Used to clearly identify this as a debug log in the output
DEBUG_PREFIX = "[BTDEFENSE_DEBUG]"
UFM_PREFIX = f"{DEBUG_PREFIX}[UFM]"
PAA_PREFIX = f"{DEBUG_PREFIX}[PAA]"
PAS_PREFIX = f"{DEBUG_PREFIX}[PAS]"
SCHEDULER_PREFIX = f"{DEBUG_PREFIX}[SCHEDULER]"


# ============================================
# Scheduling Event Data Structures
# ============================================

@dataclass
class SchedulingEvent:
    """Scheduling event record"""
    timestamp: float
    event_type: str  # waiting_sorted, prefill_scheduled, decode_scheduled, preempted, etc.
    request_ids: List[str]
    priorities: Dict[str, int] = field(default_factory=dict)  # request_id -> priority
    user_ids: Dict[str, str] = field(default_factory=dict)    # request_id -> user_id
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "time_str": datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S.%f"),
            "event_type": self.event_type,
            "request_ids": self.request_ids,
            "priorities": self.priorities,
            "user_ids": self.user_ids,
            "details": self.details,
        }


@dataclass
class InferenceRecord:
    """Inference record"""
    timestamp: float
    batch_id: str
    request_ids: List[str]
    phase: str  # prefill, decode
    priorities: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "time_str": datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S.%f"),
            "batch_id": self.batch_id,
            "request_ids": self.request_ids,
            "phase": self.phase,
            "priorities": self.priorities,
        }


# ============================================
# BTDefense Debugger
# ============================================

class BTDefenseDebugger:
    """
    BTDefense Debugger
    
    Provides unified debug logging interface for recording key point information
    when UFM/PAA/PAS is enabled
    """
    
    def __init__(
        self,
        enabled: bool = False,
        log_to_console: bool = True,
        log_to_file: bool = True,
        output_dir: Optional[str] = None,
    ):
        """
        Args:
            enabled: Whether debugging is enabled
            log_to_console: Whether to output to console
            log_to_file: Whether to output to file
            output_dir: Output directory, defaults to temp directory
        """
        self._enabled = enabled
        self._log_to_console = log_to_console
        self._log_to_file = log_to_file
        
        # Output directory
        if output_dir:
            self._output_dir = Path(output_dir)
        else:
            self._output_dir = Path(tempfile.gettempdir()) / "btdefense_debug"
        
        # Ensure directory exists
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # Scheduling event records
        self._scheduling_events: List[SchedulingEvent] = []
        self._inference_records: List[InferenceRecord] = []
        
        # Thread lock
        self._lock = threading.RLock()
        
        # Session ID
        self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Component enabled status
        self._ufm_enabled = False
        self._paa_enabled = False
        self._pas_enabled = False
        
        # Statistics counters
        self._log_counts = {
            "ufm": 0,
            "paa": 0,
            "pas": 0,
            "scheduler": 0,
        }
        
        if enabled:
            logger.info(f"{DEBUG_PREFIX} BTDefense Debugger initialized, output_dir={self._output_dir}")
    
    # ==========================================
    # Enable/Disable Control
    # ==========================================
    
    def enable(self) -> None:
        """Enable debugging"""
        self._enabled = True
        logger.info(f"{DEBUG_PREFIX} Debugger ENABLED")
    
    def disable(self) -> None:
        """Disable debugging"""
        self._enabled = False
        logger.info(f"{DEBUG_PREFIX} Debugger DISABLED")
    
    def set_component_status(
        self,
        ufm_enabled: bool = False,
        paa_enabled: bool = False,
        pas_enabled: bool = False,
    ) -> None:
        """Set component enabled status"""
        self._ufm_enabled = ufm_enabled
        self._paa_enabled = paa_enabled
        self._pas_enabled = pas_enabled
        logger.info(
            f"{DEBUG_PREFIX} Component status: "
            f"UFM={ufm_enabled}, PAA={paa_enabled}, PAS={pas_enabled}"
        )
    
    @property
    def is_enabled(self) -> bool:
        return self._enabled
    
    # ==========================================
    # UFM Debug Logging
    # ==========================================
    
    def log_ufm(self, event: str, **kwargs) -> None:
        """
        Log UFM debug message
        
        Args:
            event: Event name
            **kwargs: Event parameters
        """
        if not self._enabled or not self._ufm_enabled:
            return
        
        with self._lock:
            self._log_counts["ufm"] += 1
            msg = self._format_log(UFM_PREFIX, event, kwargs)
            self._output_log(msg)
    
    def log_ufm_request_arrival(
        self,
        user_id: str,
        request_id: str,
        prompt_length: int,
        prefill_kv_blocks: int = 0,
    ) -> None:
        """Log request arrival"""
        self.log_ufm(
            "REQUEST_ARRIVAL",
            user_id=user_id,
            request_id=request_id,
            prompt_length=prompt_length,
            prefill_kv_blocks=prefill_kv_blocks,
        )
    
    def log_ufm_score_update(
        self,
        user_id: str,
        raw_score: float,
        ewma_score: float,
        features: Optional[Dict[str, float]] = None,
    ) -> None:
        """Log user score update"""
        self.log_ufm(
            "SCORE_UPDATE",
            user_id=user_id,
            raw_score=f"{raw_score:.4f}",
            ewma_score=f"{ewma_score:.4f}",
            features=features,
        )
    
    def log_ufm_kv_block_alloc(
        self,
        user_id: str,
        request_id: str,
        num_blocks: int,
        total_retained: int,
    ) -> None:
        """Log KV block allocation"""
        self.log_ufm(
            "KV_BLOCK_ALLOC",
            user_id=user_id,
            request_id=request_id,
            num_blocks=num_blocks,
            total_retained=total_retained,
        )
    
    def log_ufm_request_complete(
        self,
        user_id: str,
        request_id: str,
        output_length: int,
        kv_blocks_released: int,
    ) -> None:
        """Log request completion"""
        self.log_ufm(
            "REQUEST_COMPLETE",
            user_id=user_id,
            request_id=request_id,
            output_length=output_length,
            kv_blocks_released=kv_blocks_released,
        )
    
    # ==========================================
    # PAA Debug Logging
    # ==========================================
    
    def log_paa(self, event: str, **kwargs) -> None:
        """
        Log PAA debug message
        
        Args:
            event: Event name
            **kwargs: Event parameters
        """
        if not self._enabled or not self._paa_enabled:
            return
        
        with self._lock:
            self._log_counts["paa"] += 1
            msg = self._format_log(PAA_PREFIX, event, kwargs)
            self._output_log(msg)
    
    def log_paa_threshold_update(
        self,
        kv_avail_ratio: float,
        t_low_old: float,
        t_low_new: float,
        t_high_old: float,
        t_high_new: float,
    ) -> None:
        """Log threshold update"""
        self.log_paa(
            "THRESHOLD_UPDATE",
            kv_avail_ratio=f"{kv_avail_ratio:.4f}",
            t_low=f"{t_low_old:.4f} -> {t_low_new:.4f}",
            t_high=f"{t_high_old:.4f} -> {t_high_new:.4f}",
        )
    
    def log_paa_priority_assign(
        self,
        user_id: str,
        behavior_score: float,
        t_low: float,
        t_high: float,
        priority: str,
    ) -> None:
        """Log priority assignment"""
        self.log_paa(
            "PRIORITY_ASSIGN",
            user_id=user_id,
            behavior_score=f"{behavior_score:.4f}",
            thresholds=f"[{t_low:.4f}, {t_high:.4f}]",
            priority=priority,
        )
    
    def log_paa_request_register(
        self,
        request_id: str,
        user_id: str,
        priority: str,
    ) -> None:
        """Log request registration"""
        self.log_paa(
            "REQUEST_REGISTER",
            request_id=request_id,
            user_id=user_id,
            priority=priority,
        )
    
    # ==========================================
    # PAS Debug Logging
    # ==========================================
    
    def log_pas(self, event: str, **kwargs) -> None:
        """
        Log PAS debug message
        
        Args:
            event: Event name
            **kwargs: Event parameters
        """
        if not self._enabled or not self._pas_enabled:
            return
        
        with self._lock:
            self._log_counts["pas"] += 1
            msg = self._format_log(PAS_PREFIX, event, kwargs)
            self._output_log(msg)
    
    def log_pas_queue_sorted(
        self,
        queue_type: str,
        before_order: List[str],
        after_order: List[str],
        priorities: Dict[str, int],
    ) -> None:
        """Log queue sorting"""
        self.log_pas(
            "QUEUE_SORTED",
            queue_type=queue_type,
            before_order=before_order[:10],  # Only log first 10
            after_order=after_order[:10],
            priorities={k: v for k, v in list(priorities.items())[:10]},
        )
    
    def log_pas_scheduling_decision(
        self,
        request_id: str,
        user_id: str,
        priority: int,
        action: str,  # scheduled, delayed, preempted
    ) -> None:
        """Log scheduling decision"""
        self.log_pas(
            "SCHEDULING_DECISION",
            request_id=request_id,
            user_id=user_id,
            priority=priority,
            action=action,
        )
    
    def log_pas_preemption(
        self,
        victim_request_id: str,
        victim_user_id: str,
        victim_priority: int,
        reason: str,
        kv_usage: Optional[float] = None,
    ) -> None:
        """Log preemption decision"""
        self.log_pas(
            "PREEMPTION",
            victim_request_id=victim_request_id,
            victim_user_id=victim_user_id,
            victim_priority=victim_priority,
            reason=reason,
            kv_usage=f"{kv_usage:.2%}" if kv_usage else "N/A",
        )
    
    # ==========================================
    # Scheduler Debug Logging
    # ==========================================
    
    def log_scheduler(self, event: str, **kwargs) -> None:
        """
        Log Scheduler debug message
        
        Args:
            event: Event name
            **kwargs: Event parameters
        """
        if not self._enabled:
            return
        
        with self._lock:
            self._log_counts["scheduler"] += 1
            msg = self._format_log(SCHEDULER_PREFIX, event, kwargs)
            self._output_log(msg)
    
    # ==========================================
    # Scheduling Order Recording (Write to File)
    # ==========================================
    
    def record_scheduling_event(
        self,
        event_type: str,
        request_ids: List[str],
        priorities: Optional[Dict[str, int]] = None,
        user_ids: Optional[Dict[str, str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record scheduling event
        
        Args:
            event_type: Event type (waiting_sorted, prefill_scheduled, decode_scheduled, preempted)
            request_ids: Request ID list (in scheduling order)
            priorities: request_id -> priority mapping
            user_ids: request_id -> user_id mapping
            details: Additional details
        """
        if not self._enabled:
            return
        
        event = SchedulingEvent(
            timestamp=time.time(),
            event_type=event_type,
            request_ids=request_ids,
            priorities=priorities or {},
            user_ids=user_ids or {},
            details=details or {},
        )
        
        with self._lock:
            self._scheduling_events.append(event)
        
        # Write to file in real-time
        self._append_to_scheduling_log(event)
    
    def record_inference_order(
        self,
        batch_id: str,
        request_ids: List[str],
        phase: str,
        priorities: Optional[Dict[str, int]] = None,
    ) -> None:
        """
        Record inference order
        
        Args:
            batch_id: Batch ID
            request_ids: Request ID list (inference order)
            phase: Phase (prefill, decode)
            priorities: request_id -> priority mapping
        """
        if not self._enabled:
            return
        
        record = InferenceRecord(
            timestamp=time.time(),
            batch_id=batch_id,
            request_ids=request_ids,
            phase=phase,
            priorities=priorities or {},
        )
        
        with self._lock:
            self._inference_records.append(record)
        
        # Write to file in real-time
        self._append_to_inference_log(record)
    
    # ==========================================
    # File Output
    # ==========================================
    
    def _format_log(self, prefix: str, event: str, params: dict) -> str:
        """Format log message"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        params_str = ", ".join(f"{k}={v}" for k, v in params.items())
        return f"{timestamp} {prefix} {event}: {params_str}"
    
    def _output_log(self, msg: str) -> None:
        """Output log"""
        if self._log_to_console:
            logger.info(msg)
        
        if self._log_to_file:
            self._append_to_debug_log(msg)
    
    def _append_to_debug_log(self, msg: str) -> None:
        """Append to debug log file"""
        log_file = self._output_dir / f"debug_log_{self._session_id}.txt"
        with open(log_file, "a") as f:
            f.write(msg + "\n")
    
    def _append_to_scheduling_log(self, event: SchedulingEvent) -> None:
        """Append to scheduling event log file"""
        log_file = self._output_dir / f"scheduling_events_{self._session_id}.jsonl"
        with open(log_file, "a") as f:
            f.write(json.dumps(event.to_dict()) + "\n")
    
    def _append_to_inference_log(self, record: InferenceRecord) -> None:
        """Append to inference order log file"""
        log_file = self._output_dir / f"inference_order_{self._session_id}.jsonl"
        with open(log_file, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
    
    # ==========================================
    # Summary and Export
    # ==========================================
    
    def get_summary(self) -> Dict[str, Any]:
        """Get debug summary"""
        with self._lock:
            return {
                "session_id": self._session_id,
                "enabled": self._enabled,
                "components": {
                    "ufm": self._ufm_enabled,
                    "paa": self._paa_enabled,
                    "pas": self._pas_enabled,
                },
                "log_counts": self._log_counts.copy(),
                "scheduling_events_count": len(self._scheduling_events),
                "inference_records_count": len(self._inference_records),
                "output_dir": str(self._output_dir),
            }
    
    def export_full_log(self, output_path: Optional[str] = None) -> str:
        """Export complete log to JSON file"""
        if output_path is None:
            output_path = str(self._output_dir / f"full_debug_{self._session_id}.json")
        
        with self._lock:
            data = {
                "summary": self.get_summary(),
                "scheduling_events": [e.to_dict() for e in self._scheduling_events],
                "inference_records": [r.to_dict() for r in self._inference_records],
            }
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"{DEBUG_PREFIX} Full debug log exported to: {output_path}")
        return output_path
    
    def get_output_files(self) -> Dict[str, str]:
        """Get output file paths"""
        return {
            "debug_log": str(self._output_dir / f"debug_log_{self._session_id}.txt"),
            "scheduling_events": str(self._output_dir / f"scheduling_events_{self._session_id}.jsonl"),
            "inference_order": str(self._output_dir / f"inference_order_{self._session_id}.jsonl"),
        }
    
    def reset(self) -> None:
        """Reset debugger"""
        with self._lock:
            self._scheduling_events.clear()
            self._inference_records.clear()
            self._log_counts = {k: 0 for k in self._log_counts}
            self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.info(f"{DEBUG_PREFIX} Debugger reset, new session_id={self._session_id}")


# ============================================
# Global Debugger Instance
# ============================================

_global_debugger: Optional[BTDefenseDebugger] = None


def get_debugger() -> BTDefenseDebugger:
    """Get global debugger instance"""
    global _global_debugger
    if _global_debugger is None:
        _global_debugger = BTDefenseDebugger(enabled=False)
    return _global_debugger


def init_debugger(
    enabled: bool = True,
    output_dir: Optional[str] = None,
    ufm_enabled: bool = False,
    paa_enabled: bool = False,
    pas_enabled: bool = False,
) -> BTDefenseDebugger:
    """
    Initialize global debugger
    
    Args:
        enabled: Whether debugging is enabled
        output_dir: Output directory
        ufm_enabled: Whether UFM is enabled
        paa_enabled: Whether PAA is enabled
        pas_enabled: Whether PAS is enabled
    
    Returns:
        Debugger instance
    """
    global _global_debugger
    _global_debugger = BTDefenseDebugger(
        enabled=enabled,
        output_dir=output_dir,
    )
    _global_debugger.set_component_status(
        ufm_enabled=ufm_enabled,
        paa_enabled=paa_enabled,
        pas_enabled=pas_enabled,
    )
    return _global_debugger


# ============================================
# Convenience Functions
# ============================================

def debug_enabled() -> bool:
    """Check if debugging is enabled"""
    return get_debugger().is_enabled


def log_ufm(event: str, **kwargs) -> None:
    """Log UFM debug message"""
    get_debugger().log_ufm(event, **kwargs)


def log_paa(event: str, **kwargs) -> None:
    """Log PAA debug message"""
    get_debugger().log_paa(event, **kwargs)


def log_pas(event: str, **kwargs) -> None:
    """Log PAS debug message"""
    get_debugger().log_pas(event, **kwargs)


def log_scheduler(event: str, **kwargs) -> None:
    """Log Scheduler debug message"""
    get_debugger().log_scheduler(event, **kwargs)


def record_scheduling(event_type: str, request_ids: List[str], **kwargs) -> None:
    """Record scheduling event"""
    get_debugger().record_scheduling_event(event_type, request_ids, **kwargs)


def record_inference(batch_id: str, request_ids: List[str], phase: str, **kwargs) -> None:
    """Record inference order"""
    get_debugger().record_inference_order(batch_id, request_ids, phase, **kwargs)
