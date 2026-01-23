"""
User Feature Monitor (UFM) Usage Example

Demonstrates how to:
1. Initialize UFM
2. Collect Prefill/Decode phase features
3. Get user scores (raw score + EWMA smoothed score)
4. EWMA smoothing mechanism: current score vs historical score
5. Integrate with scheduler (PAA/PAS)
"""

import sys
import os

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import random
from typing import Dict

from vllm.user_feature_monitor import (
    UserFeatureMonitor,
    UserState,
    FeatureWeights,
    EWMAScorer,
    FeatureExtractor,
    compute_user_score,
    get_global_monitor,
    init_global_monitor,
)


# ============================================
# Example 1: Basic Usage + EWMA Score Smoothing
# ============================================

def example_basic_usage():
    """Basic usage example"""
    print("\n" + "=" * 60)
    print("Example 1: Basic Usage + EWMA Score Smoothing")
    print("=" * 60)
    
    # 1. Create UFM instance
    ufm = UserFeatureMonitor(
        alpha=0.3,                    # EWMA smoothing factor (0.3 = new score 30%, historical 70%)
        evaluation_interval=5.0,
        time_window=60.0,
    )
    
    print(f"[INFO] EWMA alpha = {ufm.get_ewma_alpha()} (new score weight)")
    print(f"[INFO] Feature weights: {ufm.get_weights()}")
    
    # 2. Simulate multiple requests from user, observe EWMA score changes
    user_id = "user_001"
    
    print("\n[Refresh] Simulating 5 requests, observing EWMA score changes...")
    print("   (KV retention increases, simulating potential attack behavior)")
    
    for i in range(5):
        request_id = f"req_{i:03d}"
        
        # Simulate request (KV retention increases each time)
        ufm.on_request_arrival(
            user_id, request_id, 
            prompt_length=256 + i * 100,
            prefill_kv_blocks=10 + i * 5
        )
        ufm.on_prefill_complete(user_id, request_id, prefill_time=0.1)
        ufm.on_kv_block_alloc(user_id, request_id, num_blocks=5 + i * 3)
        
        for _ in range(50):
            ufm.on_decode_step(user_id, request_id, output_tokens=1)
        
        # Only release partial KV blocks (simulating abnormal behavior)
        ufm.on_kv_block_release(user_id, request_id, num_blocks=3)
        ufm.on_request_complete(user_id, request_id, output_length=50)
        
        # Evaluate user
        ufm.evaluate_users()
        
        # Get score details
        detail = ufm.get_user_scores_detail(user_id)
        print(f"   Request {i+1}: raw={detail['raw_score']:.4f}, "
              f"ewma={detail['ewma_score']:.4f}, trend={detail['trend']}")
    
    # 3. Get final user summary
    summary = ufm.get_user_summary(user_id)
    print(f"\n[Summary] Final user summary:")
    print(f"   Total requests: {summary['total_requests']}")
    print(f"   Prefill KV blocks: {summary['prefill_kv_blocks']}")
    print(f"   Decode KV allocated: {summary['decode_kv_allocated']}")
    print(f"   Current KV retained: {summary['current_kv_retained']}")
    print(f"   Raw score: {summary['raw_score']:.4f}")
    print(f"   EWMA score: {summary['ewma_score']:.4f}")
    print(f"   Score trend: {summary['score_trend']}")
    
    return ufm


# ============================================
# Example 2: Multi-user Concurrent Simulation
# ============================================

def example_multi_user_simulation():
    """Multi-user concurrent simulation"""
    print("\n" + "=" * 60)
    print("Example 2: Multi-user Concurrent Simulation")
    print("=" * 60)
    
    ufm = UserFeatureMonitor(alpha=0.3, time_window=30.0)
    
    # Simulate users with different behavior patterns
    user_configs = {
        "normal_user": {
            "request_count": 5,
            "prompt_len_range": (100, 500),
            "prefill_kv_range": (5, 15),
            "decode_kv_range": (2, 8),
            "release_ratio": 1.0,  # Release all
        },
        "high_freq_user": {
            "request_count": 15,
            "prompt_len_range": (50, 100),
            "prefill_kv_range": (2, 5),
            "decode_kv_range": (1, 3),
            "release_ratio": 0.9,
        },
        "kv_hoarder": {  # Potential attacker
            "request_count": 8,
            "prompt_len_range": (500, 1000),
            "prefill_kv_range": (30, 60),
            "decode_kv_range": (15, 30),
            "release_ratio": 0.2,  # Only release 20%
        },
        "burst_user": {
            "request_count": 10,
            "prompt_len_range": (200, 400),
            "prefill_kv_range": (10, 20),
            "decode_kv_range": (5, 10),
            "release_ratio": 0.8,
        },
    }
    
    # Simulate requests
    for user_id, config in user_configs.items():
        for i in range(config["request_count"]):
            request_id = f"{user_id}_req_{i}"
            prompt_len = random.randint(*config["prompt_len_range"])
            prefill_kv = random.randint(*config["prefill_kv_range"])
            decode_kv = random.randint(*config["decode_kv_range"])
            
            ufm.on_request_arrival(user_id, request_id, prompt_length=prompt_len, prefill_kv_blocks=prefill_kv)
            ufm.on_prefill_complete(user_id, request_id, random.uniform(0.05, 0.2))
            ufm.on_kv_block_alloc(user_id, request_id, decode_kv)
            ufm.on_decode_step(user_id, request_id, random.randint(50, 200))
            
            # Release partial KV blocks
            total_kv = prefill_kv + decode_kv
            release_kv = int(total_kv * config["release_ratio"])
            ufm.on_kv_block_release(user_id, request_id, release_kv)
            ufm.on_request_complete(user_id, request_id)
    
    # Multiple evaluations
    print("\n[!!] User evaluation results (sorted by risk):")
    print("-" * 60)
    
    for _ in range(3):
        ufm.evaluate_users()
    
    scores = ufm.get_scores_for_scheduling()
    sorted_users = sorted(scores.items(), key=lambda x: x[1]["ewma_score"], reverse=True)
    
    for user_id, info in sorted_users:
        risk = "[HIGH RISK]" if info["ewma_score"] > 0.5 else "[MEDIUM RISK]" if info["ewma_score"] > 0.3 else "[LOW RISK]"
        print(f"\n{risk} {user_id}")
        print(f"   EWMA score: {info['ewma_score']:.4f}")
        print(f"   Raw score: {info['raw_score']:.4f}")
        print(f"   Score trend: {info['trend']}")
        print(f"   KV retained: {info['kv_retained']}")
    
    return ufm


# ============================================
# Example 3: EWMA Parameter Effect Comparison
# ============================================

def example_ewma_comparison():
    """EWMA parameter effect comparison"""
    print("\n" + "=" * 60)
    print("Example 3: EWMA Parameter Effect Comparison")
    print("=" * 60)
    
    print("""
    EWMA Formula: ewma_score = (1 - alpha) * historical + alpha * current
    
    Alpha value meanings:
    - alpha = 0.1 -> Historical 90%, very smooth
    - alpha = 0.3 -> Historical 70%, balanced choice
    - alpha = 0.5 -> 50% each
    - alpha = 0.9 -> Current 90%, fast response
    """)
    
    # Simulate score change from 0.2 to 0.8
    raw_scores = [0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8]
    
    for alpha in [0.1, 0.3, 0.5, 0.9]:
        print(f"\n--- alpha = {alpha} ---")
        
        ufm = UserFeatureMonitor(alpha=alpha)
        user = ufm.get_or_create_user("test")
        
        for i, raw_score in enumerate(raw_scores):
            ewma = user.update_score_with_ewma(raw_score, alpha)
            print(f"  Round {i+1}: raw={raw_score:.2f}, ewma={ewma:.4f}")


# ============================================
# Example 4: Scheduler Integration
# ============================================

def example_scheduler_integration():
    """Scheduler integration example"""
    print("\n" + "=" * 60)
    print("Example 4: Scheduler Integration (PAA/PAS)")
    print("=" * 60)
    
    print("""
    # Integrate UFM in vLLM scheduler:
    
    from vllm.user_feature_monitor import get_global_monitor
    
    class SchedulerWithUFM:
        def __init__(self):
            # Initialize UFM, set score callback
            self.ufm = get_global_monitor()
            self.ufm.score_callback = self.on_scores_updated
            self.ufm.start_periodic_evaluation()
        
        def on_scores_updated(self, scores: Dict[str, float]):
            '''Score update callback, can adjust priority here'''
            for user_id, score in scores.items():
                if score > 0.7:
                    # High-risk user, lower priority
                    self.adjust_priority(user_id, factor=0.5)
                elif score < 0.3:
                    # Low-risk user, raise priority
                    self.adjust_priority(user_id, factor=1.2)
        
        def add_request(self, request):
            # Notify UFM on request arrival
            self.ufm.on_request_arrival(
                user_id=request.user_id,
                request_id=request.request_id,
                prompt_length=len(request.prompt_tokens),
                prefill_kv_blocks=estimate_prefill_kv(request),
            )
        
        def on_prefill_done(self, seq_group):
            self.ufm.on_prefill_complete(
                seq_group.user_id,
                seq_group.request_id,
                prefill_time=seq_group.prefill_time,
            )
        
        def allocate_kv_blocks(self, seq_group, num_blocks):
            self.ufm.on_kv_block_alloc(
                seq_group.user_id,
                seq_group.request_id,
                num_blocks,
            )
        
        def free_kv_blocks(self, seq_group, num_blocks):
            self.ufm.on_kv_block_release(
                seq_group.user_id,
                seq_group.request_id,
                num_blocks,
            )
        
        def schedule(self):
            # Get user scores for scheduling decisions
            scores = self.ufm.get_scores_for_scheduling()
            
            for seq_group in self.waiting:
                info = scores.get(seq_group.user_id, {})
                user_score = info.get("ewma_score", 0)
                
                # Adjust priority based on score
                if user_score > 0.7:
                    seq_group.priority *= 0.5  # Lower priority
                elif user_score < 0.3:
                    seq_group.priority *= 1.2  # Raise priority
            
            # ... continue with original scheduling logic
    """)


# ============================================
# Example 5: Periodic Evaluation
# ============================================

def example_periodic_evaluation():
    """Periodic evaluation example"""
    print("\n" + "=" * 60)
    print("Example 5: Periodic Evaluation")
    print("=" * 60)
    
    # Create UFM with callback
    def score_callback(scores: Dict[str, float]):
        print(f"\n[Timer] Periodic evaluation complete @ {time.strftime('%H:%M:%S')}")
        for uid, score in scores.items():
            print(f"   {uid}: {score:.4f}")
    
    ufm = UserFeatureMonitor(
        alpha=0.3,
        evaluation_interval=2.0,
        score_callback=score_callback,
    )
    
    # Start periodic evaluation
    ufm.start_periodic_evaluation()
    print("[OK] Started periodic evaluation (2 second interval)")
    
    # Simulate requests
    print("[Refresh] Simulating 8 seconds of requests...")
    
    for i in range(8):
        user_id = f"user_{i % 3}"
        request_id = f"req_{i}"
        
        ufm.on_request_arrival(user_id, request_id, prompt_length=random.randint(100, 500), prefill_kv_blocks=random.randint(5, 20))
        ufm.on_kv_block_alloc(user_id, request_id, random.randint(5, 15))
        ufm.on_request_complete(user_id, request_id, random.randint(50, 200))
        
        time.sleep(1)
    
    # Stop evaluation
    ufm.stop_periodic_evaluation()
    print("\n[OK] Stopped periodic evaluation")
    
    # Print statistics
    stats = ufm.get_stats()
    print(f"\n[!!] Final statistics:")
    print(f"   User count: {stats['num_users']}")
    print(f"   Total requests: {stats['total_requests']}")
    print(f"   Total KV blocks retained: {stats['total_kv_blocks_retained']}")
    
    return ufm


# ============================================
# Main Program
# ============================================

def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("User Feature Monitor (UFM) Usage Example")
    print("=" * 60)
    print("""
    Core Concepts:
    - Raw score: Calculated based on current features
    - EWMA score: Smoothed score combining historical scores
    - EWMA formula: ewma = (1-alpha) * historical_score + alpha * current_score
    
    Monitored Features:
    - prompt_len: Number of Prompt tokens
    - prefill_kv_blocks: Pre-allocated KV blocks for Prefill
    - kv_allocated: Incrementally allocated KV blocks during Decode
    - kv_retained: Currently retained KV blocks (key attack signal)
    """)
    
    example_basic_usage()
    example_multi_user_simulation()
    example_ewma_comparison()
    example_scheduler_integration()
    # example_periodic_evaluation()  # Optional, requires waiting
    
    print("\n" + "=" * 60)
    print("[OK] Examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
