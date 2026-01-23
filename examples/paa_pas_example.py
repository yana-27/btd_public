"""
PAA + PAS Usage Example

Demonstrates how to:
1. Use PAA to dynamically adjust thresholds and assign priorities
2. Use PAS to schedule requests by priority
3. Select low-priority requests for preemption when resources are scarce

Run method:
    cd /path/to/btdefense
    python examples/paa_pas_example.py
"""

import sys
import os
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.priority_adaptive_allocation import (
    Priority,
    PAAConfig,
    PriorityAdaptiveAllocation,
    assign_priority,
    compute_adaptive_thresholds,
)

from vllm.priority_aware_scheduler import (
    PASConfig,
    PriorityAwareScheduler,
    SchedulerIntegration,
)

from vllm.user_feature_monitor import (
    UserFeatureMonitor,
    init_global_monitor,
)


# ============================================
# Mock SequenceGroup (for demonstration)
# ============================================

@dataclass
class MockSequenceGroup:
    """Mock vLLM SequenceGroup"""
    request_id: str
    user_id: str
    prompt_length: int
    arrival_time: float
    
    def __repr__(self):
        return f"SequenceGroup(req={self.request_id}, user={self.user_id})"


# ============================================
# Example 1: PAA Threshold Dynamic Adjustment
# ============================================

def demo_paa_threshold_adjustment():
    """Demonstrate how PAA thresholds dynamically adjust based on KV availability"""
    print("\n" + "=" * 70)
    print("[!!] Example 1: PAA Threshold Dynamic Adjustment")
    print("=" * 70)
    
    # Initial thresholds
    t_low_init = 0.3
    t_high_init = 0.6
    beta = 0.5
    b_ref = 0.5
    delta_min = 0.1
    
    print(f"\nInitial thresholds: T_low={t_low_init}, T_high={t_high_init}")
    print(f"Parameters: beta={beta}, B_ref={b_ref}, delta_min={delta_min}")
    
    print("\nThreshold changes at different KV availability levels:")
    print("-" * 60)
    print(f"{'KV Availability':^12} | {'T_low':^10} | {'T_high':^10} | Description")
    print("-" * 60)
    
    for kv_avail in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        t_low, t_high = compute_adaptive_thresholds(
            t_low_init, t_high_init, kv_avail, b_ref, beta, delta_min
        )
        
        if kv_avail < 0.3:
            note = "Resources scarce, threshold rises"
        elif kv_avail > 0.7:
            note = "Resources abundant, threshold drops"
        else:
            note = "Normal"
        
        print(f"{kv_avail:^12.1f} | {t_low:^10.3f} | {t_high:^10.3f} | {note}")
    
    print("-" * 60)
    print("\nConclusion: Lower KV availability -> higher thresholds -> more users classified as low priority")


# ============================================
# Example 2: User Priority Assignment
# ============================================

def demo_priority_assignment():
    """Demonstrate assigning user priority based on UFM scores"""
    print("\n" + "=" * 70)
    print("[Users] Example 2: User Priority Assignment")
    print("=" * 70)
    
    # Initialize UFM
    ufm = init_global_monitor(alpha=0.3, evaluation_interval=1.0)
    
    # Initialize PAA
    config = PAAConfig(t_low_init=0.3, t_high_init=0.6)
    paa = PriorityAdaptiveAllocation(config=config)
    
    # Simulate different types of user behavior
    users = [
        {"user_id": "normal_user_1", "type": "normal", "kv_retained": 10},
        {"user_id": "normal_user_2", "type": "normal", "kv_retained": 15},
        {"user_id": "high_freq_user", "type": "high_freq", "kv_retained": 30},
        {"user_id": "kv_hoarder", "type": "kv_hoarder", "kv_retained": 200},
        {"user_id": "burst_user", "type": "burst", "kv_retained": 50},
    ]
    
    # Simulate requests and collect features
    print("\nSimulating user behavior...")
    for user in users:
        uid = user["user_id"]
        
        # Simulate multiple requests
        num_requests = 5 if user["type"] in ["high_freq", "burst"] else 2
        
        for i in range(num_requests):
            request_id = f"{uid}_req_{i}"
            prompt_len = random.randint(100, 500)
            kv_blocks = user["kv_retained"] // num_requests
            
            ufm.on_request_arrival(uid, request_id, prompt_length=prompt_len, prefill_kv_blocks=kv_blocks)
            ufm.on_prefill_complete(uid, request_id, 0.1)
            
            # KV hoarder doesn't release KV blocks
            if user["type"] != "kv_hoarder":
                ufm.on_kv_block_release(uid, request_id, kv_blocks)
            
            ufm.on_request_complete(uid, request_id, random.randint(50, 200))
            
            time.sleep(0.1)
    
    # Evaluate users
    ufm.evaluate_users()
    
    # Update PAA
    paa.update(kv_avail=0.5)
    
    # Display results
    print("\nUser priority assignment results:")
    print("-" * 80)
    print(f"{'User ID':<20} | {'Type':<12} | {'UFM Score':^10} | {'Priority':^10} | Description")
    print("-" * 80)
    
    t_low, t_high = paa.get_thresholds()
    print(f"Current thresholds: T_low={t_low:.3f}, T_high={t_high:.3f}\n")
    
    for user in users:
        uid = user["user_id"]
        summary = ufm.get_user_summary(uid)
        
        if summary:
            score = summary["ewma_score"]
            priority = assign_priority(score, t_low, t_high)
            
            if priority == Priority.HIGH:
                note = "[OK] Normal user"
            elif priority == Priority.MEDIUM:
                note = "[!] Needs attention"
            else:
                note = "[!!] High risk"
            
            print(f"{uid:<20} | {user['type']:<12} | {score:^10.4f} | {priority.name:^10} | {note}")
    
    print("-" * 80)


# ============================================
# Example 3: PAS Priority Scheduling
# ============================================

def demo_priority_scheduling():
    """Demonstrate how PAS schedules requests by priority"""
    print("\n" + "=" * 70)
    print("[Schedule] Example 3: PAS Priority Scheduling")
    print("=" * 70)
    
    # Initialize
    paa = PriorityAdaptiveAllocation()
    pas = PriorityAwareScheduler(paa=paa)
    
    # Simulate users with different priorities
    users_priorities = {
        "user_high_1": Priority.HIGH,
        "user_high_2": Priority.HIGH,
        "user_medium_1": Priority.MEDIUM,
        "user_low_1": Priority.LOW,
        "user_low_2": Priority.LOW,
    }
    
    # Create mock requests (in arrival order)
    print("\nRequest arrival order (FCFS):")
    waiting = []
    arrival_order = ["user_low_1", "user_high_1", "user_low_2", "user_medium_1", "user_high_2"]
    
    for i, user_id in enumerate(arrival_order):
        req_id = f"req_{i}"
        priority = users_priorities[user_id]
        
        sg = MockSequenceGroup(
            request_id=req_id,
            user_id=user_id,
            prompt_length=random.randint(100, 500),
            arrival_time=time.time() + i * 0.01,
        )
        waiting.append(sg)
        
        pas.add_request(req_id, user_id, priority)
        print(f"  {i+1}. {req_id} (user={user_id}, priority={priority.name})")
    
    # Get priority-sorted scheduling order
    ordered = pas.get_scheduling_order(waiting)
    
    print("\nScheduling order after priority sorting:")
    for i, sg in enumerate(ordered):
        priority = pas.get_request_priority(sg.request_id)
        print(f"  {i+1}. {sg.request_id} (user={sg.user_id}, priority={priority.name})")
    
    print("\nConclusion: High-priority requests are scheduled first, not by arrival order (FCFS)")


# ============================================
# Example 4: Priority-Aware Preemption
# ============================================

def demo_priority_preemption():
    """Demonstrate how PAS selects low-priority requests for preemption"""
    print("\n" + "=" * 70)
    print("[Refresh] Example 4: Priority-Aware Preemption")
    print("=" * 70)
    
    # Initialize
    paa = PriorityAdaptiveAllocation()
    pas = PriorityAwareScheduler(paa=paa)
    
    # Simulate running requests
    running = []
    running_info = [
        ("req_1", "user_high_1", Priority.HIGH),
        ("req_2", "user_high_2", Priority.HIGH),
        ("req_3", "user_medium_1", Priority.MEDIUM),
        ("req_4", "user_low_1", Priority.LOW),
        ("req_5", "user_low_2", Priority.LOW),
    ]
    
    print("\nCurrently running requests:")
    for req_id, user_id, priority in running_info:
        sg = MockSequenceGroup(
            request_id=req_id,
            user_id=user_id,
            prompt_length=200,
            arrival_time=time.time(),
        )
        running.append(sg)
        pas.add_request(req_id, user_id, priority)
        pas.start_request(req_id)
        print(f"  {req_id} (user={user_id}, priority={priority.name})")
    
    # Simulate need to preempt 2 requests
    print("\n[!] Resources insufficient, need to preempt 2 requests...")
    
    victims = pas.select_for_preemption(running, num_to_preempt=2)
    
    print("\nRequests selected for preemption (low priority first):")
    for sg in victims:
        priority = pas.get_request_priority(sg.request_id)
        print(f"  [X] {sg.request_id} (user={sg.user_id}, priority={priority.name})")
    
    print("\nRetained requests:")
    victim_ids = {sg.request_id for sg in victims}
    for sg in running:
        if sg.request_id not in victim_ids:
            priority = pas.get_request_priority(sg.request_id)
            print(f"  [OK] {sg.request_id} (user={sg.user_id}, priority={priority.name})")
    
    print("\nConclusion: Low-priority requests are preempted first, high-priority requests are protected")


# ============================================
# Example 5: Full Integration Flow
# ============================================

def demo_full_integration():
    """Demonstrate complete UFM + PAA + PAS integration flow"""
    print("\n" + "=" * 70)
    print("[Link] Example 5: UFM + PAA + PAS Full Integration")
    print("=" * 70)
    
    # 1. Initialize all components
    print("\n1. Initializing components...")
    
    ufm = init_global_monitor(
        alpha=0.3,
        evaluation_interval=1.0,
        time_window=30.0,
    )
    
    paa_config = PAAConfig(
        t_low_init=0.3,
        t_high_init=0.6,
        beta=0.5,
        b_ref=0.5,
    )
    paa = PriorityAdaptiveAllocation(config=paa_config)
    
    pas_config = PASConfig(
        enabled=True,
        enable_priority_preemption=True,
    )
    pas = PriorityAwareScheduler(config=pas_config, paa=paa)
    
    integration = SchedulerIntegration(paa=paa, pas=pas)
    
    print("   [OK] UFM, PAA, PAS initialized")
    
    # 2. Simulate user behavior
    print("\n2. Simulating user behavior...")
    
    users = {
        "alice": {"type": "normal", "requests": 3, "kv_per_req": 10},
        "bob": {"type": "normal", "requests": 2, "kv_per_req": 15},
        "charlie": {"type": "high_freq", "requests": 10, "kv_per_req": 20},
        "dave": {"type": "kv_hoarder", "requests": 5, "kv_per_req": 100},
    }
    
    for user_id, config in users.items():
        for i in range(config["requests"]):
            req_id = f"{user_id}_req_{i}"
            
            # UFM collect features
            ufm.on_request_arrival(user_id, req_id, prompt_length=200, prefill_kv_blocks=config["kv_per_req"])
            ufm.on_prefill_complete(user_id, req_id, 0.1)
            
            if config["type"] != "kv_hoarder":
                ufm.on_kv_block_release(user_id, req_id, config["kv_per_req"])
            
            ufm.on_request_complete(user_id, req_id, 100)
            
            time.sleep(0.05)
    
    print("   [OK] User behavior simulated")
    
    # 3. Evaluate users
    print("\n3. Evaluating users...")
    ufm.evaluate_users()
    
    # 4. PAA update thresholds and priorities
    print("\n4. PAA updating thresholds...")
    kv_avail = 0.4  # Simulate 40% KV availability
    paa.update(kv_avail)
    
    t_low, t_high = paa.get_thresholds()
    print(f"   Thresholds: T_low={t_low:.3f}, T_high={t_high:.3f} (KV availability={kv_avail:.0%})")
    
    # 5. Display user priorities
    print("\n5. User priority assignment results:")
    print("-" * 60)
    print(f"{'User':<15} | {'UFM Score':^10} | {'Priority':^10} | {'KV Retained':^10}")
    print("-" * 60)
    
    for user_id in users:
        summary = ufm.get_user_summary(user_id)
        priority = paa.get_user_priority(user_id)
        
        print(f"{user_id:<15} | {summary['ewma_score']:^10.4f} | {priority.name:^10} | {summary['current_kv_retained']:^10}")
    
    print("-" * 60)
    
    # 6. Display scheduling statistics
    print("\n6. Scheduling statistics:")
    stats = integration.get_stats()
    paa_stats = stats["paa"]
    print(f"   Priority distribution: High={paa_stats['priority_distribution']['high']}, "
          f"Medium={paa_stats['priority_distribution']['medium']}, "
          f"Low={paa_stats['priority_distribution']['low']}")
    
    print("\n[OK] Full integration demo complete!")


# ============================================
# Main Function
# ============================================

def main():
    print("=" * 70)
    print("[Start] BTDefense PAA + PAS Feature Demo")
    print("=" * 70)
    
    # Run all examples
    demo_paa_threshold_adjustment()
    demo_priority_assignment()
    demo_priority_scheduling()
    demo_priority_preemption()
    demo_full_integration()
    
    print("\n" + "=" * 70)
    print("[OK] All examples complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
