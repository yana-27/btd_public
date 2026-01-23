#!/usr/bin/env python3
"""
Query request_id, user_id, seq_id mapping example

Shows how to query:
1. Currently inferring requests and their user_id
2. All requests for a specific user
3. Find user_id by sequence ID
4. KV block usage
"""

import sys
import os
import time

# Add project path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vllm.scheduler_integration import (
    get_request_tracker,
    init_request_tracker,
    get_user_by_request,
    get_user_by_seq,
    get_running_requests,
    get_user_requests,
    RequestState,
)


def simulate_requests():
    """Simulate request arrival and processing"""
    tracker = init_request_tracker()
    
    print("=" * 70)
    print("[Note] Simulating request scenario")
    print("=" * 70)
    
    # Simulate 3 users sending requests
    users_requests = [
        ("user_0", "cmpl-001", 100),  # user_id, request_id, prompt_tokens
        ("user_0", "cmpl-002", 150),
        ("user_1", "cmpl-003", 200),
        ("user_1", "cmpl-004", 180),
        ("user_2", "cmpl-005", 250),
    ]
    
    # 1. Request arrival
    print("\n[Arrive] Request arrival phase:")
    for user_id, request_id, prompt_tokens in users_requests:
        tracker.on_request_arrival(
            request_id=request_id,
            user_id=user_id,
            prompt_tokens=prompt_tokens,
            priority=2,  # MEDIUM
        )
        print(f"  Arrived: {request_id} (user={user_id}, tokens={prompt_tokens})")
    
    # 2. Some requests start inference
    print("\n[Start] Request scheduling phase:")
    scheduled_requests = ["cmpl-001", "cmpl-003", "cmpl-005"]
    seq_id_counter = 100
    
    for request_id in scheduled_requests:
        seq_ids = [seq_id_counter]
        tracker.on_request_scheduled(request_id, seq_ids=seq_ids)
        tracker.update_kv_blocks(request_id, kv_blocks=50)
        tracker.add_seq_id(request_id, seq_id_counter)
        print(f"  Scheduled: {request_id} (seq_id={seq_id_counter}, kv_blocks=50)")
        seq_id_counter += 1
    
    return tracker


def query_examples(tracker):
    """Demonstrate various query methods"""
    
    print("\n" + "=" * 70)
    print("[Search] Query Examples")
    print("=" * 70)
    
    # ==========================================
    # Query 1: Get currently inferring requests
    # ==========================================
    print("\n[!!] 1. Get currently inferring requests:")
    running = get_running_requests()
    for req in running:
        print(f"  - request_id: {req['request_id']}")
        print(f"    user_id: {req['user_id']}")
        print(f"    seq_ids: {req['seq_ids']}")
        print(f"    kv_blocks: {req['kv_blocks_allocated']}")
        print()
    
    # ==========================================
    # Query 2: Get user_id by request_id
    # ==========================================
    print("[!!] 2. Get user_id by request_id:")
    test_request_ids = ["cmpl-001", "cmpl-002", "cmpl-003"]
    for req_id in test_request_ids:
        user = get_user_by_request(req_id)
        print(f"  {req_id} -> {user}")
    
    # ==========================================
    # Query 3: Get user_id by sequence ID
    # ==========================================
    print("\n[!!] 3. Get user_id by sequence ID:")
    test_seq_ids = [100, 101, 102]
    for seq_id in test_seq_ids:
        user = get_user_by_seq(seq_id)
        req_id = tracker.get_request_by_seq(seq_id)
        print(f"  seq_id={seq_id} -> request_id={req_id} -> user_id={user}")
    
    # ==========================================
    # Query 4: Get all active requests for a user
    # ==========================================
    print("\n[!!] 4. Get all active requests for a user:")
    for user_id in ["user_0", "user_1", "user_2"]:
        requests = get_user_requests(user_id)
        print(f"  {user_id}: {requests}")
    
    # ==========================================
    # Query 5: Get complete mapping
    # ==========================================
    print("\n[!!] 5. Complete user -> requests mapping:")
    mapping = tracker.get_user_request_mapping()
    for user_id, request_ids in mapping.items():
        print(f"  {user_id}:")
        for req_id in request_ids:
            req = tracker.get_request(req_id)
            if req:
                print(f"    - {req_id}: state={req.state.value}, "
                      f"kv={req.kv_blocks_allocated}")
    
    # ==========================================
    # Query 6: Statistics
    # ==========================================
    print("\n[!!] 6. Statistics:")
    stats = tracker.get_stats()
    print(f"  Active requests: {stats['active_requests']}")
    print(f"  By state: {stats['by_state']}")
    print(f"  By user: {stats['by_user']}")
    print(f"  Total KV blocks: {stats['total_kv_blocks']}")


def simulate_completion(tracker):
    """Simulate request completion"""
    print("\n" + "=" * 70)
    print("[OK] Simulating request completion")
    print("=" * 70)
    
    # Complete a request
    completed = tracker.on_request_completed("cmpl-001", output_tokens=128)
    if completed:
        print(f"  Completed: {completed.request_id} (user={completed.user_id})")
        print(f"  Duration: {(completed.completed_time - completed.arrival_time)*1000:.1f}ms")
    
    # Query again
    print("\n[!!] State after completion:")
    stats = tracker.get_stats()
    print(f"  Active requests: {stats['active_requests']}")
    print(f"  Completed requests: {stats['completed_requests']}")
    
    # user_0 now only has one active request
    print(f"\n  user_0 active requests: {get_user_requests('user_0')}")


def main():
    print("=" * 70)
    print("[Link] Request-User-Seq Mapping Query Example")
    print("=" * 70)
    
    # Simulate requests
    tracker = simulate_requests()
    
    # Query examples
    query_examples(tracker)
    
    # Simulate completion
    simulate_completion(tracker)
    
    # Final state
    print("\n" + "=" * 70)
    print("[Summary] Final State")
    print("=" * 70)
    tracker.print_status()


if __name__ == "__main__":
    main()
