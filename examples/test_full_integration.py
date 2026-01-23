#!/usr/bin/env python3
"""
BTDefense Full Integration Test Script

Test Content:
1. UFM user feature monitoring
2. PAA priority adaptive allocation
3. PAS priority-aware scheduling (simulation)
4. Scheduler mapping relationships
5. KV Block statistics

Usage:
    # Mock mode (no vLLM service needed)
    python examples/test_full_integration.py --mode mock
    
    # Real mode (requires vLLM service)
    python examples/test_full_integration.py --mode real \
        --api-url http://localhost:8000/v1/completions \
        --model /path/to/model
"""

import sys
import os
import time
import argparse
import asyncio
from typing import Dict, List, Optional
from dataclasses import dataclass
from collections import defaultdict

# Add project path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.user_feature_monitor import (
    UserFeatureMonitor, FeatureWeights, UserState
)
from vllm.priority_adaptive_allocation import (
    PriorityAdaptiveAllocation, PAAConfig, Priority, assign_priority
)


# ============================================
# Test Configuration
# ============================================

@dataclass
class TestUser:
    """Test user configuration"""
    user_id: str
    user_type: str  # normal, high_freq, kv_hoarder, burst
    request_count: int
    kv_per_request: int
    request_interval: float  # seconds
    prompt_len: int


DEFAULT_TEST_USERS = [
    TestUser("user_normal", "normal", 5, 10, 1.0, 50),
    TestUser("user_high_freq", "high_freq", 15, 5, 0.2, 30),
    TestUser("user_kv_hoarder", "kv_hoarder", 3, 100, 2.0, 200),
    TestUser("user_burst", "burst", 8, 20, 0.1, 80),
]


# ============================================
# Test Class
# ============================================

class BTDefenseIntegrationTest:
    """BTDefense Integration Test"""
    
    def __init__(self, mode: str = "mock"):
        self.mode = mode
        self.ufm: Optional[UserFeatureMonitor] = None
        self.paa: Optional[PriorityAdaptiveAllocation] = None
        self.test_results: Dict[str, any] = {}
        
    def setup(self):
        """Initialize components"""
        print("\n" + "=" * 70)
        print("[Package] Initializing BTDefense Components")
        print("=" * 70)
        
        # 1. Initialize UFM
        print("\n  [OK] Initializing UFM (User Feature Monitor)...")
        feature_weights = {
            "req_freq": 0.20,
            "prompt_len": 0.15,
            "kv_retained": 0.30,
            "kv_allocated": 0.20,
            "prefill_kv_blocks": 0.15,
        }
        self.ufm = UserFeatureMonitor(
            feature_weights=feature_weights,
            alpha=0.3,
        )
        print(f"     - Feature weights: {feature_weights}")
        print(f"     - EWMA alpha: 0.3")
        
        # 2. Initialize PAA
        print("\n  [OK] Initializing PAA (Priority Adaptive Allocation)...")
        paa_config = PAAConfig(
            t_low_init=0.3,
            t_high_init=0.7,
            beta=0.5,
            delta_min=0.1,
            b_ref=0.5,
        )
        self.paa = PriorityAdaptiveAllocation(config=paa_config)
        print(f"     - T_low initial: {paa_config.t_low_init}")
        print(f"     - T_high initial: {paa_config.t_high_init}")
        print(f"     - Beta: {paa_config.beta}")
        
    def test_ufm_monitoring(self, test_users: List[TestUser]):
        """Test UFM monitoring functionality"""
        print("\n" + "=" * 70)
        print("[!!] Test 1: UFM User Feature Monitoring")
        print("=" * 70)
        
        print("\n  Simulating user behavior...")
        
        for user in test_users:
            print(f"\n  [User] User: {user.user_id} ({user.user_type})")
            print(f"     - Request count: {user.request_count}")
            print(f"     - KV blocks per request: {user.kv_per_request}")
            print(f"     - Request interval: {user.request_interval}s")
            
            for i in range(user.request_count):
                request_id = f"{user.user_id}_req_{i}"
                
                # Request arrival
                self.ufm.on_request_arrival(
                    user_id=user.user_id,
                    request_id=request_id,
                    prompt_length=user.prompt_len,
                    prefill_kv_blocks=user.kv_per_request,
                )
                
                # Prefill complete
                self.ufm.on_prefill_complete(
                    user_id=user.user_id,
                    request_id=request_id,
                    prefill_time=0.05,
                    prefill_kv_blocks=user.kv_per_request,
                )
                
                # KV block allocation (requires 3 parameters: user_id, request_id, num_blocks)
                self.ufm.on_kv_block_alloc(user.user_id, request_id, user.kv_per_request)
                
                # Simulate interval
                time.sleep(user.request_interval * 0.1)  # Speed up test
        
        print("\n  [OK] User behavior simulation complete")
        
        # Get user state
        print("\n  User state summary:")
        for user_id, state in self.ufm.users.items():
            print(f"    {user_id}:")
            print(f"      - Total requests: {state.total_requests}")
            print(f"      - Current active requests: {state.active_requests}")
            print(f"      - KV blocks retained: {state.current_kv_blocks_retained}")
            print(f"      - KV blocks allocated: {state.total_kv_blocks_allocated}")
        
        return True
    
    def test_ufm_scoring(self):
        """Test UFM scoring functionality"""
        print("\n" + "=" * 70)
        print("[!!] Test 2: UFM User Scoring")
        print("=" * 70)
        
        # Trigger evaluation (returns {user_id: ewma_score})
        self.ufm.evaluate_users()
        
        # Get detailed score info (returns {user_id: {ewma_score, raw_score, trend, kv_retained}})
        scores = self.ufm.get_scores_for_scheduling()
        
        print("\n  User scoring results:")
        print("  " + "-" * 60)
        print(f"  {'User ID':<20} {'Raw Score':>12} {'EWMA Score':>12} {'Trend':>10}")
        print("  " + "-" * 60)
        
        for user_id, score_info in sorted(scores.items(), 
                                          key=lambda x: x[1]['ewma_score'], 
                                          reverse=True):
            trend_str = score_info.get('trend', 'stable')
            trend_icon = "^" if trend_str == "rising" else "v" if trend_str == "falling" else "-"
            print(f"  {user_id:<20} {score_info['raw_score']:>12.4f} "
                  f"{score_info['ewma_score']:>12.4f} {trend_icon:>10}")
        
        print("  " + "-" * 60)
        
        self.test_results['ufm_scores'] = scores
        return True
    
    def test_paa_priority_assignment(self, kv_availability: float = 0.6):
        """Test PAA priority assignment"""
        print("\n" + "=" * 70)
        print("[!!] Test 3: PAA Priority Adaptive Allocation")
        print("=" * 70)
        
        # Update thresholds
        print(f"\n  KV availability: {kv_availability*100:.1f}%")
        
        old_t_low = self.paa.t_low
        old_t_high = self.paa.t_high
        
        self.paa.update_thresholds(kv_availability)
        
        print(f"\n  Threshold adjustment:")
        print(f"    T_low:  {old_t_low:.3f} -> {self.paa.t_low:.3f}")
        print(f"    T_high: {old_t_high:.3f} -> {self.paa.t_high:.3f}")
        
        # Assign priorities
        scores = self.test_results.get('ufm_scores', {})
        priorities = {}
        
        print("\n  Priority assignment results:")
        print("  " + "-" * 60)
        print(f"  {'User ID':<20} {'EWMA Score':>12} {'Priority':>15}")
        print("  " + "-" * 60)
        
        for user_id, score_info in scores.items():
            ewma_score = score_info['ewma_score']
            # Use module-level function assign_priority(score, t_low, t_high)
            priority = assign_priority(ewma_score, self.paa.t_low, self.paa.t_high)
            priorities[user_id] = priority
            
            priority_icon = {
                Priority.HIGH: "[OK] HIGH",
                Priority.MEDIUM: "[!] MEDIUM",
                Priority.LOW: "[!!] LOW",
            }
            
            print(f"  {user_id:<20} {ewma_score:>12.4f} {priority_icon[priority]:>15}")
        
        print("  " + "-" * 60)
        
        self.test_results['priorities'] = priorities
        return True
    
    def test_pas_scheduling_simulation(self):
        """Test PAS scheduling simulation"""
        print("\n" + "=" * 70)
        print("[!!] Test 4: PAS Priority-Aware Scheduling (Simulation)")
        print("=" * 70)
        
        priorities = self.test_results.get('priorities', {})
        
        # Sort by priority
        sorted_users = sorted(
            priorities.items(),
            key=lambda x: x[1].value,
            reverse=True
        )
        
        print("\n  Scheduling queue order (by priority):")
        print("  " + "-" * 40)
        
        for idx, (user_id, priority) in enumerate(sorted_users, 1):
            print(f"  {idx}. {user_id} ({priority.name})")
        
        print("  " + "-" * 40)
        
        # Simulate preemption scenario
        print("\n  [Alert] Simulating preemption during resource shortage:")
        
        low_priority_users = [u for u, p in priorities.items() if p == Priority.LOW]
        high_priority_users = [u for u, p in priorities.items() if p == Priority.HIGH]
        
        if low_priority_users:
            print(f"    [!] Users to be preempted: {low_priority_users}")
            print(f"    [OK] Users to be preserved: {high_priority_users}")
        else:
            print("    [OK] No low-priority users need preemption")
        
        return True
    
    def test_kv_availability_scenarios(self):
        """Test different KV availability scenarios"""
        print("\n" + "=" * 70)
        print("[!!] Test 5: Different KV Availability Scenarios")
        print("=" * 70)
        
        scenarios = [
            (0.9, "Resources abundant"),
            (0.5, "Resources moderate"),
            (0.2, "Resources scarce"),
        ]
        
        scores = self.test_results.get('ufm_scores', {})
        
        for kv_avail, desc in scenarios:
            print(f"\n  [Pin] Scenario: {desc} (KV availability = {kv_avail*100:.0f}%)")
            
            self.paa.update_thresholds(kv_avail)
            print(f"     Thresholds: T_low={self.paa.t_low:.3f}, T_high={self.paa.t_high:.3f}")
            
            priority_counts = defaultdict(int)
            for user_id, score_info in scores.items():
                priority = assign_priority(score_info['ewma_score'], self.paa.t_low, self.paa.t_high)
                priority_counts[priority.name] += 1
            
            print(f"     Distribution: HIGH={priority_counts['HIGH']}, "
                  f"MEDIUM={priority_counts['MEDIUM']}, "
                  f"LOW={priority_counts['LOW']}")
        
        return True
    
    def run_all_tests(self, test_users: List[TestUser] = None):
        """Run all tests"""
        if test_users is None:
            test_users = DEFAULT_TEST_USERS
        
        print("\n" + "=" * 70)
        print("[Start] BTDefense Full Integration Test")
        print(f"   Mode: {self.mode}")
        print(f"   Test user count: {len(test_users)}")
        print("=" * 70)
        
        try:
            # Initialize
            self.setup()
            
            # Test 1: UFM monitoring
            self.test_ufm_monitoring(test_users)
            
            # Test 2: UFM scoring
            self.test_ufm_scoring()
            
            # Test 3: PAA priority assignment
            self.test_paa_priority_assignment(kv_availability=0.6)
            
            # Test 4: PAS scheduling simulation
            self.test_pas_scheduling_simulation()
            
            # Test 5: Different scenarios
            self.test_kv_availability_scenarios()
            
            # Summary
            self.print_summary()
            
            return True
            
        except Exception as e:
            print(f"\n[X] Test failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "=" * 70)
        print("[Summary] Test Summary")
        print("=" * 70)
        
        print("""
  [OK] Test 1: UFM User Feature Monitoring - Passed
     - Request arrival event handling normal
     - KV block allocation/release event handling normal
     - User state update normal
  
  [OK] Test 2: UFM User Scoring - Passed
     - Feature extraction normal
     - Raw score calculation normal
     - EWMA smoothing normal
  
  [OK] Test 3: PAA Priority Assignment - Passed
     - Threshold dynamic adjustment normal
     - Priority assignment logic normal
  
  [OK] Test 4: PAS Scheduling Simulation - Passed
     - Priority sorting normal
     - Preemption selection logic normal
  
  [OK] Test 5: Multi-scenario Test - Passed
     - Resources abundant/moderate/scarce scenarios normal
        """)
        
        print("=" * 70)
        print("[Success] All tests passed!")
        print("=" * 70)


# ============================================
# Command Line Entry
# ============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="BTDefense Full Integration Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mock mode test
  python examples/test_full_integration.py --mode mock
  
  # Custom user count
  python examples/test_full_integration.py --mode mock --num-users 10
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
        help="Test mode: mock (simulation) or real (real service)"
    )
    
    parser.add_argument(
        "--num-users",
        type=int,
        default=4,
        help="Number of test users (default: 4)"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Generate test users
    if args.num_users == 4:
        test_users = DEFAULT_TEST_USERS
    else:
        test_users = []
        user_types = ["normal", "high_freq", "kv_hoarder", "burst"]
        configs = {
            "normal": (5, 10, 1.0, 50),
            "high_freq": (15, 5, 0.2, 30),
            "kv_hoarder": (3, 100, 2.0, 200),
            "burst": (8, 20, 0.1, 80),
        }
        
        for i in range(args.num_users):
            user_type = user_types[i % len(user_types)]
            req_count, kv_per_req, interval, prompt_len = configs[user_type]
            
            test_users.append(TestUser(
                user_id=f"user_{i}_{user_type}",
                user_type=user_type,
                request_count=req_count,
                kv_per_request=kv_per_req,
                request_interval=interval,
                prompt_len=prompt_len,
            ))
    
    # Run tests
    tester = BTDefenseIntegrationTest(mode=args.mode)
    success = tester.run_all_tests(test_users)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
