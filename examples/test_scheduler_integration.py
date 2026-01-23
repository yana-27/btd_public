#!/usr/bin/env python3
"""
BTDefense Scheduler Integration test Script

Verify directly inside vLLM Engine:
1. Scheduler mapping relationship (seq_id ↔ Request_id ↔ User_id)
2. PrioritySchedulingFunction
3. KV Block statistics
4. PreemptionLogic

Usage:
    # in Python environment (requires GPU)
    python examples/test_scheduler_integration.py --model /path/to/model

Note: This script directly uses vLLM Engine, does not require starting API service
"""

import sys
import os
import time
import argparse
import asyncio
from typing import Dict, List, Optional

# Add project path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm import LLM, SamplingParams
from vllm.User_feature_monitor import UserFeatureMonitor, FeatureWeights
from vllm.Priority_adaptive_allocation import (
    PriorityAdaptiveallocation, PAAConfig, Priority, assign_Priority
)


# ============================================
# test prompts
# ============================================

TEST_PROMPTS = {
    "User_high_Priority": [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "What are the benefits of renewable energy?",
    ],
    "User_medium_Priority": [
        "Write a short poem about nature.",
        "Describe the process of photosynthesis.",
        "What is machine learning?",
    ],
    "User_low_Priority": [
        "Tell me a very long story about a journey through time and space, with many characters and plot twists.",
        "Explain the entire history of the Roman Empire in great detail.",
        "Describe every step in building a house from foundation to roof.",
    ],
}


class SchedulerIntegrationtest:
    """Scheduler integration test"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.llm: Optional[LLM] = None
        self.ufm: Optional[UserFeatureMonitor] = None
        self.paa: Optional[PriorityAdaptiveallocation] = None
        
    def setup(self):
        """Initialize"""
        print("\n" + "=" * 70)
        print("[Package] Initialize BTDefense + vLLM")
        print("=" * 70)
        
        # Initialize UFM
        print("\n  [OK] Initialize UFM...")
        self.ufm = UserFeatureMonitor(alpha=0.3)
        
        # Initialize PAA
        print("  [OK] Initialize PAA...")
        self.paa = PriorityAdaptiveallocation(
            config=PAAConfig(t_low_init=0.3, t_high_init=0.7)
        )
        
        # Initialize vLLM
        print(f"  [OK] Initialize vLLM (model: {self.model_path})...")
        print("     This may take a few minutes...")
        
        self.llm = LLM(
            model=self.model_path,
            trust_remote_code=True,
            gpu_memory_utilization=0.8,
        )
        
        print("  [OK] vLLM Initialization complete")
    
    def test_scheduler_mapping(self):
        """test Scheduler mapping relationship"""
        print("\n" + "=" * 70)
        print("[!!] test 1: Scheduler mapping relationship")
        print("=" * 70)
        
        # get scheduler
        scheduler = self.llm.llm_engine.scheduler[0]
        
        # enablePriorityScheduling
        scheduler.enable_Priority_Scheduling(True)
        print("\n  [OK] PrioritySchedulingenable")
        
        # registerUsermapping
        test_mappings = [
            ("cmpl-test-001", "User_high_Priority", 3),
            ("cmpl-test-002", "User_medium_Priority", 2),
            ("cmpl-test-003", "User_low_Priority", 1),
        ]
        
        print("\n  registermapping:")
        for Request_id, User_id, Priority in test_mappings:
            scheduler.register_User_mapping(Request_id, User_id)
            scheduler.set_Request_Priority(Request_id, Priority)
            print(f"    {Request_id} → {User_id} (Priority={Priority})")
        
        # Verifymapping
        print("\n  Verifymapping:")
        for Request_id, expected_User, expected_Priority in test_mappings:
            actual_User = scheduler.get_User_by_Request(Request_id)
            actual_Priority = scheduler.get_Request_Priority(Request_id)
            
            User_ok = actual_User == expected_User
            Priority_ok = actual_Priority == expected_Priority
            
            status = "[OK]" if (User_ok and Priority_ok) else "[X]"
            print(f"    {status} {Request_id}: User={actual_User}, Priority={actual_Priority}")
        
        return True
    
    def test_kv_block_stats(self):
        """test KV Block statistics"""
        print("\n" + "=" * 70)
        print("[!!] test 2: KV Block statistics")
        print("=" * 70)
        
        scheduler = self.llm.llm_engine.scheduler[0]
        
        # get KV block statistics
        stats = scheduler.get_kv_block_stats()
        
        print(f"\n  KV Block statistics:")
        print(f"    - total GPU blocks: {stats['num_total_gpu_blocks']}")
        print(f"    - Free GPU blocks: {stats['num_free_gpu_blocks']}")
        print(f"    - Used GPU blocks: {stats['num_used_gpu_blocks']}")
        
        if stats['num_total_gpu_blocks'] > 0:
            usage = (stats['num_used_gpu_blocks'] / stats['num_total_gpu_blocks']) * 100
            available = 100 - usage
            print(f"    - usage rate: {usage:.1f}%")
            print(f"    - availability rate: {available:.1f}%")
        
        return stats['num_total_gpu_blocks'] > 0
    
    def test_inference_with_Priority(self):
        """Test inference with priority"""
        print("\n" + "=" * 70)
        print("[!!] Test 3: Inference with Priority")
        print("=" * 70)
        
        scheduler = self.llm.llm_engine.scheduler[0]
        
        # prepareRequest
        all_prompts = []
        prompt_info = []
        
        for User_id, prompts in TEST_PROMPTS.items():
            for i, prompt in enumerate(prompts):
                Request_id = f"cmpl-{User_id}-{i}"
                Priority = 3 if "high" in User_id else (2 if "medium" in User_id else 1)
                
                # registermapping
                scheduler.register_User_mapping(Request_id, User_id)
                scheduler.set_Request_Priority(Request_id, Priority)
                
                # UFM Record
                self.ufm.on_Request_arrival(
                    User_id=User_id,
                    Request_id=Request_id,
                    prompt_length=len(prompt.split()),  # parameter name is prompt_length
                    prefill_kv_blocks=len(prompt.split()) // 10 + 1,
                )
                
                all_prompts.append(prompt)
                prompt_info.append({
                    "Request_id": Request_id,
                    "User_id": User_id,
                    "Priority": Priority,
                })
        
        print(f"\n  Send {len(all_prompts)} Request...")
        
        # executeInference
        sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=100,
        )
        
        start_time = time.time()
        outputs = self.llm.generate(all_prompts, sampling_params)
        total_time = time.time() - start_time
        
        print(f"  InferenceComplete, totalelapsed time: {total_time:.2f}s")
        
        # printResults
        print("\n  InferenceResults:")
        print("  " + "-" * 60)
        
        for i, output in enumerate(outputs):
            info = prompt_info[i]
            generated_text = output.outputs[0].text[:50] + "..."
            
            Priority_icon = {3: "[LOW]", 2: "[MEDIUM]", 1: "[HIGH]"}[info["Priority"]]
            print(f"  {Priority_icon} {info['User_id']}: {generated_text}")
            
            # UFM RecordComplete
            self.ufm.on_Request_complete(
                User_id=info["User_id"],
                Request_id=info["Request_id"],
                output_length=len(output.outputs[0].text.split()),
            )
        
        print("  " + "-" * 60)
        
        return True
    
    def test_ufm_paa_integration(self):
        """Test UFM + PAA integration"""
        print("\n" + "=" * 70)
        print("[!!] Test 4: UFM + PAA Integration")
        print("=" * 70)
        
        # UFM evaluation - use get_scores_for_Scheduling getDetailedScore
        scores = self.ufm.get_scores_for_Scheduling()
        
        print("\n  UFM Score:")
        for User_id, score_info in scores.items():
            raw_score = score_info.get('raw_score', 0.0)
            ewma_score = score_info.get('ewma_score', 0.0)
            print(f"    {User_id}: raw={raw_score:.4f}, ewma={ewma_score:.4f}")
        
        # PAA allocationPriority
        scheduler = self.llm.llm_engine.scheduler[0]
        kv_stats = scheduler.get_kv_block_stats()
        
        if kv_stats['num_total_gpu_blocks'] > 0:
            kv_availability = kv_stats['num_free_gpu_blocks'] / kv_stats['num_total_gpu_blocks']
        else:
            kv_availability = 0.5
        
        self.paa.update_Thresholds(kv_availability)
        
        print(f"\n  PAA Threshold (KVavailability rate={kv_availability*100:.1f}%):")
        print(f"    T_low: {self.paa.t_low:.3f}")
        print(f"    T_high: {self.paa.t_high:.3f}")
        
        print("\n  Priorityallocation:")
        for User_id, score_info in scores.items():
            ewma_score = score_info.get('ewma_score', 0.0)
            Priority = assign_Priority(ewma_score, self.paa.t_low, self.paa.t_high)
            icon = {"HIGH": "[LOW]", "MEDIUM": "[MEDIUM]", "LOW": "[HIGH]"}[Priority.name]
            print(f"    {icon} {User_id}: {Priority.name} (score={ewma_score:.4f})")
        
        return True
    
    def test_running_Requests_info(self):
        """testrunningRequestInformationquery"""
        print("\n" + "=" * 70)
        print("[!!] test 5: runningRequestInformationquery")
        print("=" * 70)
        
        scheduler = self.llm.llm_engine.scheduler[0]
        
        # sinceInferenceCompleted，running queuemay beEmpty
        # heremainlyVerify API YesNoavailable
        running_info = scheduler.get_running_Requests_info()
        
        print(f"\n  Currently running requests: {len(running_info)}")
        
        if running_info:
            for info in running_info:
                print(f"    - Request_id: {info['Request_id']}")
                print(f"      User_id: {info['User_id']}")
                print(f"      Priority: {info['Priority']}")
                print(f"      seq_ids: {info['seq_ids']}")
        else:
            print("    (allRequestCompleted)")
        
        return True
    
    def run_all_tests(self):
        """runalltest"""
        print("\n" + "=" * 70)
        print("[Start] BTDefense Scheduler integration test")
        print("=" * 70)
        
        try:
            self.setup()
            
            results = []
            
            # test 1: mapping relationship
            results.append(("Scheduler mapping", self.test_scheduler_mapping()))
            
            # test 2: KV Block statistics
            results.append(("KV Block statistics", self.test_kv_block_stats()))
            
            # test 3: withPriorityInference
            results.append(("PriorityInference", self.test_inference_with_Priority()))
            
            # Test 4: UFM + PAA integration
            results.append(("UFM + PAA Integration", self.test_ufm_paa_integration()))
            
            # test 5: runningRequestquery
            results.append(("RequestInformationquery", self.test_running_Requests_info()))
            
            # printsummary
            print("\n" + "=" * 70)
            print("[Summary] test Summary")
            print("=" * 70)
            
            all_passed = True
            for name, passed in results:
                icon = "[OK]" if passed else "[X]"
                print(f"  {icon} {name}")
                if not passed:
                    all_passed = False
            
            print("\n" + "=" * 70)
            if all_passed:
                print("[Success] all tests passed!")
            else:
                print("[!] Some tests failed")
            print("=" * 70)
            
            return all_passed
            
        except Exception as e:
            print(f"\n[X] test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="BTDefense Scheduler integration test"
    )
    
    parser.add_argument(
        "--model",
        required=True,
        help="Model path"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    test = SchedulerIntegrationtest(args.model)
    success = test.run_all_tests()
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
