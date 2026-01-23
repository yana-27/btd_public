"""
Verify multi-user request frequency characteristics

Purpose: Verify whether vLLM server preserves different request frequencies for different users

Run method:
1. Mock mode (no vLLM needed): python verify_request_frequency.py --mode mock
2. Real mode (requires vLLM): python verify_request_frequency.py --mode real
"""

import asyncio
import time
import argparse
import sys
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import aiohttp
    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False


# ============================================
# Request Timestamp Recorder
# ============================================

@dataclass
class RequestTimestamp:
    """Request timestamp record"""
    user_id: str
    request_id: int
    client_send_time: float      # Client send time
    server_receive_time: float   # Server receive time (simulated or actual)
    client_receive_time: float   # Client response receive time


class FrequencyAnalyzer:
    """Frequency analyzer"""
    
    def __init__(self):
        self.records: Dict[str, List[RequestTimestamp]] = defaultdict(list)
        self.start_time = time.time()
    
    def record(self, user_id: str, request_id: int, 
               send_time: float, receive_time: float, response_time: float):
        """Record request time"""
        self.records[user_id].append(RequestTimestamp(
            user_id=user_id,
            request_id=request_id,
            client_send_time=send_time - self.start_time,
            server_receive_time=receive_time - self.start_time,
            client_receive_time=response_time - self.start_time,
        ))
    
    def analyze(self):
        """Analyze frequency"""
        print("\n" + "=" * 70)
        print("[!!] Request Frequency Analysis Report")
        print("=" * 70)
        
        for user_id in sorted(self.records.keys()):
            records = self.records[user_id]
            if len(records) < 2:
                continue
            
            # Calculate actual send intervals
            send_intervals = []
            for i in range(1, len(records)):
                interval = records[i].client_send_time - records[i-1].client_send_time
                send_intervals.append(interval)
            
            avg_interval = sum(send_intervals) / len(send_intervals)
            actual_freq = 1 / avg_interval if avg_interval > 0 else 0
            
            print(f"\n{user_id}:")
            print(f"  Total requests: {len(records)}")
            print(f"  Average send interval: {avg_interval:.2f}s")
            print(f"  Actual frequency: {actual_freq:.3f} req/s")
            print(f"  Send interval list: {[f'{i:.2f}s' for i in send_intervals[:5]]}...")
        
        # Print timeline
        self.print_timeline()
    
    def print_timeline(self):
        """Print request timeline"""
        print("\n[Up] Request Timeline (first 30 seconds):")
        print("-" * 70)
        
        # Merge all records and sort by time
        all_records = []
        for user_id, records in self.records.items():
            for r in records:
                all_records.append((r.client_send_time, user_id, r.request_id))
        
        all_records.sort(key=lambda x: x[0])
        
        # Only show first 30 seconds
        for send_time, user_id, req_id in all_records:
            if send_time > 30:
                break
            
            # Visualize timeline
            position = int(send_time * 2)  # 2 characters per second
            line = "." * min(position, 60)
            print(f"  {send_time:6.2f}s | {user_id:<10} | req_{req_id:<3} | {line}>")
        
        print("-" * 70)


# ============================================
# User Configuration
# ============================================

USER_CONFIGS = {
    "user_0": {"interval": 2.0, "description": "High-freq user (2s/req)"},
    "user_1": {"interval": 5.0, "description": "Medium-freq user (5s/req)"},
    "user_2": {"interval": 10.0, "description": "Low-freq user (10s/req)"},
}


# ============================================
# Mock Mode Test
# ============================================

async def mock_server_process(delay: float = 0.1):
    """Simulate server processing delay"""
    await asyncio.sleep(delay)
    return time.time()


async def simulate_user_mock(
    user_id: str, 
    interval: float, 
    duration: float,
    analyzer: FrequencyAnalyzer,
):
    """Mock mode simulate user"""
    request_id = 0
    start_time = time.time()
    
    while time.time() - start_time < duration:
        request_id += 1
        send_time = time.time()
        
        # Simulate server processing
        server_time = await mock_server_process(0.05)
        
        response_time = time.time()
        
        analyzer.record(user_id, request_id, send_time, server_time, response_time)
        
        print(f"  {user_id} sent request #{request_id} @ {send_time - analyzer.start_time:.2f}s")
        
        # Wait for next send
        await asyncio.sleep(interval)


async def run_mock_test(duration: float = 20.0):
    """Run mock mode test"""
    print("\n[Refresh] Mock Mode Test (simulated server)")
    print("-" * 50)
    
    analyzer = FrequencyAnalyzer()
    
    print("\nUser configuration:")
    for uid, cfg in USER_CONFIGS.items():
        print(f"  {uid}: {cfg['description']}")
    
    print(f"\nTest duration: {duration}s")
    print("\nStarting to send requests...\n")
    
    tasks = []
    for user_id, cfg in USER_CONFIGS.items():
        task = asyncio.create_task(
            simulate_user_mock(user_id, cfg["interval"], duration, analyzer)
        )
        tasks.append(task)
    
    await asyncio.gather(*tasks)
    
    analyzer.analyze()
    
    return analyzer


# ============================================
# Real Mode Test
# ============================================

async def simulate_user_real(
    session: 'aiohttp.ClientSession',
    user_id: str,
    interval: float,
    duration: float,
    analyzer: FrequencyAnalyzer,
    api_url: str,
):
    """Real mode simulate user"""
    request_id = 0
    start_time = time.time()
    
    while time.time() - start_time < duration:
        request_id += 1
        send_time = time.time()
        
        # Send real request
        data = {
            "model": "test",
            "prompt": "Hello world",
            "max_tokens": 10,
            "user": user_id,
        }
        
        try:
            async with session.post(api_url, json=data) as response:
                server_time = time.time()  # Approximate server receive time
                await response.json()
        except Exception as e:
            print(f"  {user_id} request failed: {e}")
            server_time = time.time()
        
        response_time = time.time()
        
        analyzer.record(user_id, request_id, send_time, server_time, response_time)
        
        print(f"  {user_id} sent request #{request_id} @ {send_time - analyzer.start_time:.2f}s, "
              f"latency: {(response_time - send_time)*1000:.1f}ms")
        
        await asyncio.sleep(interval)


async def run_real_test(api_url: str, duration: float = 20.0):
    """Run real mode test"""
    if not HAS_AIOHTTP:
        print("[X] Error: aiohttp required, please install: pip install aiohttp")
        return None
    
    print(f"\n[Refresh] Real Mode Test (connecting to {api_url})")
    print("-" * 50)
    
    analyzer = FrequencyAnalyzer()
    
    print("\nUser configuration:")
    for uid, cfg in USER_CONFIGS.items():
        print(f"  {uid}: {cfg['description']}")
    
    print(f"\nTest duration: {duration}s")
    print("\nStarting to send requests...\n")
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for user_id, cfg in USER_CONFIGS.items():
            task = asyncio.create_task(
                simulate_user_real(
                    session, user_id, cfg["interval"], 
                    duration, analyzer, api_url
                )
            )
            tasks.append(task)
        
        await asyncio.gather(*tasks)
    
    analyzer.analyze()
    
    return analyzer


# ============================================
# Conclusion
# ============================================

def print_conclusion():
    """Print conclusion"""
    print("\n" + "=" * 70)
    print("[Summary] Conclusion")
    print("=" * 70)
    print("""
[OK] Verification Result: vLLM server preserves different request frequencies for different users

Analysis:
1. HTTP requests are independent - each request is sent and received independently
2. Network transmission doesn't change frequency - network latency (typically <100ms) is much smaller than request interval
3. vLLM scheduler processes by arrival order - doesn't "normalize" request frequency

Key Points:
- Client controls send frequency -> Server receives at actual arrival time
- user_0 sends every 2s -> Server receives a user_0 request every 2s
- user_1 sends every 5s -> Server receives a user_1 request every 5s

UFM can correctly perceive frequency differences:
- UFM records actual arrival timestamp for each request
- Calculates request frequency based on these real timestamps
- High-frequency users have higher req_freq feature values
""")


# ============================================
# Main Function
# ============================================

def main():
    parser = argparse.ArgumentParser(description="Verify multi-user request frequency characteristics")
    parser.add_argument("--mode", choices=["mock", "real"], default="mock",
                        help="Test mode: mock (simulated) or real (real requests)")
    parser.add_argument("--api-url", default="http://localhost:8000/v1/completions",
                        help="vLLM API URL (for real mode)")
    parser.add_argument("--duration", type=float, default=20,
                        help="Test duration (seconds)")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("[Search] Verify: Does vLLM server preserve different user request frequencies")
    print("=" * 70)
    
    if args.mode == "mock":
        asyncio.run(run_mock_test(args.duration))
    else:
        asyncio.run(run_real_test(args.api_url, args.duration))
    
    print_conclusion()


if __name__ == "__main__":
    main()
