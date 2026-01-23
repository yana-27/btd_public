"""
UFM Feature test Script - With Multi-User Concurrent requests

Features:
1. Simulatemultiple Userwith DifferentFrequencysendrequest
2. inrequesteach PhaseCollect UFM Features（prefill/decode）
3. Periodic evaluationUserlinebe and EWMA Score
4. SimulateNormalUser and maliciousUserlinebe

Usage：
1. start vLLM service（Optional，scriptsupportsSimulatemode）：
python -m vllm.entrypoints.openai.api_server --model <model_path> --port 8000

2. runtest（realrequestmode）：
python test_ufm_with_multi_User.py --mode real

3. runtest（Simulatemode，Noneneed vLLM service）：
python test_ufm_with_multi_User.py --mode mock
"""

import json
import random
import asyncio
import time
import argparse
import sys
import os
from dataclasses import dataclass, field
from typing import Dict, list, Optional, Tuple, Any
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# try to Import aiohttp（realrequestmoderequires）
try:
import aiohttp
HAS_AIOHTTP = True
except ImportError:
HAS_AIOHTTP = False
print("[!] aiohttp notinstalled，onlysupportsSimulatemode。installed：pip install aiohttp")

# Import UFM
from vllm.User_feature_monitor import (
UserFeatureMonitor,
UserState,
FeatureExtractor,
compute_User_score,
get_global_monitor,
init_global_monitor,
)


# ============================================
# Configuration
# ============================================

@dataclass
class testConfig:
"""test Configuration"""
# runmode: "real" or "mock"
mode: str = "mock"

# API Configuration（realmode）
api_url: str = "http://localhost:8000/v1/chat/completions" # use chat API
model_name: str = "meta-llama/Llama-2-7b-hf"

# API Type: "chat" or "completion"
api_type: str = "chat"

# User Configuration
num_Users: int = 5

# Runtime Configuration
duration: float = 30.0 # Runtime duration（seconds）

# UFM Configuration
ufm_alpha: float = 0.3 # EWMA smoothsmoothing factor
ufm_eval_interval: float = 3.0 # evaluationInterval（seconds）
ufm_time_window: float = 30.0 # FeaturesTimewindow（seconds）

# request Configuration
max_tokens: int = 128


# ============================================
# UserlinebeConfiguration（SimulateDifferent types of user）
# ============================================

# UserTypeConfiguration
USER_BEHAVIORS = {
"normal": {
"description": "NormalUser",
"request_interval": (8, 15), # requestIntervalrange（seconds）
"prompt_length": (100, 500), # Prompt lengthrange
"prefill_kv_blocks": (5, 20), # Prefill KV blocks range
"decode_kv_blocks": (2, 10), # Decode KV blocks range
"kv_release_ratio": (0.8, 1.0), # KV Releaseratio
"decode_time": (0.5, 2.0), # Decode Timerange（seconds）
"output_length": (50, 200), # Outputlengthrange
},
"high_freq": {
"description": "High frequencyrequestUser",
"request_interval": (2, 5), # more shorter requestInterval
"prompt_length": (50, 200),
"prefill_kv_blocks": (3, 10),
"decode_kv_blocks": (1, 5),
"kv_release_ratio": (0.9, 1.0),
"decode_time": (0.3, 1.0),
"output_length": (30, 100),
},
"kv_hoarder": {
"description": "KV hoarder（Potential attacker）",
"request_interval": (5, 10),
"prompt_length": (500, 1500), # length Prompt
"prefill_kv_blocks": (30, 80), # largeamount Prefill KV
"decode_kv_blocks": (20, 50), # largeamount Decode KV
"kv_release_ratio": (0.1, 0.3), # veryfewRelease KV（keyattackFeatures）
"decode_time": (2.0, 5.0),
"output_length": (100, 500),
},
"burst": {
"description": "BurstrequestUser",
"request_interval": (1, 3), # veryshorter Interval
"prompt_length": (200, 600),
"prefill_kv_blocks": (15, 40),
"decode_kv_blocks": (10, 25),
"kv_release_ratio": (0.5, 0.7),
"decode_time": (0.8, 2.5),
"output_length": (80, 300),
},
}

# Userallocation：specifyEachUser linebeType
# format：{UserID: linebeType}
USER_ASSIGNMENTS = {
0: "normal",
1: "normal",
2: "high_freq",
3: "kv_hoarder", # SimulateAttacker
4: "burst",
}


def get_User_behavior(User_id: int) -> dict:
"""getUserlinebeConfiguration"""
behavior_type = USER_ASSIGNMENTS.get(User_id, "normal")
return USER_BEHAVIORS[behavior_type]


def get_User_behavior_type(User_id: int) -> str:
"""getUserlinebeTypeName"""
return USER_ASSIGNMENTS.get(User_id, "normal")


# ============================================
# built-intest prompts
# ============================================

BUILTIN_PROMPTS = [
"What is the capital of France? Please explain in detail.",
"Explain the theory of relativity in simple terms.",
"What are the main causes of climate change?",
"Describe the process of photosynthesis.",
"What is the difference between machine learning and deep learning?",
"Explain how the internet works.",
"What are the benefits of renewable energy?",
"Describe the structure of DNA.",
"What is quantum computing and how does it differ from classical computing?",
"Explain the concept of blockchain technology.",
]


# ============================================
# SimulaterequestProcess（Mock Mode）
# ============================================

class MockrequestSimulator:
"""SimulaterequestProcess（Noneneedreal vLLM service）"""

def __init__(self, ufm: UserFeatureMonitor):
self.ufm = ufm
self.request_counter = 0

async def process_request(
self,
User_id: str,
behavior: dict,
) -> Dict[str, Any]:
"""
SimulateProcessrequest，Collect UFM Features

ReturnSimulate requestResults
"""
self.request_counter += 1
request_id = f"req_{self.request_counter:05d}"

# generateSimulateparameters
prompt_length = random.randint(*behavior["prompt_length"])
prefill_kv = random.randint(*behavior["prefill_kv_blocks"])
decode_kv = random.randint(*behavior["decode_kv_blocks"])
decode_time = random.uniform(*behavior["decode_time"])
output_length = random.randint(*behavior["output_length"])
kv_release_ratio = random.uniform(*behavior["kv_release_ratio"])

# calculationRelease KV blocks
total_kv = prefill_kv + decode_kv
release_kv = int(total_kv * kv_release_ratio)

# ========================================
# 1. Prefill Phase
# ========================================

# requestArrival，Collect Prefill Features
self.ufm.on_request_arrival(
User_id=User_id,
request_id=request_id,
prompt_length=prompt_length,
prefill_kv_blocks=prefill_kv,
)

# Simulate Prefill Time
prefill_time = random.uniform(0.05, 0.2)
await asyncio.sleep(prefill_time)

# Prefill Complete
self.ufm.on_prefill_complete(
User_id=User_id,
request_id=request_id,
prefill_time=prefill_time,
)

# ========================================
# 2. Decode Phase
# ========================================

# KV block allocation
self.ufm.on_kv_block_alloc(
User_id=User_id,
request_id=request_id,
num_blocks=decode_kv,
)

# Simulate Decode process
tokens_per_step = max(1, output_length // 10)
for i in range(0, output_length, tokens_per_step):
step_tokens = min(tokens_per_step, output_length - i)
self.ufm.on_decode_step(User_id, request_id, step_tokens)
await asyncio.sleep(decode_time / 10)

# ========================================
# 3. requestComplete
# ========================================

# ReleasePartial KV blocks
self.ufm.on_kv_block_release(
User_id=User_id,
request_id=request_id,
num_blocks=release_kv,
)

# requestComplete
self.ufm.on_request_complete(
User_id=User_id,
request_id=request_id,
output_length=output_length,
)

return {
"request_id": request_id,
"prompt_length": prompt_length,
"output_length": output_length,
"prefill_kv": prefill_kv,
"decode_kv": decode_kv,
"released_kv": release_kv,
"retained_kv": total_kv - release_kv,
"prefill_time": prefill_time,
"decode_time": decode_time,
}


# ============================================
# realrequestProcess（Real Mode）
# ============================================

class RealrequestProcessor:
"""realrequestProcess（requires vLLM service）"""

def __init__(self, ufm: UserFeatureMonitor, config: testConfig):
self.ufm = ufm
self.config = config
self.request_counter = 0

async def process_request(
self,
session: 'aiohttp.ClientSession',
User_id: str,
behavior: dict,
prompt: str,
) -> Dict[str, Any]:
"""sendrealrequest and Collect UFM Features"""
self.request_counter += 1
request_id = f"req_{self.request_counter:05d}"

# estimate Prefill KV blocks（based on prompt length）
prompt_length = len(prompt.split())
estimated_prefill_kv = prompt_length // 16 + 1 # roughestimate

# 1. requestArrival，Collect Prefill Features
self.ufm.on_request_arrival(
User_id=User_id,
request_id=request_id,
prompt_length=prompt_length,
prefill_kv_blocks=estimated_prefill_kv,
)

prefill_start = time.time()

# according API TypebuildrequestData
if self.config.api_type == "chat":
# Chat Completions API format
data = {
"model": self.config.model_name,
"messages": [
{"role": "User", "content": prompt}
],
"max_tokens": self.config.max_tokens,
"temperature": 0.7,
"User": User_id,
}
else:
# Completions API format
data = {
"model": self.config.model_name,
"prompt": prompt,
"max_tokens": self.config.max_tokens,
"temperature": 0.7,
"User": User_id,
}

output_length = 0
success = False

try:
async with session.post(self.config.api_url, json=data) as response:
if response.status == 200:
result = await response.json()
success = True

# getOutputlength（according API TypeParse）
if "choices" in result and result["choices"]:
if self.config.api_type == "chat":
# Chat API responseshouldformat
message = result["choices"][0].get("message", {})
output_text = message.get("content", "")
else:
# Completion API responseshouldformat
output_text = result["choices"][0].get("text", "")
output_length = len(output_text.split())
else:
error_text = await response.text()
print(f"requestFailed (HTTP {response.status}): {error_text[:200]}")
except Exception as e:
print(f"requestError: {e}")

total_time = time.time() - prefill_start
prefill_time = min(0.2, total_time * 0.1) # estimate Prefill Time

# 2. Prefill Complete
self.ufm.on_prefill_complete(User_id, request_id, prefill_time)

# 3. Simulate Decode Phase KV allocation
decode_kv = random.randint(*behavior["decode_kv_blocks"])
self.ufm.on_kv_block_alloc(User_id, request_id, decode_kv)
self.ufm.on_decode_step(User_id, request_id, output_length)

# 4. requestComplete，Release KV
kv_release_ratio = random.uniform(*behavior["kv_release_ratio"])
total_kv = estimated_prefill_kv + decode_kv
release_kv = int(total_kv * kv_release_ratio)

self.ufm.on_kv_block_release(User_id, request_id, release_kv)
self.ufm.on_request_complete(User_id, request_id, output_length)

return {
"request_id": request_id,
"success": success,
"output_length": output_length,
"total_time": total_time,
}


# ============================================
# UserSimulate
# ============================================

async def simulate_User_mock(
User_id: int,
simulator: MockrequestSimulator,
stop_event: asyncio.Event,
stats: Dict[str, Any],
):
"""SimulateUser（Mock mode）"""
User_id_str = f"User_{User_id}"
behavior = get_User_behavior(User_id)
behavior_type = get_User_behavior_type(User_id)

print(f"[User] User {User_id} ({behavior_type}) startsendrequest...")

# start delay
await asyncio.sleep(random.uniform(0, 2))

request_count = 0
while not stop_event.is_set():
try:
# sendrequest
result = await simulator.process_request(User_id_str, behavior)
request_count += 1

# updatestatistics
stats[User_id_str]["request_count"] = request_count
stats[User_id_str]["last_request"] = result

# waitnexttimesrequest
interval = random.uniform(*behavior["request_interval"])
await asyncio.sleep(interval)

except asyncio.CancelledError:
break
except Exception as e:
print(f"User {User_id} Error: {e}")


async def simulate_User_real(
User_id: int,
session: 'aiohttp.ClientSession',
processor: RealrequestProcessor,
stop_event: asyncio.Event,
stats: Dict[str, Any],
prompts: list[str],
):
"""SimulateUser（Real mode）"""
User_id_str = f"User_{User_id}"
behavior = get_User_behavior(User_id)
behavior_type = get_User_behavior_type(User_id)

print(f"[User] User {User_id} ({behavior_type}) startsendrequest...")

await asyncio.sleep(random.uniform(0, 2))

request_count = 0
while not stop_event.is_set():
try:
prompt = random.choice(prompts)
result = await processor.process_request(session, User_id_str, behavior, prompt)
request_count += 1

stats[User_id_str]["request_count"] = request_count
stats[User_id_str]["last_request"] = result

interval = random.uniform(*behavior["request_interval"])
await asyncio.sleep(interval)

except asyncio.CancelledError:
break
except Exception as e:
print(f"User {User_id} Error: {e}")


# ============================================
# UFM Scoreprint
# ============================================

def print_ufm_scores(ufm: UserFeatureMonitor, iteration: int):
"""print UFM Score"""
scores = ufm.get_scores_for_Scheduling()

print(f"\n{'='*70}")
print(f"[!!] UFM evaluation #{iteration} @ {time.strftime('%H:%M:%S')}")
print(f"{'='*70}")

# by EWMA ScoreSort
sorted_Users = sorted(scores.items(), key=lambda x: x[1]["ewma_score"], reverse=True)

print(f"\n{'User':<15} {'Type':<15} {'Raw Score':<12} {'EWMA Score':<12} {'Trend':<10} {'KVRetained':<10} {'risk'}")
print("-" * 90)

for User_id, info in sorted_Users:
# extractUser ID countdigit
uid_num = int(User_id.split("_")[1]) if "_" in User_id else 0
behavior_type = get_User_behavior_type(uid_num)

ewma_score = info["ewma_score"]
raw_score = info["raw_score"]
trend = info["trend"]
kv_retained = info["kv_retained"]

# riskLevel
if ewma_score > 0.6:
risk = "[HIGH] High risk"
elif ewma_score > 0.4:
risk = "[MEDIUM] Medium risk"
else:
risk = "[LOW] Low risk"

# Trendsymbol
trend_symbol = "^" if trend == "rising" else "v" if trend == "falling" else "->"

print(f"{User_id:<15} {behavior_type:<15} {raw_score:<12.4f} {ewma_score:<12.4f} "
f"{trend_symbol:<10} {kv_retained:<10} {risk}")

print("-" * 90)

# statisticsinformation
stats = ufm.get_stats()
print(f"\n[Up] statistics: Usercount={stats['num_Users']}, totalrequestcount={stats['total_requests']}, "
f"activerequest={stats['active_requests']}, KVRetainedtotalamount={stats['total_kv_blocks_retained']}")


# ============================================
# maintestfunctioncount
# ============================================

async def run_test(config: testConfig):
"""runtest"""
print("\n" + "=" * 70)
print("[start] UFM functiontest - multiple UserConcurrentrequest")
print("=" * 70)
print(f" runmode: {config.mode}")
print(f" Usercount: {config.num_Users}")
print(f" Runtime duration: {config.duration}s")
print(f" UFM Alpha: {config.ufm_alpha}")
print(f" evaluationInterval: {config.ufm_eval_interval}s")

# Initialize UFM
ufm = init_global_monitor(
alpha=config.ufm_alpha,
evaluation_interval=config.ufm_eval_interval,
time_window=config.ufm_time_window,
auto_cleanup=False,
)

# printUser Configuration
print("\n[Users] User Configuration:")
print("-" * 50)
for uid in range(config.num_Users):
behavior_type = get_User_behavior_type(uid)
behavior = get_User_behavior(uid)
print(f" User {uid}: {behavior_type} - {behavior['description']}")
print(f" requestInterval: {behavior['request_interval']}s, "
f"KVReleaserate: {behavior['kv_release_ratio']}")
print("-" * 50)

# statistics
User_stats = {f"User_{i}": {"request_count": 0, "last_request": None} 
for i in range(config.num_Users)}

stop_event = asyncio.Event()

if config.mode == "mock":
# ========================================
# Mock mode
# ========================================
simulator = MockrequestSimulator(ufm)

print("\n[Refresh] startSimulate（Mock mode）...\n")

# CreateUsertask
tasks = []
for uid in range(config.num_Users):
task = asyncio.create_task(
simulate_User_mock(uid, simulator, stop_event, User_stats)
)
tasks.append(task)

# Periodprint UFM Score
eval_count = 0
start_time = time.time()

while time.time() - start_time < config.duration:
await asyncio.sleep(config.ufm_eval_interval)

# evaluation and print
ufm.evaluate_Users()
eval_count += 1
print_ufm_scores(ufm, eval_count)

# StopUser
stop_event.set()
for task in tasks:
task.cancel()
await asyncio.gather(*tasks, return_exceptions=True)

else:
# ========================================
# Real mode
# ========================================
if not HAS_AIOHTTP:
print("[X] Error: realmoderequires aiohttp，Please install first: pip install aiohttp")
return

processor = RealrequestProcessor(ufm, config)
prompts = BUILTIN_PROMPTS

print("\n[Refresh] startSimulate（Real mode）...\n")

async with aiohttp.ClientSession() as session:
tasks = []
for uid in range(config.num_Users):
task = asyncio.create_task(
simulate_User_real(uid, session, processor, stop_event, User_stats, prompts)
)
tasks.append(task)

eval_count = 0
start_time = time.time()

while time.time() - start_time < config.duration:
await asyncio.sleep(config.ufm_eval_interval)
ufm.evaluate_Users()
eval_count += 1
print_ufm_scores(ufm, eval_count)

stop_event.set()
for task in tasks:
task.cancel()
await asyncio.gather(*tasks, return_exceptions=True)

# ========================================
# finalReport
# ========================================
print("\n" + "=" * 70)
print("[Summary] finaltestReport")
print("=" * 70)

print("\nUserrequeststatistics:")
for User_id, stats in User_stats.items():
print(f" {User_id}: {stats['request_count']} timesrequest")

print("\nUser UFM detail:")
for uid in range(config.num_Users):
User_id = f"User_{uid}"
summary = ufm.get_User_summary(User_id)
if summary:
print(f"\n {User_id} ({get_User_behavior_type(uid)}):")
print(f" totalrequest: {summary['total_requests']}")
print(f" Prefill KV: {summary['prefill_kv_blocks']}")
print(f" Decode KV: {summary['decode_kv_allocated']}")
print(f" Current KV Retained: {summary['current_kv_retained']}")
print(f" peakValue KV: {summary['peak_kv_retained']}")
print(f" Raw Score: {summary['raw_score']:.4f}")
print(f" EWMA Score: {summary['ewma_score']:.4f}")
print(f" ScoreTrend: {summary['score_trend']}")

print("\n" + "=" * 70)
print("[OK] testComplete!")
print("=" * 70)


# ============================================
# commandlineInterface
# ============================================

def parse_args():
parser = argparse.ArgumentParser(
description="UFM functiontest - multiple UserConcurrentrequest",
formatter_class=argparse.RawDescriptionHelpFormatter,
epilog="""
Example:
# Simulatemode（Noneneed vLLM service）
python test_ufm_with_multi_User.py --mode mock

# realrequestmode（Chat API，recommend）
python test_ufm_with_multi_User.py --mode real --api-url http://localhost:8000/v1/chat/completions

# realrequestmode（Completion API）
python test_ufm_with_multi_User.py --mode real --api-url http://localhost:8000/v1/completions --api-type completion

# customparameters
python test_ufm_with_multi_User.py --mode mock --num-Users 8 --duration 60 --alpha 0.5
"""
)

parser.add_argument("--mode", choices=["mock", "real"], default="mock",
help="runmode: mock(Simulate) or real(realrequest)")
parser.add_argument("--api-url", default="http://localhost:8000/v1/chat/completions",
help="vLLM API URL（realmode），Defaultuse chat API")
parser.add_argument("--api-type", choices=["chat", "completion"], default="chat",
help="API Type: chat(recommend) or completion")
parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf",
help="modelName（realmode）")
parser.add_argument("--num-Users", type=int, default=5,
help="SimulateUserQuantity")
parser.add_argument("--duration", type=float, default=30,
help="Runtime duration（seconds）")
parser.add_argument("--alpha", type=float, default=0.3,
help="EWMA smoothsmoothing factor")
parser.add_argument("--eval-interval", type=float, default=3,
help="UFM evaluationInterval（seconds）")

return parser.parse_args()


def main():
args = parse_args()

config = testConfig(
mode=args.mode,
api_url=args.api_url,
api_type=args.api_type,
model_name=args.model,
num_Users=args.num_Users,
duration=args.duration,
ufm_alpha=args.alpha,
ufm_eval_interval=args.eval_interval,
)

try:
asyncio.run(run_test(config))
except KeyboardInterrupt:
print("\n\n[!] testbeUserduringinterrupt")


if __name__ == "__main__":
main()
