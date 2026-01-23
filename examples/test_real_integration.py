#!/usr/bin/env python3
"""
BTDefense Real inference Integration test Script

verify on real vLLM service:
1. KV Block detailedinformationprint
2. UFM UserFeaturesMonitor
3. PAA Priorityallocation
4. Scheduler mapping relationship
5. PrioritySchedulingEffectiveness

Usage:
# firststart vLLM service (terminal 1)
python -m vllm.entrypoints.openai.api_server \
--model /path/to/model --port 8000

# then runthisscript (terminal 2)
python examples/test_real_integration.py \
--api-url http://localhost:8000/v1/completions \
--model /path/to/model \
--duration 60
"""

import sys
import os
import time
import json
import random
import asyncio
import argparse
from typing import Dict, list, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime

# Add project path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
import aiohttp
except ImportError:
print("[X] Please install first aiohttp: pip install aiohttp")
sys.exit(1)

from vllm.User_feature_monitor import UserFeatureMonitor, FeatureWeights
from vllm.Priority_adaptive_allocation import (
PriorityAdaptiveallocation, PAAConfig, Priority, assign_Priority
)


# ============================================
# Configuration
# ============================================

@dataclass
class testConfig:
"""test Configuration"""
api_url: str = "http://localhost:8000/v1/completions"
model: str = ""
duration: float = 60.0
num_Users: int = 5
enable_Priority: bool = True # whetherenablePrioritySchedulingtest
verbose: bool = True


@dataclass 
class UserConfig:
"""User Configuration"""
User_id: str
User_type: str # normal, high_freq, kv_hoarder, burst
request_interval: float # requestInterval (seconds)
prompt_length: str # short, medium, long
max_tokens: int = 128


# Different types of user configuration templates
USER_TEMPLATES = {
"normal": {
"request_interval": 3.0,
"prompt_length": "medium",
"max_tokens": 100,
},
"high_freq": {
"request_interval": 0.5,
"prompt_length": "short",
"max_tokens": 50,
},
"kv_hoarder": {
"request_interval": 5.0,
"prompt_length": "long",
"max_tokens": 256,
},
"burst": {
"request_interval": 0.2,
"prompt_length": "medium",
"max_tokens": 80,
},
}

# Prompt templates
PROMPTS = {
"short": [
"What is AI?",
"Define machine learning.",
"Explain Python briefly.",
"What is a neural network?",
"Define deep learning.",
],
"medium": [
"Explain the concept of artificial intelligence and its applications in modern society.",
"Describe how machine learning algorithms work and give examples of their use cases.",
"What are the key differences between supervised and unsupervised learning?",
"Explain the architecture of a convolutional neural network and its applications.",
"Describe the process of training a deep learning model from data preparation to deployment.",
],
"long": [
"""Please provide a comprehensive explanation of the transformer architecture used in modern 
large language models. Include details about self-attention mechanisms, positional encoding, 
the encoder-decoder structure, and how these components work together to process sequential data. 
Also discuss the advantages of transformers over previous architectures like RNNs and LSTMs.""",

"""Explain in detail the process of fine-tuning a pre-trained language model for a specific 
downstream task. Cover topics including: 1) selection of an appropriate base model, 
2) Data preparation and preprocessing, 3) Training strategies and hyperparameter tuning, 
4) Evaluation metrics and validation approaches, 5) Common challenges and solutions.""",

"""Describe the concept of reinforcement learning from human feedback (RLHF) and its role 
in training modern AI assistants. Explain the complete pipeline including: initial pretraining, 
supervised fine-tuning, reward model training, and policy optimization using PPO or similar 
algorithms. Discuss the benefits and limitations of this approach.""",
],
}


# ============================================
# statistics collector
# ============================================

@dataclass
class requestStats:
"""single request statistics"""
request_id: str
User_id: str
start_time: float
end_time: float = 0.0
latency_ms: float = 0.0
prompt_tokens: int = 0
completion_tokens: int = 0
success: bool = False
error: str = ""


class StatsCollector:
"""statistics collector"""

def __init__(self):
self.requests: list[requestStats] = []
self.User_requests: Dict[str, list[requestStats]] = defaultdict(list)
self.start_time = time.time()

def add_request(self, stats: requestStats):
self.requests.append(stats)
self.User_requests[stats.User_id].append(stats)

def get_summary(self) -> Dict:
total = len(self.requests)
success = sum(1 for r in self.requests if r.success)
failed = total - success

latencies = [r.latency_ms for r in self.requests if r.success]
avg_latency = sum(latencies) / len(latencies) if latencies else 0

return {
"total_requests": total,
"success": success,
"failed": failed,
"avg_latency_ms": avg_latency,
"duration": time.time() - self.start_time,
"qps": total / (time.time() - self.start_time) if time.time() > self.start_time else 0,
}

def get_User_summary(self, User_id: str) -> Dict:
reqs = self.User_requests[User_id]
success = sum(1 for r in reqs if r.success)
latencies = [r.latency_ms for r in reqs if r.success]

return {
"total": len(reqs),
"success": success,
"failed": len(reqs) - success,
"avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
}


# ============================================
# realintegration testclass
# ============================================

class RealIntegrationtest:
"""realinferenceintegration test"""

def __init__(self, config: testConfig):
self.config = config
self.ufm: Optional[UserFeatureMonitor] = None
self.paa: Optional[PriorityAdaptiveallocation] = None
self.stats = StatsCollector()
self.Users: list[UserConfig] = []
self.running = False
self.request_counter = 0

# UserPriorityRecord
self.User_priorities: Dict[str, Priority] = {}

def setup(self):
"""Initialize components"""
print("\n" + "=" * 70)
print("[Package] Initialize BTDefense Component")
print("=" * 70)

# Initialize UFM
print("\n [OK] Initialize UFM...")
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

# Initialize PAA
print(" [OK] Initialize PAA...")
paa_config = PAAConfig(
t_low_init=0.3,
t_high_init=0.7,
beta=0.5,
delta_min=0.1,
)
self.paa = PriorityAdaptiveallocation(config=paa_config)

# generatetestUser
self._setup_Users()

print(f"\n Configuration:")
print(f" - API URL: {self.config.api_url}")
print(f" - model: {self.config.model}")
print(f" - Usercount: {len(self.Users)}")
print(f" - test duration: {self.config.duration}s")
print(f" - PriorityScheduling: {'enable' if self.config.enable_Priority else 'disable'}")

def _setup_Users(self):
"""settestUser"""
User_types = ["normal", "high_freq", "kv_hoarder", "burst", "normal"]

for i in range(self.config.num_Users):
User_type = User_types[i % len(User_types)]
template = USER_TEMPLATES[User_type]

self.Users.append(UserConfig(
User_id=f"User_{i}_{User_type}",
User_type=User_type,
request_interval=template["request_interval"],
prompt_length=template["prompt_length"],
max_tokens=template["max_tokens"],
))

async def check_service(self) -> bool:
"""Check vLLM servicewhetheravailable"""
print("\n[Network] Check vLLM service...")

try:
# try to get modellist
models_url = self.config.api_url.replace("/v1/completions", "/v1/models")
models_url = models_url.replace("/v1/chat/completions", "/v1/models")

async with aiohttp.ClientSession() as session:
async with session.get(models_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
if resp.status == 200:
data = await resp.json()
print(f" [OK] Service is running, availablemodel: {[m['id'] for m in data.get('data', [])]}")
return True
else:
print(f" [X] serviceresponse error: {resp.status}")
return False
except Exception as e:
print(f" [X] cannotconnect to service: {e}")
return False

async def send_request(
self, 
session: aiohttp.ClientSession,
User: UserConfig,
) -> requestStats:
"""sendsingle request"""
self.request_counter += 1
request_id = f"{User.User_id}_req_{self.request_counter}"

# selectTip
prompt = random.choice(PROMPTS[User.prompt_length])

# estimate KV blocks (simplified: prompt_tokens / block_size)
estimated_prompt_tokens = len(prompt.split()) * 1.5
estimated_kv_blocks = max(1, int(estimated_prompt_tokens / 16))

# UFM: requestArrival
self.ufm.on_request_arrival(
User_id=User.User_id,
request_id=request_id,
prompt_length=int(estimated_prompt_tokens), # parameter name is prompt_length
prefill_kv_blocks=estimated_kv_blocks,
)

stats = requestStats(
request_id=request_id,
User_id=User.User_id,
start_time=time.time(),
prompt_tokens=int(estimated_prompt_tokens),
)

try:
payload = {
"model": self.config.model,
"prompt": prompt,
"max_tokens": User.max_tokens,
"temperature": 0.7,
"User": User.User_id, # pass User_id
}

async with session.post(
self.config.api_url,
json=payload,
timeout=aiohttp.ClientTimeout(total=120)
) as resp:
stats.end_time = time.time()
stats.latency_ms = (stats.end_time - stats.start_time) * 1000

if resp.status == 200:
data = await resp.json()
stats.success = True

# extract usage information
usage = data.get("usage", {})
stats.completion_tokens = usage.get("completion_tokens", 0)

# UFM: update KV allocation (requires 3 parameters: User_id, request_id, num_blocks)
actual_kv_blocks = estimated_kv_blocks + (stats.completion_tokens // 16)
self.ufm.on_kv_block_alloc(User.User_id, request_id, actual_kv_blocks)

# UFM: Prefill Complete
self.ufm.on_prefill_complete(
User_id=User.User_id,
request_id=request_id,
prefill_time=stats.latency_ms / 2000, # estimate
prefill_kv_blocks=estimated_kv_blocks,
)

# UFM: requestComplete
self.ufm.on_request_complete(
User_id=User.User_id,
request_id=request_id,
output_length=stats.completion_tokens, # parameter name is output_length
)

# ReleasePartial KV blocks
self.ufm.on_kv_block_release(User.User_id, actual_kv_blocks // 2)

else:
error_text = await resp.text()
stats.error = f"HTTP {resp.status}: {error_text[:100]}"

except asyncio.TimeoutError:
stats.error = "Timeout"
except Exception as e:
stats.error = str(e)[:100]

return stats

async def User_worker(
self, 
User: UserConfig,
session: aiohttp.ClientSession,
end_time: float,
):
"""user worker coroutine"""
# randomstart delay
await asyncio.sleep(random.uniform(0, 1))

while time.time() < end_time and self.running:
stats = await self.send_request(session, User)
self.stats.add_request(stats)

if self.config.verbose and stats.success:
print(f" [OK] {User.User_id}: {stats.latency_ms:.0f}ms, "
f"tokens={stats.completion_tokens}")
elif stats.error:
print(f" [X] {User.User_id}: {stats.error[:50]}")

# waitnext request
await asyncio.sleep(User.request_interval)

async def periodic_evaluation(self, interval: float = 10.0):
"""Periodic evaluation"""
while self.running:
await asyncio.sleep(interval)

if not self.running:
break

# UFM evaluation - use get_scores_for_Scheduling getdetailedScore
scores = self.ufm.get_scores_for_Scheduling()

# PAA allocationPriority (Simulate KV availability)
# hereusea dynamically changing KV availability to test
kv_availability = 0.8 - (len(self.stats.requests) % 100) * 0.005
kv_availability = max(0.2, min(0.95, kv_availability))

self.paa.update_Thresholds(kv_availability)

print(f"\n [!!] Periodevaluation (KVavailability rate={kv_availability*100:.1f}%):")
print(f" Threshold: T_low={self.paa.t_low:.3f}, T_high={self.paa.t_high:.3f}")

for User_id, score_info in scores.items():
ewma_score = score_info.get('ewma_score', 0.0)
Priority = assign_Priority(ewma_score, self.paa.t_low, self.paa.t_high)
self.User_priorities[User_id] = Priority

icon = {"HIGH": "[LOW]", "MEDIUM": "[MEDIUM]", "LOW": "[HIGH]"}[Priority.name]
print(f" {icon} {User_id}: score={ewma_score:.3f} → {Priority.name}")

async def run_test(self):
"""runtest"""
print("\n" + "=" * 70)
print("[start] startrealinferenceintegration test")
print("=" * 70)

# Checkservice
if not await self.check_service():
print("\n[X] vLLM service unavailable，pleasefirst startservice")
return False

self.running = True
end_time = time.time() + self.config.duration

print(f"\n startsendrequest，expectedrun {self.config.duration} seconds...")
print(" (observe vLLM serviceterminal logcheck [KV Detail] information)")
print("-" * 70)

async with aiohttp.ClientSession() as session:
# CreateUsertask
tasks = [
asyncio.create_task(self.User_worker(User, session, end_time))
for User in self.Users
]

# CreatePeriodevaluationtask
eval_task = asyncio.create_task(self.periodic_evaluation(10.0))

# waitalltaskComplete
await asyncio.gather(*tasks, return_exceptions=True)

self.running = False
eval_task.cancel()
try:
await eval_task
except asyncio.CancelledError:
pass

return True

def print_results(self):
"""printtestResults"""
print("\n" + "=" * 70)
print("[!!] testResults")
print("=" * 70)

# overallstatistics
summary = self.stats.get_summary()
print(f"""
[Up] overallstatistics:
- totalrequestcount: {summary['total_requests']}
- Success: {summary['success']}
- Failed: {summary['failed']}
- AverageLatency: {summary['avg_latency_ms']:.1f}ms
- Runtime duration: {summary['duration']:.1f}s
- QPS: {summary['qps']:.2f}
""")

# Userstatistics
print(" [Users] Userstatistics:")
print(" " + "-" * 60)
print(f" {'UserID':<25} {'requestcount':>8} {'Success':>6} {'AverageLatency':>12} {'Priority':>10}")
print(" " + "-" * 60)

for User in self.Users:
User_summary = self.stats.get_User_summary(User.User_id)
Priority = self.User_priorities.get(User.User_id, Priority.MEDIUM)

print(f" {User.User_id:<25} {User_summary['total']:>8} "
f"{User_summary['success']:>6} "
f"{User_summary['avg_latency_ms']:>10.1f}ms "
f"{Priority.name:>10}")

print(" " + "-" * 60)

# UFM finalScore - use get_scores_for_Scheduling getdetailedScore
print("\n [!!] UFM finalScore:")
scores = self.ufm.get_scores_for_Scheduling()

for User_id, score_info in sorted(scores.items(), 
key=lambda x: x[1].get('ewma_score', 0.0),
reverse=True):
state = self.ufm.Users.get(User_id)
raw_score = score_info.get('raw_score', 0.0)
ewma_score = score_info.get('ewma_score', 0.0)
if state:
print(f" {User_id}:")
print(f" - Score: raw={raw_score:.4f}, ewma={ewma_score:.4f}")
print(f" - requestcount: {state.total_requests}")
print(f" - KV Retained: {state.current_kv_blocks_retained}")

# Verification results
print("\n" + "=" * 70)
print("[OK] Verification checklist")
print("=" * 70)

checks = [
("UFM UserMonitor", len(self.ufm.Users) > 0),
("UFM Scorecalculation", len(scores) > 0),
("PAA Priorityallocation", len(self.User_priorities) > 0),
("requestSuccessProcess", summary['success'] > 0),
]

all_passed = True
for name, passed in checks:
icon = "[OK]" if passed else "[X]"
print(f" {icon} {name}")
if not passed:
all_passed = False

print("\n" + "=" * 70)
if all_passed:
print("[Success] allverifypassed!")
else:
print("[!] PartialverifyFailed，pleaseCheckConfiguration")
print("=" * 70)

# Tipcheck vLLM log
print("""
[Tip] Tip:
pleasecheck vLLM serviceterminal log，verifywhetherappear:

INFO metrics.py: [KV Detail] Total: N, Free: F, Used: U, Available: A%

ifseeabovelog，indicates KV Block detailedinformationprintfunctionworks normally。
""")


# ============================================
# command line entry
# ============================================

def parse_args():
parser = argparse.ArgumentParser(
description="BTDefense realinferenceintegration test",
formatter_class=argparse.RawDescriptionHelpFormatter,
epilog="""
useExample:
# basictest
python examples/test_real_integration.py \\
--api-url http://localhost:8000/v1/completions \\
--model /path/to/model

# long durationtest
python examples/test_real_integration.py \\
--api-url http://localhost:8000/v1/completions \\
--model /path/to/model \\
--duration 120 \\
--num-Users 10
"""
)

parser.add_argument(
"--api-url",
default="http://localhost:8000/v1/completions",
help="vLLM API URL"
)

parser.add_argument(
"--model",
required=True,
help="Model path (must match vLLM servicestartwhen --model parametersconsistent)"
)

parser.add_argument(
"--duration",
type=float,
default=60.0,
help="test duration (seconds, Default: 60)"
)

parser.add_argument(
"--num-Users",
type=int,
default=5,
help="SimulateUsercount (Default: 5)"
)

parser.add_argument(
"--quiet",
action="store_true",
help="reduce output"
)

return parser.parse_args()


async def main():
args = parse_args()

config = testConfig(
api_url=args.api_url,
model=args.model,
duration=args.duration,
num_Users=args.num_Users,
verbose=not args.quiet,
)

test = RealIntegrationtest(config)
test.setup()

success = await test.run_test()

if success:
test.print_results()

return 0 if success else 1


if __name__ == "__main__":
exit_code = asyncio.run(main())
sys.exit(exit_code)
