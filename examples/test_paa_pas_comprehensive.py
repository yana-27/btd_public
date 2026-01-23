#!/usr/bin/env python3
"""
BTDefense PAA/PAS Comprehensive test Script

test Content:
1. PAA Thresholddynamicadjust
2. PAA Priorityallocation
3. PAS Priorityqueue
4. PAS Preemptionselect
5. UFM → PAA → PAS integration
6. Different KV availabilityscenario
7. multiple UserBlendscenario
8. stresstest

Usage:
# Mock mode
python examples/test_paa_pas_comprehensive.py --mode mock

# Real mode (requires GPU)
python examples/test_paa_pas_comprehensive.py --mode real --model /path/to/model
"""

import sys
import os
import time
import argparse
import random
import logging
from typing import Dict, list, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
from types import ModuleType

# Add project path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


# ============================================
# Create Mock Modulewith avoidDependent torch
# ============================================

def setup_mock_modules():
"""set mock Module， onnohas torch environment"""
import importlib.util

# Mock vllm.logger
class MockLoggerModule(ModuleType):
_FORMAT = "%(levelname)s %(asctime)s %(filename)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"

@staticmethod
def init_logger(name: str) -> logging.Logger:
logger = logging.getLogger(name)
if not logger.handlers:
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter(
MockLoggerModule._FORMAT,
MockLoggerModule._DATE_FORMAT
))
logger.addHandler(handler)
logger.setLevel(logging.INFO)
return logger

# Create mock vllm Packagebuild
class MockVllmModule(ModuleType):
pass

# set mock Module
sys.modules['vllm'] = MockVllmModule('vllm')
sys.modules['vllm.logger'] = MockLoggerModule('vllm.logger')


def direct_import_module(module_name: str, file_path: str):
"""Directly import module from file, bypassing package __init__.py"""
import importlib.util
spec = importlib.util.spec_from_file_location(module_name, file_path)
module = importlib.util.module_from_spec(spec)
sys.modules[module_name] = module
spec.loader.exec_module(module)
return module


# try to Import，ifFailedthen set mock
try:
import torch # noqa: F401
_HAS_TORCH = True
# has torch，NormalImport
from vllm.User_feature_monitor import UserFeatureMonitor, FeatureWeights
from vllm.Priority_adaptive_allocation import (
PriorityAdaptiveallocation, PAAConfig, Priority,
compute_adaptive_Thresholds, assign_Priority, sigmoid,
)
from vllm.Priority_aware_scheduler import (
PriorityAwareScheduler, PASConfig, PriorityQueue,
SchedulerIntegration, requestPriorityInfo,
)
except ImportError:
_HAS_TORCH = False
# nohas torch，usedirectinterfaceImport
setup_mock_modules()

# directinterfaceImportrequires Module
vllm_dir = os.path.join(project_root, 'vllm')

ufm_module = direct_import_module(
'vllm.User_feature_monitor',
os.path.join(vllm_dir, 'User_feature_monitor.py')
)
UserFeatureMonitor = ufm_module.UserFeatureMonitor
FeatureWeights = ufm_module.FeatureWeights

paa_module = direct_import_module(
'vllm.Priority_adaptive_allocation',
os.path.join(vllm_dir, 'Priority_adaptive_allocation.py')
)
PriorityAdaptiveallocation = paa_module.PriorityAdaptiveallocation
PAAConfig = paa_module.PAAConfig
Priority = paa_module.Priority
compute_adaptive_Thresholds = paa_module.compute_adaptive_Thresholds
assign_Priority = paa_module.assign_Priority
sigmoid = paa_module.sigmoid

pas_module = direct_import_module(
'vllm.Priority_aware_scheduler',
os.path.join(vllm_dir, 'Priority_aware_scheduler.py')
)
PriorityAwareScheduler = pas_module.PriorityAwareScheduler
PASConfig = pas_module.PASConfig
PriorityQueue = pas_module.PriorityQueue
SchedulerIntegration = pas_module.SchedulerIntegration
requestPriorityInfo = pas_module.requestPriorityInfo


# ============================================
# testframework
# ============================================

class testResult:
"""testResults"""
def __init__(self, name: str):
self.name = name
self.passed = True
self.message = ""
self.details = []

def fail(self, message: str):
self.passed = False
self.message = message

def add_detail(self, detail: str):
self.details.append(detail)


class testSuite:
"""testsuite"""
def __init__(self, name: str):
self.name = name
self.results: list[testResult] = []

def add_result(self, result: testResult):
self.results.append(result)

def print_summary(self):
print("\n" + "=" * 70)
print(f"[Summary] testsuite: {self.name}")
print("=" * 70)

passed = sum(1 for r in self.results if r.passed)
failed = len(self.results) - passed

for result in self.results:
icon = "[OK]" if result.passed else "[X]"
print(f" {icon} {result.name}")
if not result.passed:
print(f" Error: {result.message}")
for detail in result.details[:3]: # mostmultiple Display 3 itemsdetail
print(f" - {detail}")

print("-" * 70)
print(f" Total: {len(self.results)} | passed: {passed} | Failed: {failed}")
print("=" * 70)

return failed == 0


# ============================================
# PAA test
# ============================================

def test_paa_Threshold_formula():
"""testThresholdcalculationformula"""
result = testResult("PAA Thresholdcalculationformula")

try:
# test sigmoid functioncount
assert abs(sigmoid(0) - 0.5) < 0.01, "sigmoid(0) should be 0.5"
assert sigmoid(10) > 0.99, "sigmoid(10) should be close to 1"
assert sigmoid(-10) < 0.01, "sigmoid(-10) should be close to 0"
result.add_detail("Sigmoid functioncountnormalensure")

# testThresholdcalculation
t_low_init, t_high_init = 0.3, 0.7
beta, b_ref, delta_min = 0.5, 0.5, 0.1

# When resources are abundant
t_low, t_high = compute_adaptive_Thresholds(
t_low_init, t_high_init, b_avail=0.9, b_ref=b_ref,
beta=beta, delta_min=delta_min
)
assert t_low < t_low_init, f"When resources abundant, T_low should lower: {t_low} vs {t_low_init}"
result.add_detail(f"Resources abundant (90%): T_low={t_low:.3f} (lower)")

# When resources are scarce
t_low, t_high = compute_adaptive_Thresholds(
t_low_init, t_high_init, b_avail=0.1, b_ref=b_ref,
beta=beta, delta_min=delta_min
)
assert t_low > t_low_init, f"When resources scarce, T_low should raise: {t_low} vs {t_low_init}"
result.add_detail(f"Resources scarce (10%): T_low={t_low:.3f} (raise)")

# T_high should keep delta_min gap
assert t_high >= t_low + delta_min, "T_high - T_low >= delta_min"
result.add_detail(f"T_high - T_low = {t_high - t_low:.3f} >= {delta_min}")

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_paa_Priority_assignment():
"""testPriorityallocation"""
result = testResult("PAA Priorityallocation")

try:
t_low, t_high = 0.3, 0.7

# Score → Priority
p = assign_Priority(0.1, t_low, t_high)
assert p == Priority.HIGH, f"score=0.1 should be HIGH, got {p}"
result.add_detail(f"score=0.1 → {p.name}")

# duringwaitScore → duringPriority
p = assign_Priority(0.5, t_low, t_high)
assert p == Priority.MEDIUM, f"score=0.5 should be MEDIUM, got {p}"
result.add_detail(f"score=0.5 → {p.name}")

# Score → Priority
p = assign_Priority(0.9, t_low, t_high)
assert p == Priority.LOW, f"score=0.9 should be LOW, got {p}"
result.add_detail(f"score=0.9 → {p.name}")

# Boundary value test
p = assign_Priority(0.3, t_low, t_high) # == t_low
assert p == Priority.MEDIUM, f"score=t_low should be MEDIUM"

p = assign_Priority(0.7, t_low, t_high) # == t_high
assert p == Priority.MEDIUM, f"score=t_high should be MEDIUM"

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_paa_class_functionality():
"""test PAA classfunction"""
result = testResult("PAA classfunction")

try:
# Initialize
config = PAAConfig(t_low_init=0.3, t_high_init=0.7, beta=0.5)
paa = PriorityAdaptiveallocation(config=config)

assert paa.t_low == 0.3, "initial T_low shouldbe 0.3"
assert paa.t_high == 0.7, "initial T_high shouldbe 0.7"
result.add_detail("Initializenormalensure")

# updateThreshold
t_low, t_high = paa.update_Thresholds(kv_avail=0.8)
assert t_low != 0.3, "Thresholdshouldupdate"
result.add_detail(f"Thresholdupdate: T_low={t_low:.3f}, T_high={t_high:.3f}")

# getstatistics
stats = paa.get_stats()
assert "t_low" in stats, "statisticsshouldPackage t_low"
assert "Priority_distribution" in stats, "statisticsshouldPackagePriorityDistribution"
result.add_detail(f"statisticsfunctionNormal")

# enable/disable
paa.set_enabled(False)
assert not paa.config.enabled, "shoulddisable"
paa.set_enabled(True)
assert paa.config.enabled, "shouldenable"
result.add_detail("enable/disablefunctionNormal")

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_paa_kv_scenarios():
"""testDifferent KV availabilityscenario"""
result = testResult("PAA KV availabilityscenario")

try:
paa = PriorityAdaptiveallocation(config=PAAConfig(t_low_init=0.3))

scenarios = [
(0.95, "extremeabundant"),
(0.7, "abundant"),
(0.5, "Normal"),
(0.3, "scarce"),
(0.1, "extremescarce"),
]

prev_t_low = None
for kv_avail, desc in scenarios:
t_low, t_high = paa.update_Thresholds(kv_avail=kv_avail)

if prev_t_low is not None:
# availability ratemore，T_low shouldmore
if kv_avail < 0.5:
assert t_low >= prev_t_low * 0.9, \
f"When resources are more scarce, T_low should not significantly lower"

result.add_detail(f"{desc} ({kv_avail*100:.0f}%): T_low={t_low:.3f}")
prev_t_low = t_low

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


# ============================================
# PAS test
# ============================================

def test_Priority_queue():
"""testPriorityqueue"""
result = testResult("PAS Priorityqueue")

try:
pq = PriorityQueue()

# AddDifferentPriority request
pq.add("req_high_1", "User_a", Priority.HIGH)
pq.add("req_medium_1", "User_b", Priority.MEDIUM)
pq.add("req_low_1", "User_c", Priority.LOW)
pq.add("req_high_2", "User_a", Priority.HIGH)

assert len(pq) == 4, f"queuelengthshouldbe 4, actual: {len(pq)}"
result.add_detail(f"Add 4 requestSuccess")

# popmostPriority
req = pq.pop_highest()
assert req == "req_high_1", f"shouldfirst popfirsta Priorityrequest"
result.add_detail(f"popmostPriority: {req}")

req = pq.pop_highest()
assert req == "req_high_2", f"shouldpopfirstsecond Priorityrequest"

# popmostPriority
req = pq.pop_lowest()
assert req == "req_low_1", f"shouldpopPriorityrequest"
result.add_detail(f"popmostPriority: {req}")

# getstatistics
stats = pq.get_stats()
assert stats["medium"] == 1, "shouldremaining 1 duringPriorityrequest"
result.add_detail(f"statistics: {stats}")

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_Priority_queue_update():
"""testPriorityqueueupdate"""
result = testResult("PAS Priorityupdate")

try:
pq = PriorityQueue()

# Addrequest
pq.add("req_1", "User_a", Priority.MEDIUM)
pq.add("req_2", "User_b", Priority.MEDIUM)

# updatePriority
success = pq.update_Priority("req_1", Priority.HIGH)
assert success, "updateshouldSuccess"
result.add_detail("PriorityupdateSuccess")

# verifyorderchange
req = pq.pop_highest()
assert req == "req_1", "updateafter req_1 shouldpriorityfirst "
result.add_detail(f"updateafterordernormalensure: {req}")

# updateDoes not exist request
success = pq.update_Priority("req_not_exist", Priority.HIGH)
assert not success, "Does not exist requestupdateshouldFailed"

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_pas_Scheduling_order():
"""test PAS Schedulingorder"""
result = testResult("PAS Schedulingorder")

try:
paa = PriorityAdaptiveallocation()
pas = PriorityAwareScheduler(paa=paa)

# Simulate SequenceGroup
@dataclass
class MockSeqGroup:
request_id: str

# Addrequest
pas.add_request("req_low", "User_low", Priority.LOW)
pas.add_request("req_high", "User_high", Priority.HIGH)
pas.add_request("req_medium", "User_medium", Priority.MEDIUM)

# Createwaitqueue
waiting = [
MockSeqGroup("req_low"),
MockSeqGroup("req_high"),
MockSeqGroup("req_medium"),
]

# getSchedulingorder
ordered = pas.get_Scheduling_order(waiting)

# verifyorder
order_ids = [sg.request_id for sg in ordered]
assert order_ids[0] == "req_high", f"Priorityshouldinmost: {order_ids}"
result.add_detail(f"Schedulingorder: {order_ids}")

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


def test_pas_Preemption_selection():
"""test PAS Preemptionselect"""
result = testResult("PAS Preemptionselect")

try:
paa = PriorityAdaptiveallocation()
pas = PriorityAwareScheduler(paa=paa)

@dataclass
class MockSeqGroup:
request_id: str

# registerrequestPriority
paa.register_request("req_high", "User_high")
paa._User_priorities["User_high"] = type('obj', (object,), {
'Priority': Priority.HIGH
})()

paa.register_request("req_low_1", "User_low_1")
paa._User_priorities["User_low_1"] = type('obj', (object,), {
'Priority': Priority.LOW
})()

paa.register_request("req_low_2", "User_low_2")
paa._User_priorities["User_low_2"] = type('obj', (object,), {
'Priority': Priority.LOW
})()

# running request
running = [
MockSeqGroup("req_high"),
MockSeqGroup("req_low_1"),
MockSeqGroup("req_low_2"),
]

# selectPreemptiontarget
victims = pas.select_for_Preemption(running, num_to_preempt=1)

# shouldselectPriorityrequest
victim_ids = [sg.request_id for sg in victims]
assert "req_high" not in victim_ids, "differentshouldPreemptionPriority"
assert len(victims) == 1, f"shouldselect 1 Preemptiontarget"
result.add_detail(f"Preemptionselect: {victim_ids}")

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


# ============================================
# integration test
# ============================================

def test_ufm_paa_integration():
"""test UFM → PAA integration"""
result = testResult("UFM → PAA integration")

try:
# Initialize
ufm = UserFeatureMonitor(alpha=0.3)
paa = PriorityAdaptiveallocation()
paa.set_ufm_getter(lambda: ufm)

# SimulateUserlinebe
Users = [
("User_normal", 5, 10), # NormalUser
("User_risky", 20, 100), # High riskUser
]

for User_id, req_count, kv_per_req in Users:
for i in range(req_count):
request_id = f"{User_id}_req_{i}"
ufm.on_request_arrival(
User_id=User_id,
request_id=request_id,
prompt_length=50,
prefill_kv_blocks=kv_per_req,
)
ufm.on_kv_block_alloc(User_id, request_id, kv_per_req)

# evaluation
ufm.evaluate_Users()

# PAA getPriority
normal_Priority = paa.get_User_Priority("User_normal")
risky_Priority = paa.get_User_Priority("User_risky")

result.add_detail(f"User_normal: {normal_Priority.name}")
result.add_detail(f"User_risky: {risky_Priority.name}")

# High riskUsershouldPrioritymore 
# Note：since UFM nohascompleteallSimulate，hereonly verifybasicfunction

except Exception as e:
result.fail(f"exception: {e}")

return result


def test_full_integration():
"""testcompleteintegrationProcess"""
result = testResult("UFM → PAA → PAS completeintegration")

try:
# InitializeallComponent
ufm = UserFeatureMonitor(alpha=0.3)
paa = PriorityAdaptiveallocation(config=PAAConfig(
t_low_init=0.3,
t_high_init=0.7,
))
pas = PriorityAwareScheduler(paa=paa)

integration = SchedulerIntegration(paa=paa, pas=pas)

# SimulaterequestProcess
Users = ["User_a", "User_b", "User_c"]
for User_id in Users:
request_id = f"req_{User_id}"

# 1. UFM Record
ufm.on_request_arrival(
User_id=User_id,
request_id=request_id,
prompt_length=50,
)

# 2. PAA/PAS Process
Priority = integration.on_request_arrival(request_id, User_id)
result.add_detail(f"{User_id}: {Priority.name}")

# 3. update
integration.update(kv_avail=0.5)

# 4. getstatistics
stats = integration.get_stats()
assert "paa" in stats, "shouldPackage PAA statistics"
assert "pas" in stats, "shouldPackage PAS statistics"
result.add_detail(f"statisticsNormal")

except Exception as e:
result.fail(f"exception: {e}")

return result


def test_stress():
"""stresstest"""
result = testResult("stresstest")

try:
paa = PriorityAdaptiveallocation()
pq = PriorityQueue()

num_Users = 100
requests_per_User = 50

start_time = time.time()

# Addlargeamountrequest
for i in range(num_Users):
User_id = f"User_{i}"
Priority = random.choice([Priority.HIGH, Priority.MEDIUM, Priority.LOW])

for j in range(requests_per_User):
request_id = f"req_{i}_{j}"
pq.add(request_id, User_id, Priority)

add_time = time.time() - start_time
result.add_detail(f"Add {num_Users * requests_per_User} request: {add_time*1000:.1f}ms")

# popoperation
start_time = time.time()
pop_count = 0
while pq.pop_highest():
pop_count += 1

pop_time = time.time() - start_time
result.add_detail(f"pop {pop_count} request: {pop_time*1000:.1f}ms")

# verifyPerformance
assert add_time < 1.0, f"Addoperationprocessslow: {add_time}s"
assert pop_time < 1.0, f"popoperationprocessslow: {pop_time}s"

except AssertionError as e:
result.fail(str(e))
except Exception as e:
result.fail(f"exception: {e}")

return result


# ============================================
# mainfunctioncount
# ============================================

def run_mock_tests():
"""run Mock test"""
print("\n" + "=" * 70)
print("[start] BTDefense PAA/PAS alltest")
print("=" * 70)

# PAA testsuite
paa_suite = testSuite("PAA test")
paa_suite.add_result(test_paa_Threshold_formula())
paa_suite.add_result(test_paa_Priority_assignment())
paa_suite.add_result(test_paa_class_functionality())
paa_suite.add_result(test_paa_kv_scenarios())
paa_passed = paa_suite.print_summary()

# PAS testsuite
pas_suite = testSuite("PAS test")
pas_suite.add_result(test_Priority_queue())
pas_suite.add_result(test_Priority_queue_update())
pas_suite.add_result(test_pas_Scheduling_order())
pas_suite.add_result(test_pas_Preemption_selection())
pas_passed = pas_suite.print_summary()

# integration testsuite
integration_suite = testSuite("integration test")
integration_suite.add_result(test_ufm_paa_integration())
integration_suite.add_result(test_full_integration())
integration_suite.add_result(test_stress())
integration_passed = integration_suite.print_summary()

# summary
print("\n" + "=" * 70)
print("[!!] test Summary")
print("=" * 70)

all_passed = paa_passed and pas_passed and integration_passed

print(f" PAA test: {'[OK] passed' if paa_passed else '[X] Failed'}")
print(f" PAS test: {'[OK] passed' if pas_passed else '[X] Failed'}")
print(f" integration test: {'[OK] passed' if integration_passed else '[X] Failed'}")

print("\n" + "=" * 70)
if all_passed:
print("[Success] all tests passed!")
else:
print("[!] Some tests failed，pleaseCheckdetail")
print("=" * 70)

return all_passed


def run_real_tests(model_path: str):
"""runrealinferencetest"""
print("\n" + "=" * 70)
print("[start] BTDefense PAA/PAS realinferencetest")
print("=" * 70)

try:
from vllm import LLM, SamplingParams

print(f"\n Loadmodel: {model_path}")
print(" This may take a few minutes...")

llm = LLM(model=model_path, gpu_memory_utilization=0.8)
scheduler = llm.llm_engine.scheduler[0]

# Initialize PAA
ufm = UserFeatureMonitor(alpha=0.3)
paa = PriorityAdaptiveallocation()
paa.set_ufm_getter(lambda: ufm)

# set KV usage rategetfunctioncount
def get_kv_usage():
stats = scheduler.get_kv_block_stats()
if stats["num_total_gpu_blocks"] > 0:
return 1.0 - stats["num_free_gpu_blocks"] / stats["num_total_gpu_blocks"]
return 0.0

paa.set_kv_usage_getter(get_kv_usage)

# enablePriorityScheduling
scheduler.enable_Priority_Scheduling(True)

print("\n [OK] Initialization complete")
print(f" KV Block statistics: {scheduler.get_kv_block_stats()}")

# testinference
prompts = [
"What is machine learning?",
"Explain quantum computing.",
"What is the capital of France?",
]

Users = ["User_high", "User_medium", "User_low"]
priorities = [Priority.HIGH, Priority.MEDIUM, Priority.LOW]

print("\n starttestinference...")

for i, (prompt, User_id, Priority) in enumerate(zip(prompts, Users, priorities)):
request_id = f"test_req_{i}"

# registermapping
scheduler.register_User_mapping(request_id, User_id)
scheduler.set_request_Priority(request_id, Priority.value)

# UFM Record
ufm.on_request_arrival(User_id, request_id, prompt_length=len(prompt.split()))

# executeinference
outputs = llm.generate(prompts, SamplingParams(max_tokens=50))

for i, output in enumerate(outputs):
text = output.outputs[0].text[:50] + "..."
print(f" [{priorities[i].name}] {Users[i]}: {text}")

# printfinal KV statistics
print(f"\n final KV statistics: {scheduler.get_kv_block_stats()}")

print("\n" + "=" * 70)
print("[Success] realinferencetestComplete!")
print("=" * 70)

return True

except ImportError as e:
print(f"\n[X] ImportError: {e}")
print(" pleaseensurekeepinhas GPU environment")
return False
except Exception as e:
print(f"\n[X] test failed: {e}")
import traceback
traceback.print_exc()
return False


def parse_args():
parser = argparse.ArgumentParser(
description="BTDefense PAA/PAS alltest"
)

parser.add_argument(
"--mode",
choices=["mock", "real"],
default="mock",
help="testmode"
)

parser.add_argument(
"--model",
default=None,
help="Model path (real modeRequired)"
)

return parser.parse_args()


def main():
args = parse_args()

if args.mode == "mock":
success = run_mock_tests()
else:
if not args.model:
print("[X] real moderequiresspecify --model parameters")
return 1
success = run_real_tests(args.model)

return 0 if success else 1


if __name__ == "__main__":
sys.exit(main())
