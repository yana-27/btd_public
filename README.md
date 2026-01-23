# BTDefense

**A Priority-Aware Adaptive Strategy Against the KV Block Overflow Attack in vLLM**

## Overview

vLLM is an advanced Large Language Model (LLM) service system that leverages paged memory management principles to achieve efficient allocation and flexible sharing of KV caches. While this design significantly reduces memory usage and enhances inference efficiency, the limited GPU memory and block space can trigger preemption and eviction mechanisms under high concurrent request loads. Attackers can exploit this vulnerability by launching **KV Block Overflow Attacks** — sending massive spurious requests to persistently occupy memory resources, causing legitimate user requests to fail and severely degrading system performance.

**BTDefense** is a priority-aware adaptive defense strategy designed to counter such attacks. It dynamically analyzes request behavior to prioritize the protection of high-value Key-Value (KV) cache blocks, effectively defending against malicious attacks while reducing the risk of resource misuse.

## Key Features

- **Priority-Aware Protection**: Dynamically identifies and protects high-value KV cache blocks
- **Adaptive Defense**: Real-time analysis of request behavior patterns to detect malicious activities
- **Resource Optimization**: Improves resource utilization while maintaining inference performance
- **Priority Scheduling**: Intelligent request scheduling based on priority to ensure resource allocation
- **Seamless Integration**: Built upon the vLLM framework with minimal modifications

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-hf")
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

prompts = ["Hello, my name is"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(output.outputs[0].text)
```

## Requirements

- Python >= 3.8
- PyTorch >= 2.4.0
- CUDA 11.8+ (for GPU acceleration)

