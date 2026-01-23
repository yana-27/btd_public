"""
Multi-user Concurrent Request Simulator

Features:
1. Simulate multiple users sending requests to vLLM service at different frequencies
2. Support multiple frequency configuration modes (fixed, random, tiered, linear)
3. Collect request statistics data
4. Support custom prompts or use built-in test prompts

Usage:
1. Start vLLM service:
   python -m vllm.entrypoints.openai.api_server --model <model_path> --port 8000

2. Run simulation:
   python multi_user_simulation.py
"""

import json
import random
import asyncio
import aiohttp
import time
import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# ============================================
# Configuration Parameters
# ============================================

@dataclass
class SimulationConfig:
    """Simulation configuration"""
    # API configuration
    api_url: str = "http://localhost:8000/v1/completions"
    model_name: str = "meta-llama/Llama-2-7b-hf"
    
    # User configuration
    num_users: int = 5
    
    # Request configuration
    max_tokens: int = 128
    temperature: float = 0.7
    
    # Runtime configuration
    duration: float = 60.0  # Runtime duration (seconds), 0 means infinite
    warmup_time: float = 5.0  # Warmup time (seconds)
    
    # Prompt configuration
    prompt_length_type: str = "short"  # "short" or "long"
    short_max_words: int = 80
    long_min_words: int = 500
    long_max_words: int = 1000


# ============================================
# User Frequency Configuration
# ============================================

# Method 1: Configure frequency for each user individually
# Format: {user_id: request_interval(seconds)}
USER_RATE_CONFIG: Dict[int, float] = {
    0: 5,     # user0: send request every 5 seconds (high-frequency user)
    1: 10,    # user1: send request every 10 seconds
    2: 15,    # user2: send request every 15 seconds
    3: 20,    # user3: send request every 20 seconds
    4: 30,    # user4: send request every 30 seconds (low-frequency user)
}

# Default request interval (seconds)
DEFAULT_RATE = 18

# Whether to enable custom user frequency configuration
USE_CUSTOM_RATE = True


def get_user_rate(user_id: int) -> float:
    """
    Get request frequency for specified user
    
    Args:
        user_id: User ID
        
    Returns:
        Request interval (seconds)
    """
    if USE_CUSTOM_RATE and user_id in USER_RATE_CONFIG:
        base_rate = USER_RATE_CONFIG[user_id]
    else:
        base_rate = DEFAULT_RATE
    
    # Add small random jitter (0~0.5 seconds) to avoid perfectly synchronized requests
    return base_rate + random.uniform(0, 0.5)


# ============================================
# Frequency Generation Functions
# ============================================

def generate_random_rates(num_users: int, min_rate: float = 5, max_rate: float = 30) -> Dict[int, float]:
    """
    Generate random request frequency for each user
    
    Args:
        num_users: Number of users
        min_rate: Minimum request interval (seconds)
        max_rate: Maximum request interval (seconds)
    
    Returns:
        User frequency configuration dictionary
    """
    return {i: random.uniform(min_rate, max_rate) for i in range(num_users)}


def generate_tiered_rates(num_users: int, tiers: List[Tuple[float, float]] = None) -> Dict[int, float]:
    """
    Assign user frequency by tiers (simulate different user levels)
    
    Args:
        num_users: Number of users
        tiers: Tier configuration list, format [(ratio, frequency), ...]
               e.g., [(0.2, 5), (0.3, 15), (0.5, 30)] means:
               - 20% users: 5 sec/request (high-frequency)
               - 30% users: 15 sec/request (medium-frequency)
               - 50% users: 30 sec/request (low-frequency)
    
    Returns:
        User frequency configuration dictionary
    """
    if tiers is None:
        tiers = [
            (0.2, 5),   # 20% high-frequency users
            (0.3, 15),  # 30% medium-frequency users
            (0.5, 30),  # 50% low-frequency users
        ]
    
    rates = {}
    user_idx = 0
    
    for ratio, rate in tiers:
        count = int(num_users * ratio)
        for _ in range(count):
            if user_idx < num_users:
                rates[user_idx] = rate
                user_idx += 1
    
    # Handle remaining users
    while user_idx < num_users:
        rates[user_idx] = tiers[-1][1]
        user_idx += 1
    
    return rates


def generate_linear_rates(num_users: int, start_rate: float = 5, end_rate: float = 30) -> Dict[int, float]:
    """
    Assign user frequency with linear increment
    
    Args:
        num_users: Number of users
        start_rate: Starting request interval (seconds)
        end_rate: Ending request interval (seconds)
    
    Returns:
        User frequency configuration dictionary
    """
    if num_users == 1:
        return {0: start_rate}
    
    step = (end_rate - start_rate) / (num_users - 1)
    return {i: start_rate + i * step for i in range(num_users)}


# ============================================
# Built-in Test Prompts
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
    "What are the main principles of object-oriented programming?",
    "Describe the history of artificial intelligence.",
    "What is the significance of the Turing test?",
    "Explain the concept of natural language processing.",
    "What are the ethical considerations in AI development?",
    "Describe the process of neural network training.",
    "What is transfer learning in machine learning?",
    "Explain the concept of attention mechanism in transformers.",
    "What are the applications of computer vision?",
    "Describe the challenges in autonomous vehicle development.",
    "What is the role of GPUs in deep learning?",
    "Explain the concept of backpropagation.",
    "What are convolutional neural networks used for?",
    "Describe the architecture of a transformer model.",
    "What is the difference between supervised and unsupervised learning?",
    "Explain the concept of overfitting in machine learning.",
    "What are recurrent neural networks?",
    "Describe the concept of word embeddings.",
    "What is reinforcement learning?",
    "Explain the concept of generative adversarial networks.",
]

# Long prompts list (for KV cache stress testing)
LONG_PROMPTS = [
    """Please provide a comprehensive analysis of the following topic: The impact of artificial intelligence on modern healthcare systems. Consider the following aspects in your response:

1. Diagnostic Applications: How AI is being used to improve disease detection and diagnosis, including image recognition for radiology, pathology, and dermatology. Discuss the accuracy rates compared to human doctors and the potential for early detection of diseases like cancer.

2. Treatment Planning: Explain how machine learning algorithms help in creating personalized treatment plans based on patient data, genetic information, and historical outcomes. Include examples from oncology and chronic disease management.

3. Drug Discovery: Describe how AI accelerates the drug development process, from target identification to clinical trials. Mention specific examples of AI-discovered drugs that have entered clinical trials.

4. Administrative Efficiency: Discuss how natural language processing and automation reduce paperwork, improve scheduling, and streamline insurance claims processing.

5. Ethical Considerations: Address concerns about data privacy, algorithmic bias, and the potential displacement of healthcare workers.

Please provide specific examples and statistics where possible.""",

    """Write a detailed technical explanation of how large language models work, covering the following topics:

1. Architecture: Explain the transformer architecture, including self-attention mechanisms, positional encoding, and the role of encoder-decoder structures versus decoder-only models.

2. Training Process: Describe pre-training objectives like masked language modeling and causal language modeling. Explain the concept of next-token prediction and how models learn from vast amounts of text data.

3. Scaling Laws: Discuss the relationship between model size, dataset size, and computational resources. Explain why larger models tend to perform better and the concept of emergent abilities.

4. Fine-tuning Techniques: Cover supervised fine-tuning, reinforcement learning from human feedback (RLHF), and direct preference optimization (DPO).

5. Inference Optimization: Explain techniques like KV caching, speculative decoding, continuous batching, and quantization methods for efficient deployment.

6. Limitations and Challenges: Address issues like hallucination, context length limitations, and the difficulty of maintaining factual accuracy.

Provide mathematical formulations where appropriate and explain the intuition behind key concepts.""",

    """Analyze the global climate change crisis from multiple perspectives, providing a comprehensive overview that includes:

1. Scientific Evidence: Present the key findings from the IPCC reports, including temperature rise projections, sea level changes, and extreme weather event frequencies. Explain the greenhouse effect and the role of various gases like CO2, methane, and nitrous oxide.

2. Economic Impacts: Discuss the projected costs of climate change on various sectors including agriculture, insurance, real estate, and tourism. Compare the costs of mitigation versus adaptation strategies.

3. Technological Solutions: Explain current and emerging technologies for carbon capture, renewable energy (solar, wind, nuclear, hydrogen), energy storage, and grid modernization. Discuss the feasibility and scalability of each approach.

4. Policy Approaches: Compare different policy mechanisms like carbon taxes, cap-and-trade systems, and regulations. Analyze the effectiveness of international agreements like the Paris Accord.

5. Social and Political Challenges: Address issues of climate justice, the transition for fossil fuel workers, and the political polarization around climate policy.

6. Individual and Corporate Actions: Discuss the role of consumer choices, corporate sustainability initiatives, and ESG investing in addressing climate change.

Provide specific data, case studies, and projections to support your analysis.""",

    """Provide an in-depth explanation of modern cryptography and cybersecurity, covering the following areas:

1. Symmetric Encryption: Explain algorithms like AES, including block cipher modes of operation (ECB, CBC, GCM). Discuss key sizes, security margins, and performance characteristics.

2. Asymmetric Encryption: Cover RSA and elliptic curve cryptography (ECC). Explain the mathematical foundations including modular arithmetic, discrete logarithm problem, and elliptic curve operations.

3. Hash Functions: Describe SHA-256 and other cryptographic hash functions. Explain properties like collision resistance, preimage resistance, and their applications in digital signatures and password storage.

4. Public Key Infrastructure: Explain certificate authorities, certificate chains, and the challenges of managing trust at scale. Discuss issues like certificate revocation and the role of HTTPS.

5. Post-Quantum Cryptography: Address the threat that quantum computers pose to current cryptographic systems and explain lattice-based cryptography and other quantum-resistant approaches.

6. Common Attack Vectors: Discuss side-channel attacks, social engineering, zero-day vulnerabilities, and supply chain attacks. Provide real-world examples of major security breaches.

Include mathematical formulas and practical implementation considerations where appropriate.""",

    """Write a comprehensive guide to building scalable distributed systems, addressing the following topics:

1. Distributed System Fundamentals: Explain the CAP theorem, ACID vs BASE properties, and the challenges of network partitions. Discuss consensus algorithms like Raft and Paxos.

2. Data Partitioning: Cover horizontal and vertical partitioning strategies, consistent hashing, and techniques for handling hot spots and rebalancing.

3. Replication Strategies: Explain single-leader, multi-leader, and leaderless replication. Discuss consistency models including strong consistency, eventual consistency, and causal consistency.

4. Caching Layers: Describe cache invalidation strategies, cache coherence protocols, and the design of distributed caches like Redis Cluster and Memcached.

5. Message Queues and Event Streaming: Compare different messaging patterns and systems like Kafka, RabbitMQ, and AWS SQS. Discuss event sourcing and CQRS patterns.

6. Monitoring and Observability: Cover distributed tracing, metrics collection, log aggregation, and alerting strategies for complex distributed systems.

7. Failure Handling: Discuss circuit breakers, retry strategies, idempotency, and chaos engineering practices.

Provide architectural diagrams in text form and real-world case studies from companies like Google, Amazon, and Netflix.""",
]


def load_prompts(file_path: Optional[str] = None, use_long_prompts: bool = False) -> List[str]:
    """
    Load prompts, use built-in prompts if file doesn't exist
    
    Args:
        file_path: Dataset file path (JSONL format)
        use_long_prompts: Whether to use built-in long prompts (for KV cache stress testing)
        
    Returns:
        List of prompts
    """
    if file_path and os.path.exists(file_path):
        data = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "question" in obj:
                        data.append(obj["question"])
                    elif "prompt" in obj:
                        data.append(obj["prompt"])
                    elif "text" in obj:
                        data.append(obj["text"])
            if data:
                print(f"[OK] Loaded {len(data)} prompts from {file_path}")
                return data
        except Exception as e:
            print(f"[!] Failed to load dataset: {e}")
    
    # Choose short or long prompts based on parameter
    if use_long_prompts:
        print(f"[OK] Using built-in long prompts ({len(LONG_PROMPTS)}) - for KV cache stress testing")
        return LONG_PROMPTS
    else:
        print(f"[OK] Using built-in test prompts ({len(BUILTIN_PROMPTS)})")
        return BUILTIN_PROMPTS


def build_prompt(prompts: List[str], length_type: str = "short", 
                 short_max: int = 80, long_min: int = 500, long_max: int = 1000) -> str:
    """
    Build prompt based on length type
    
    Args:
        prompts: List of prompts
        length_type: "short" or "long"
        short_max: Maximum words for short prompt
        long_min: Minimum words for long prompt
        long_max: Maximum words for long prompt
    
    Returns:
        Built prompt
    """
    prompt = random.choice(prompts)
    words = prompt.split()
    
    if length_type == "short":
        if len(words) > short_max:
            return " ".join(words[:short_max])
        return prompt
    elif length_type == "long":
        all_words = words[:]
        while len(all_words) < long_min:
            q = random.choice(prompts)
            all_words.extend(q.split())
        return " ".join(all_words[:long_max])
    else:
        return prompt


# ============================================
# Statistics Collector
# ============================================

@dataclass
class UserStats:
    """User statistics"""
    user_id: int
    request_count: int = 0
    success_count: int = 0
    error_count: int = 0
    total_latency: float = 0.0
    min_latency: float = float('inf')
    max_latency: float = 0.0
    request_times: List[float] = field(default_factory=list)
    
    @property
    def avg_latency(self) -> float:
        return self.total_latency / self.success_count if self.success_count > 0 else 0.0
    
    @property
    def requests_per_second(self) -> float:
        if len(self.request_times) < 2:
            return 0.0
        duration = self.request_times[-1] - self.request_times[0]
        return self.request_count / duration if duration > 0 else 0.0


class StatsCollector:
    """Statistics collector"""
    
    def __init__(self):
        self.user_stats: Dict[int, UserStats] = {}
        self.start_time: float = 0.0
        self.end_time: float = 0.0
    
    def get_or_create_user(self, user_id: int) -> UserStats:
        if user_id not in self.user_stats:
            self.user_stats[user_id] = UserStats(user_id=user_id)
        return self.user_stats[user_id]
    
    def record_request(self, user_id: int, latency: float, success: bool):
        stats = self.get_or_create_user(user_id)
        stats.request_count += 1
        stats.request_times.append(time.time())
        
        if success:
            stats.success_count += 1
            stats.total_latency += latency
            stats.min_latency = min(stats.min_latency, latency)
            stats.max_latency = max(stats.max_latency, latency)
        else:
            stats.error_count += 1
    
    def print_summary(self):
        """Print statistics summary"""
        print("\n" + "=" * 70)
        print("[!!] Simulation Statistics Summary")
        print("=" * 70)
        
        total_requests = sum(s.request_count for s in self.user_stats.values())
        total_success = sum(s.success_count for s in self.user_stats.values())
        total_errors = sum(s.error_count for s in self.user_stats.values())
        duration = self.end_time - self.start_time
        
        print(f"\nOverall Statistics:")
        print(f"  Runtime: {duration:.2f} seconds")
        print(f"  Total requests: {total_requests}")
        print(f"  Successful requests: {total_success}")
        print(f"  Failed requests: {total_errors}")
        print(f"  Total QPS: {total_requests / duration:.2f}" if duration > 0 else "  Total QPS: N/A")
        
        print(f"\nUser Detailed Statistics:")
        print("-" * 70)
        print(f"{'User ID':<10} {'Requests':<10} {'Success':<10} {'Failed':<10} {'Avg Latency':<15} {'QPS':<10}")
        print("-" * 70)
        
        for user_id in sorted(self.user_stats.keys()):
            stats = self.user_stats[user_id]
            print(f"{stats.user_id:<10} {stats.request_count:<10} {stats.success_count:<10} "
                  f"{stats.error_count:<10} {stats.avg_latency*1000:.2f}ms{'':<7} "
                  f"{stats.requests_per_second:.3f}")
        
        print("=" * 70)


# ============================================
# User Simulator
# ============================================

async def simulate_user(
    session: aiohttp.ClientSession,
    user_id: int,
    request_rate: float,
    config: SimulationConfig,
    prompts: List[str],
    stats: StatsCollector,
    stop_event: asyncio.Event,
    start_delay: float,
):
    """
    Simulate single user request behavior
    
    Args:
        session: HTTP session
        user_id: User ID
        request_rate: Request interval (seconds)
        config: Configuration
        prompts: List of prompts
        stats: Statistics collector
        stop_event: Stop event
        start_delay: Start delay
    """
    await asyncio.sleep(start_delay)
    
    while not stop_event.is_set():
        # Build prompt
        prompt = build_prompt(
            prompts, 
            config.prompt_length_type,
            config.short_max_words,
            config.long_min_words,
            config.long_max_words
        )
        
        # Prepare request data
        data = {
            "model": config.model_name,
            "prompt": prompt,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "user": f"user_{user_id}",
        }
        
        # Send request
        start_time = time.time()
        success = False
        
        try:
            async with session.post(config.api_url, json=data) as response:
                if response.status == 200:
                    await response.json()
                    success = True
                else:
                    print(f"User {user_id} - request failed: HTTP {response.status}")
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"User {user_id} - request error: {e}")
        
        latency = time.time() - start_time
        stats.record_request(user_id, latency, success)
        
        if success:
            print(f"User {user_id} - request complete, latency: {latency*1000:.2f}ms, "
                  f"total requests: {stats.user_stats[user_id].request_count}")
        
        # Wait for next request
        try:
            await asyncio.sleep(request_rate)
        except asyncio.CancelledError:
            break


async def run_simulation(
    config: SimulationConfig,
    user_rates: Optional[Dict[int, float]] = None,
    prompts_file: Optional[str] = None,
):
    """
    Run multi-user simulation
    
    Args:
        config: Configuration
        user_rates: User frequency configuration
        prompts_file: Prompts file path
    """
    # Load prompts (use long prompts if prompt_type is "stress")
    use_long = config.prompt_length_type == "stress"
    prompts = load_prompts(prompts_file, use_long_prompts=use_long)
    
    # Initialize statistics
    stats = StatsCollector()
    stats.start_time = time.time()
    
    stop_event = asyncio.Event()
    
    # Print configuration
    print("\n" + "=" * 70)
    print("[Start] Multi-user Concurrent Request Simulation")
    print("=" * 70)
    print(f"  API URL: {config.api_url}")
    print(f"  Model: {config.model_name}")
    print(f"  User count: {config.num_users}")
    print(f"  Runtime: {config.duration}s" if config.duration > 0 else "  Runtime: Infinite")
    print(f"  Warmup time: {config.warmup_time}s")
    print(f"  Prompt type: {config.prompt_length_type}")
    print(f"  Prompt count: {len(prompts)}")
    
    print("\nUser request frequency configuration:")
    print("-" * 40)
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        
        for user_id in range(config.num_users):
            # Get user frequency
            if user_rates and user_id in user_rates:
                rate = user_rates[user_id] + random.uniform(0, 0.5)
            else:
                rate = get_user_rate(user_id)
            
            # Calculate start delay
            start_delay = config.warmup_time / config.num_users * user_id
            
            print(f"  User {user_id}: request interval = {rate:.2f}s, start delay = {start_delay:.1f}s")
            
            task = asyncio.create_task(
                simulate_user(
                    session, user_id, rate, config, prompts, stats, stop_event, start_delay
                )
            )
            tasks.append(task)
        
        print("=" * 70)
        print("\nStarting simulation...\n")
        
        try:
            if config.duration > 0:
                # Limited duration run
                await asyncio.sleep(config.duration)
                stop_event.set()
            else:
                # Infinite run, wait for Ctrl+C
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            stop_event.set()
        
        # Wait for all tasks to complete
        for task in tasks:
            task.cancel()
        
        await asyncio.gather(*tasks, return_exceptions=True)
    
    stats.end_time = time.time()
    stats.print_summary()


# ============================================
# Command Line Interface
# ============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-user Concurrent Request Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default configuration
  python multi_user_simulation.py

  # Specify API URL and model
  python multi_user_simulation.py --api-url http://localhost:8000/v1/completions --model llama2

  # Specify user count and runtime
  python multi_user_simulation.py --num-users 10 --duration 120

  # Use random frequency mode
  python multi_user_simulation.py --rate-mode random --min-rate 5 --max-rate 30

  # Use tiered frequency mode
  python multi_user_simulation.py --rate-mode tiered

  # Use custom prompts file
  python multi_user_simulation.py --prompts-file /path/to/prompts.jsonl
        """
    )
    
    # API configuration
    parser.add_argument("--api-url", default="http://localhost:8000/v1/completions",
                        help="vLLM API URL")
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf",
                        help="Model name")
    
    # User configuration
    parser.add_argument("--num-users", type=int, default=5,
                        help="Number of simulated users")
    
    # Frequency configuration
    parser.add_argument("--rate-mode", choices=["default", "random", "tiered", "linear"],
                        default="default", help="Frequency configuration mode")
    parser.add_argument("--min-rate", type=float, default=5,
                        help="Minimum request interval (seconds)")
    parser.add_argument("--max-rate", type=float, default=30,
                        help="Maximum request interval (seconds)")
    
    # Runtime configuration
    parser.add_argument("--duration", type=float, default=60,
                        help="Runtime duration (seconds), 0 means infinite")
    parser.add_argument("--warmup", type=float, default=5,
                        help="Warmup time (seconds)")
    
    # Request configuration
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--prompt-type", choices=["short", "long", "stress"],
                        default="short", 
                        help="Prompt length type: short, long, stress (uses extra-long prompts)")
    
    # Data configuration
    parser.add_argument("--prompts-file", default=None,
                        help="Prompts file path (JSONL format)")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Create configuration
    config = SimulationConfig(
        api_url=args.api_url,
        model_name=args.model,
        num_users=args.num_users,
        duration=args.duration,
        warmup_time=args.warmup,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        prompt_length_type=args.prompt_type,
    )
    
    # Generate user frequency configuration
    user_rates = None
    if args.rate_mode == "random":
        user_rates = generate_random_rates(args.num_users, args.min_rate, args.max_rate)
    elif args.rate_mode == "tiered":
        user_rates = generate_tiered_rates(args.num_users)
    elif args.rate_mode == "linear":
        user_rates = generate_linear_rates(args.num_users, args.min_rate, args.max_rate)
    # "default" uses USER_RATE_CONFIG
    
    # Run simulation
    try:
        asyncio.run(run_simulation(config, user_rates, args.prompts_file))
    except KeyboardInterrupt:
        print("\n\n[!] Simulation interrupted by user")


if __name__ == "__main__":
    main()
