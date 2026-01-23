"""
UFM Server Integration Example

Shows how to integrate UFM in vLLM OpenAI API server, implementing user_id and request_id mapping.

Integration Steps:
1. Import UFM integration module in serving_completion.py
2. Call UFM callbacks at key request processing points
3. Query user_id <-> request_id mapping anytime

Note: This is an example file showing how to modify serving_completion.py
"""


# ============================================
# Method 1: Modify serving_completion.py
# ============================================

SERVING_COMPLETION_PATCH = '''
# Add import at the top of serving_completion.py:

from vllm.entrypoints.openai.ufm_integration import get_ufm_integration

# In create_completion method, add after request_id generation:

async def create_completion(
    self,
    request: CompletionRequest,
    raw_request: Request,
) -> Union[AsyncGenerator[str, None], CompletionResponse, ErrorResponse]:

    # ... original code ...
    
    model_name = self.served_model_names[0]
    request_id = f"cmpl-{random_uuid()}"
    created_time = int(time.time())
    
    # ============ Add UFM Integration ============
    ufm_integration = get_ufm_integration()
    
    # Get user_id (from request.user field)
    user_id = request.user if request.user else "anonymous"
    
    # Will get prompt_length later
    prompt_length = 0
    # ========================================
    
    # ... original code ...
    
    for i, prompt_inputs in enumerate(prompts):
        # Calculate prompt_length
        prompt_length = len(prompt_inputs["prompt_token_ids"])
        
        # ============ Register request to UFM ============
        ufm_integration.on_request_arrival(
            request_id=request_id,
            user_id=user_id,
            prompt_length=prompt_length,
            prefill_kv_blocks=prompt_length // 16 + 1,  # estimate
        )
        # ========================================
        
        # ... original generation code ...

# Add at request completion:

    # ... process response ...
    
    # ============ Mark request complete ============
    output_length = sum(len(c.text.split()) for c in response.choices)
    ufm_integration.on_request_complete(request_id, output_length)
    # ========================================
    
    return response
'''


# ============================================
# Method 2: Use Middleware (Recommended)
# ============================================

MIDDLEWARE_EXAMPLE = '''
# Add middleware in api_server.py:

from vllm.entrypoints.openai.ufm_integration import get_ufm_integration

@app.middleware("http")
async def ufm_middleware(request: Request, call_next):
    """UFM middleware, automatically tracks requests"""
    
    # Get UFM integration
    ufm = get_ufm_integration()
    
    # Record request start time
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Can record request completion here
    # But better to call in specific handlers
    
    return response
'''


# ============================================
# Method 3: Standalone Test (Recommended for verification)
# ============================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.entrypoints.openai.ufm_integration import (
    UFMIntegration,
    UserRequestMapper,
    get_ufm_integration,
)
from vllm.user_feature_monitor import init_global_monitor


def demo_user_request_mapping():
    """Demonstrate user_id <-> request_id mapping"""
    
    print("\n" + "=" * 60)
    print("[!!] User-Request Mapping Demo")
    print("=" * 60)
    
    # Initialize UFM
    ufm = init_global_monitor(alpha=0.3)
    
    # Get UFM integration
    integration = get_ufm_integration()
    
    # Simulate request scenario
    requests_data = [
        # (server request_id, client user_id, prompt_length)
        ("cmpl-abc123", "user_0", 256),
        ("cmpl-def456", "user_0", 512),
        ("cmpl-ghi789", "user_1", 128),
        ("cmpl-jkl012", "user_2", 1024),
        ("cmpl-mno345", "user_0", 384),
    ]
    
    print("\n[Refresh] Simulating request arrival...")
    print("-" * 60)
    
    for request_id, user_id, prompt_len in requests_data:
        # Request arrival
        info = integration.on_request_arrival(
            request_id=request_id,
            user_id=user_id,
            prompt_length=prompt_len,
            prefill_kv_blocks=prompt_len // 16 + 1,
        )
        print(f"  Request {request_id} -> user {user_id} (prompt={prompt_len})")
    
    # Query mapping
    print("\n[Summary] Query Mapping:")
    print("-" * 60)
    
    # 1. Get user_id by request_id
    test_request_id = "cmpl-def456"
    user = integration.get_user_by_request(test_request_id)
    print(f"  request_id={test_request_id} -> user_id={user}")
    
    # 2. Get all request_ids by user_id
    test_user_id = "user_0"
    requests = integration.get_requests_by_user(test_user_id)
    print(f"  user_id={test_user_id} -> requests={requests}")
    
    # 3. Get all mappings
    all_mappings = integration.get_all_mappings()
    print(f"\n[!!] All Mappings:")
    for uid, reqs in all_mappings.items():
        print(f"  {uid}: {reqs}")
    
    # 4. Get request details
    print(f"\n[Note] Request Details ({test_request_id}):")
    info = integration.get_request_info(test_request_id)
    if info:
        print(f"  request_id: {info.request_id}")
        print(f"  user_id: {info.user_id}")
        print(f"  prompt_length: {info.prompt_length}")
        print(f"  status: {info.status}")
        print(f"  prefill_kv_blocks: {info.prefill_kv_blocks}")
    
    # Simulate request completion
    print("\n[Refresh] Simulating request completion...")
    for request_id, user_id, _ in requests_data[:3]:
        integration.on_request_complete(request_id, output_length=100)
        print(f"  Request {request_id} completed")
    
    # Query again
    print("\n[Summary] Mapping after completion:")
    all_mappings = integration.get_all_mappings()
    for uid, reqs in all_mappings.items():
        print(f"  {uid}: {reqs} (active)")
    
    # UFM evaluation
    print("\n[!!] UFM Evaluation:")
    ufm.evaluate_users()
    for uid in ["user_0", "user_1", "user_2"]:
        score = ufm.get_user_score(uid)
        if score is not None:
            print(f"  {uid}: EWMA Score = {score:.4f}")


def demo_full_request_lifecycle():
    """Demonstrate complete request lifecycle"""
    
    print("\n" + "=" * 60)
    print("[Refresh] Complete Request Lifecycle Demo")
    print("=" * 60)
    
    import time
    
    ufm = init_global_monitor(alpha=0.3)
    integration = get_ufm_integration()
    
    # Simulate a complete request
    request_id = "cmpl-lifecycle-test"
    user_id = "user_test"
    
    print(f"\nRequest: {request_id}, User: {user_id}")
    print("-" * 60)
    
    # 1. Request arrival (Prefill starts)
    print("1. Request Arrival (Prefill starts)")
    integration.on_request_arrival(
        request_id=request_id,
        user_id=user_id,
        prompt_length=512,
        prefill_kv_blocks=32,
    )
    info = integration.get_request_info(request_id)
    print(f"    State: {info.status}")
    
    # 2. Prefill complete
    time.sleep(0.1)
    print("2. Prefill Complete")
    integration.on_prefill_complete(request_id, prefill_time=0.1, prefill_kv_blocks=32)
    info = integration.get_request_info(request_id)
    print(f"    State: {info.status}, prefill_time: {info.prefill_time:.3f}s")
    
    # 3. Decode: KV allocation
    print("3. Decode: KV Block Allocation")
    integration.on_kv_block_alloc(request_id, num_blocks=20)
    print(f"    Allocated 20 blocks")
    
    # 4. Decode: Generate tokens
    print("4. Decode: Generate Tokens")
    for i in range(5):
        integration.on_decode_step(request_id, output_tokens=10)
    print(f"    Generated 50 tokens")
    
    # 5. Request complete
    print("5. Request Complete")
    integration.on_kv_block_release(request_id, num_blocks=40)
    final_info = integration.on_request_complete(request_id, output_length=50)
    print(f"    State: {final_info.status}")
    print(f"    output_length: {final_info.output_length}")
    
    # Verify mapping
    print("\n[OK] Verify Mapping:")
    found_user = integration.get_user_by_request(request_id)
    print(f"    {request_id} -> {found_user}")
    
    # UFM evaluation
    print("\n[!!] UFM User Summary:")
    summary = ufm.get_user_summary(user_id)
    if summary:
        print(f"    Total requests: {summary['total_requests']}")
        print(f"    Prefill KV: {summary['prefill_kv_blocks']}")
        print(f"    Decode KV: {summary['decode_kv_allocated']}")
        print(f"    EWMA Score: {summary['ewma_score']:.4f}")


# ============================================
# How to Integrate in vLLM (Code Snippets)
# ============================================

def print_integration_guide():
    """Print integration guide"""
    
    print("\n" + "=" * 70)
    print("[Book] vLLM Server Integration Guide")
    print("=" * 70)
    
    print("""
[Wrench] Modify btdefense/vllm/entrypoints/openai/serving_completion.py:

1. Add import:
   ```python
   from vllm.entrypoints.openai.ufm_integration import get_ufm_integration
   ```

2. In create_completion method, add after request_id generation:
   ```python
   request_id = f"cmpl-{random_uuid()}"
   
   # Get UFM integration
   ufm = get_ufm_integration()
   
   # Get user_id (from request.user field)
   user_id = request.user or "anonymous"
   ```

3. In prompt processing loop, add request registration:
   ```python
   for i, prompt_inputs in enumerate(prompts):
       prompt_length = len(prompt_inputs["prompt_token_ids"])
       
       # Register request to UFM
       ufm.on_request_arrival(
           request_id=request_id,
           user_id=user_id,
           prompt_length=prompt_length,
           prefill_kv_blocks=prompt_length // 16 + 1,
       )
   ```

4. Before returning response, mark request complete:
   ```python
   # Request complete
   output_len = sum(len(c.text.split()) for c in response.choices)
   ufm.on_request_complete(request_id, output_len)
   
   return response
   ```

[Note] API Query Examples:

   ```python
   from vllm.entrypoints.openai.ufm_integration import get_ufm_integration
   
   ufm = get_ufm_integration()
   
   # Get user_id by request_id
   user_id = ufm.get_user_by_request("cmpl-abc123")
   
   # Get all request_ids by user_id
   requests = ufm.get_requests_by_user("user_0")
   
   # Get all mappings
   all_mappings = ufm.get_all_mappings()
   ```
""")


if __name__ == "__main__":
    print_integration_guide()
    demo_user_request_mapping()
    demo_full_request_lifecycle()
    
    print("\n" + "=" * 70)
    print("[OK] Demo Complete!")
    print("=" * 70)
