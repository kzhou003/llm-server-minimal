"""
Visual comparison of the three server architectures
"""

def print_architecture_comparison():
    print("=" * 80)
    print("LLM SERVER ARCHITECTURE COMPARISON")
    print("=" * 80)
    print()

    minimal = """
    MINIMAL SERVER
    ==============

    Request arrives
         ↓
    Tokenize prompt
         ↓
    Generate tokens (model.generate)
         ↓
    Decode output
         ↓
    Return response

    Characteristics:
    ✓ Simple, sequential processing
    ✓ Minimal code (~60 lines)
    ✓ Easy to understand
    ✗ No batching
    ✗ Poor GPU utilization (20-30%)
    ✗ High latency per request (2-5s)

    Best for: Learning, debugging, single requests
    """

    dynamic = """
    DYNAMIC BATCHING SERVER
    =======================

    Request 1 ┐
    Request 2 ├→ Queue → Wait up to 100ms or batch full
    Request 3 ┘
              ↓
         Tokenize all prompts together
              ↓
         Pad to same length
              ↓
         Generate tokens for batch
              ↓
         Decode all outputs
              ↓
         Return responses

    Characteristics:
    ✓ Batches requests within time window
    ✓ Medium complexity (~120 lines)
    ✓ Better GPU utilization (40-60%)
    ✓ Lower latency (1-3s per request)
    ✗ Padding waste (variable lengths)
    ✗ Fixed batch timeout (not adaptive)

    Config:
    batch_size = 8
    batch_timeout = 0.1s (100ms)

    Best for: Web services with bursty traffic
    """

    continuous = """
    CONTINUOUS BATCHING SERVER
    ===========================

    Request 1: Initialize Seq1 (tokenize "Once upon")
         ↓
    Request 2: Initialize Seq2 (tokenize "The meaning")
         ↓
    Request 3: Initialize Seq3 (tokenize "AI will")
         ↓
    Active sequences: [Seq1, Seq2, Seq3]
         ↓
         Step 1: Generate next token for each
         Seq1: "Once upon a" (1 token added)
         Seq2: "The meaning of" (1 token added)
         Seq3: "AI will transform" (1 token added)
         ↓
         Step 2: Generate next token for each
         Seq1: "Once upon a time" (1 token added)
         Seq2: "The meaning of life" (1 token added)
         Seq3: "AI will transform the..." (1 token added)
         ↓
         ... repeat until sequences finish ...
         ↓
         Remove finished sequences as they complete
         Continue with remaining sequences
         ↓
         Return responses as each sequence finishes

    Characteristics:
    ✓ Token-level scheduling
    ✓ Minimal padding waste
    ✓ Excellent GPU utilization (70-90%)
    ✓ Minimal latency (0.5-2s per request)
    ✓ Handles variable lengths efficiently
    ✓ Scales well with many concurrent requests
    ✗ More complex implementation (~180 lines)
    ✗ Higher memory usage during generation

    Config:
    max_batch_tokens = 8192
    max_batch_size = 32

    Best for: Production systems, high throughput
    """

    print(minimal)
    print()
    print(dynamic)
    print()
    print(continuous)
    print()

    # Performance comparison table
    print("=" * 80)
    print("PERFORMANCE COMPARISON TABLE")
    print("=" * 80)
    print()

    comparison_table = """
    Metric                  │ Minimal      │ Dynamic      │ Continuous
    ────────────────────────┼──────────────┼──────────────┼──────────────
    Complexity              │ Very Low     │ Medium       │ High
    Implementation Lines    │ ~60          │ ~120         │ ~180
    GPU Utilization         │ 20-30%       │ 40-60%       │ 70-90%
    Latency per Request     │ 2-5s         │ 1-3s         │ 0.5-2s
    Throughput (req/sec)    │ 0.5-1        │ 2-4          │ 3-6
    Padding Waste           │ Medium       │ High         │ Low
    Memory Peak             │ Low          │ Medium       │ Medium
    Tuning Parameters       │ 0            │ 2            │ 2
    Production Ready        │ No           │ Partial      │ Yes
    ────────────────────────┼──────────────┼──────────────┼──────────────
    Best Use Case           │ Learning     │ Web services │ Production
    """

    print(comparison_table)
    print()

    # Efficiency comparison
    print("=" * 80)
    print("REQUEST HANDLING EFFICIENCY")
    print("=" * 80)
    print()

    efficiency = """
    Scenario: 3 concurrent requests, each needs 50 tokens

    MINIMAL SERVER:
    ──────────────
    Request 1: Tokenize (50ms) + Generate 50 tokens (2000ms) = 2050ms
    Request 2: Wait (2050ms) + Tokenize (50ms) + Generate (2000ms) = 4100ms
    Request 3: Wait (4100ms) + Tokenize (50ms) + Generate (2000ms) = 6150ms

    Total time to complete all: 6150ms
    GPU utilization: Sequential, wasted idle time between requests


    DYNAMIC BATCHING:
    ────────────────
    Request 1-3 arrive, wait up to 100ms for batch
    Batch processing:
      - Tokenize all (100ms)
      - Generate 50 tokens × 3 (2000ms)
      - Decode all (50ms)

    Total time to complete all: 2150ms (100ms wait + batch time)
    GPU utilization: Good, all 3 requests processed in parallel


    CONTINUOUS BATCHING:
    ───────────────────
    Request 1 arrives: Tokenize (50ms)
      Step 1: Generate token for Seq1 (66ms)
    Request 2 arrives: Tokenize (50ms), add to active sequences
      Step 2: Generate token for Seq1,2 (66ms)
    Request 3 arrives: Tokenize (50ms), add to active sequences
      Step 3: Generate token for Seq1,2,3 (67ms)
      Step 4: Generate token for Seq1,2,3 (67ms)
      ... repeat 46 more steps ...
      Step 50: Generate token for remaining sequences (17ms)

    Total time to complete all: ~3350ms (50 generation steps)
    GPU utilization: Excellent, minimal idle time, overlapping requests
    """

    print(efficiency)
    print()

def print_when_to_use():
    print("=" * 80)
    print("WHEN TO USE EACH SERVER")
    print("=" * 80)
    print()

    guide = """
    MINIMAL SERVER
    ──────────────
    ✓ When you're learning about LLM inference
    ✓ For debugging and understanding request flow
    ✓ Single-request services
    ✓ Prototyping and experimentation
    ✓ Understanding baseline performance

    Example use cases:
      - Research/educational projects
      - Debugging inference issues
      - Testing model behavior
      - Single-client services


    DYNAMIC BATCHING SERVER
    ───────────────────────
    ✓ When requests arrive in bursts
    ✓ Web services with variable traffic
    ✓ When you need good-enough performance
    ✓ Learning about batching concepts
    ✓ Testing with multiple concurrent users

    Example use cases:
      - Web APIs with traffic bursts
      - Development and testing
      - Small to medium scale services
      - Load testing and benchmarking


    CONTINUOUS BATCHING SERVER
    ──────────────────────────
    ✓ Production systems with high throughput
    ✓ Services with many concurrent users
    ✓ When GPU cost is a concern
    ✓ When you need consistent low latency
    ✓ Services handling variable length requests

    Example use cases:
      - Production APIs
      - Cloud services (cost-optimized)
      - Real-time inference systems
      - High-traffic services
      - Multi-user applications
      - Any service handling 10+ concurrent requests
    """

    print(guide)
    print()

def print_customization_guide():
    print("=" * 80)
    print("CUSTOMIZATION GUIDE")
    print("=" * 80)
    print()

    customization = """
    1. CHANGING THE MODEL
    ────────────────────
    All servers use gpt2 by default. To use a different model:

    Edit the server file and change:
        model_name = "gpt2"

    To one of these:
        "gpt2-medium"           # Better quality, slower
        "distilgpt2"            # Faster, lower quality
        "facebook/opt-125m"     # Different architecture
        "mistralai/Mistral-7B"  # Better quality, larger
        "meta-llama/Llama-2-7b" # Larger LLM

    Note: Larger models need more GPU memory.


    2. ADJUSTING BATCH SETTINGS (Dynamic Batching)
    ──────────────────────────────────────────────
    In dynamic_batching_server.py, adjust:

    batch_size = 8          # Try: 4, 16, 32
    batch_timeout = 0.1     # Try: 0.05, 0.2, 0.5

    Trade-offs:
    - Larger batch_size → higher throughput, higher latency variance
    - Longer batch_timeout → better batches, higher latency


    3. ADJUSTING BATCH SETTINGS (Continuous Batching)
    ─────────────────────────────────────────────────
    In continuous_batching_server.py, adjust:

    max_batch_tokens = 8192    # Try: 4096, 16384
    max_batch_size = 32        # Try: 16, 64, 128

    Trade-offs:
    - Larger limits → better GPU utilization, more memory
    - Smaller limits → lower memory, less GPU utilization


    4. CHANGING GENERATION PARAMETERS
    ──────────────────────────────────
    In all servers, users can adjust via API:

    POST /generate
    {
        "prompt": "Hello world",
        "max_length": 100,              # Max new tokens (default: 100)
        "temperature": 0.7,             # Randomness (default: 0.7)
        "top_p": 0.95                   # Diversity (default: 0.95)
    }

    To add more parameters, modify the GenerationRequest class.
    """

    print(customization)
    print()

if __name__ == "__main__":
    print_architecture_comparison()
    print_when_to_use()
    print_customization_guide()

    print("=" * 80)
    print("For more details, see:")
    print("  - QUICKSTART.md for getting started")
    print("  - README.md for complete documentation")
    print("  - ARCHITECTURE.md for technical details")
    print("=" * 80)
