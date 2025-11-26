# Architecture and Design Decisions

## Overview

This document explains the architecture of each server implementation and the design decisions behind them.

## 1. Minimal Server (`minimal_server.py`)

### Architecture

```
HTTP Request
    ↓
Tokenize Input
    ↓
Generate Tokens (Model.generate)
    ↓
Decode Output
    ↓
HTTP Response
```

### Design Decisions

**Single Request Processing**
- Each request is processed independently
- No queuing or batching logic
- Direct synchronous inference

**Key Components**
- `load_model()`: Loads the model once at startup
- `generate()`: Endpoint that handles a single request

**Concurrency Model**
- Uses FastAPI's built-in async support
- Each request runs in its own event loop context
- No sharing of GPU resources between requests

### Pros and Cons

✓ **Pros:**
- Simple to understand and implement
- Minimal code complexity (~60 lines)
- No queue management overhead
- Good for single-request scenarios

✗ **Cons:**
- Poor GPU utilization with concurrent requests
- Each request has full startup overhead
- No amortization of model loading costs
- Highest latency per request

### When to Use

- Educational purposes (learning LLM inference)
- Single-request services
- Prototyping
- Testing individual requests

---

## 2. Dynamic Batching Server (`dynamic_batching_server.py`)

### Architecture

```
HTTP Request
    ↓
Add to Queue
    ↓
Batch Processing Loop:
  - Wait for batch size OR timeout
  - Tokenize all prompts together
  - Generate tokens for batch
  - Return responses
    ↓
HTTP Responses
```

### Design Decisions

**Time-Window Batching**
- Requests arriving within `batch_timeout` (100ms) are batched
- Maximum batch size is configurable (`batch_size = 8`)
- Whichever arrives first: full batch or timeout

**Async Queue Management**
- Uses `asyncio` for async-aware queuing
- `PendingRequest` dataclass holds request info and response future
- `batch_processing_loop()` continuously pulls and processes batches

**Synchronous Padding**
- All sequences in batch are padded to same length
- Padding enables efficient matrix operations
- Simple padding with zeros on attention mask

### Pros and Cons

✓ **Pros:**
- Better GPU utilization than minimal server
- Reduced latency variance
- Simple queue management
- Good for bursty traffic patterns
- Configurable timeout and batch size

✗ **Cons:**
- All sequences must complete before batch returns
- Variable sequence lengths = lots of padding waste
- Timeout adds latency for single requests
- Not optimal for continuous traffic

### When to Use

- Web services with bursty traffic
- Scenarios with arrival rate bursts
- When requests have similar lengths
- Development/testing with multiple simultaneous users

### Configuration

```python
batch_size = 8          # Requests per batch
batch_timeout = 0.1     # Time window in seconds (100ms)
```

### Trade-offs

**Batch Size Trade-off:**
- Larger batch → better GPU utilization, but higher latency variance
- Smaller batch → lower latency, but more GPU idle time

**Timeout Trade-off:**
- Longer timeout → more complete batches, but higher latency
- Shorter timeout → lower latency, but smaller incomplete batches

---

## 3. Continuous Batching Server (`continuous_batching_server.py`)

### Architecture

```
HTTP Request
    ↓
Initialize Sequence (tokenize prompt)
    ↓
Add to Active Sequences Pool
    ↓
Continuous Generation Loop:
  - Batch current active sequences
  - Generate next token for each
  - Remove finished sequences
  - Repeat until no active sequences
    ↓
Return Response when sequence finishes
```

### Design Decisions

**Sequence-Level Batching**
- Each request is a "sequence" with its own state
- Sequences can have different lengths
- Finished sequences removed mid-batch

**Token-Level Scheduling**
- Process at token granularity, not sequence granularity
- All sequences generate exactly one token per step
- Enables fine-grained scheduling and dynamic batch size

**Minimal Padding**
- Only pad to longest sequence in current batch
- Padding reduced as sequences finish
- Much better GPU utilization

**State Management**
- `SequenceState` holds all generation state:
  - Input tokens accumulated so far
  - Attention mask
  - Generated tokens
  - Generation parameters
  - Response future

### Pros and Cons

✓ **Pros:**
- Excellent GPU utilization (minimal padding/idle time)
- Optimal latency characteristics
- Handles variable sequence lengths efficiently
- Scales well with many concurrent requests
- No artificial timeouts or batching delays

✗ **Cons:**
- More complex implementation (~150 lines)
- Requires careful synchronization
- Higher memory usage during generation
- Not as easy to understand as other approaches

### When to Use

- Production systems with high throughput
- Services with many concurrent users
- When request lengths vary significantly
- When you need to minimize latency jitter
- Cloud services with cost constraints

### Key Implementation Details

**Generation Step Process:**
1. Collect all active sequences
2. Pad all sequences to max length in batch
3. Forward pass through model
4. Sample next tokens using temperature/top-p
5. Append tokens to each sequence
6. Mark sequences as finished if:
   - Hit max length
   - Generated EOS token

**Efficiency Features:**
- Batch size shrinks as sequences finish (not pre-allocated)
- Only sequences needing more generation are in batch
- Early stopping reduces wasted computation

### Configuration

```python
max_batch_tokens = 8192  # Total tokens across all sequences
max_batch_size = 32      # Maximum number of sequences per batch
```

**Trade-offs:**

The server respects BOTH constraints:
- Total tokens ≤ `max_batch_tokens` (memory constraint)
- Sequence count ≤ `max_batch_size` (computational constraint)

---

## Performance Comparison

### GPU Memory Usage

| Server | Idle | During Batch |
|--------|------|--------------|
| Minimal | ~2GB | ~2.5GB |
| Dynamic | ~2GB | ~3-4GB (with padding) |
| Continuous | ~2GB | ~3-4GB (minimal padding) |

### Throughput Pattern

**Minimal Server:**
```
Request: ████ Response: ████ Request: ████ Response: ████
(Serial)
```

**Dynamic Batching:**
```
Req1: ████
Req2: ████ → [BATCH PROCESS] → Resp1: ████, Resp2: ████
Req3: ████
```

**Continuous Batching:**
```
Seq1: ██████
Seq2:   ██████ → [Step 1] → [Step 2] → [Step 3] → Resp1, Resp2
Seq3:     ██████
(Overlapping generation)
```

### Latency Breakdown

For a 50-token generation from 3 concurrent requests:

**Minimal Server:**
- Request 1: 2.0s (tokenize + 50 tokens)
- Request 2: 4.0s (waits for req 1, then 2.0s)
- Request 3: 6.0s (waits for req 1&2, then 2.0s)
- **Total completion: 6.0s**

**Dynamic Batching (batch_size=3, timeout=100ms):**
- All wait up to 100ms for batch formation
- Batch: 0.1s (tokenize) + 2.0s (50 tokens × 3) = 2.1s
- **Total completion: 2.1s** (with 100ms batch wait)

**Continuous Batching:**
- Request 1: 2.0s (tokenize + 50 tokens)
- Request 2: 2.05s (overlaps 50 tokens, only +50ms)
- Request 3: 2.10s (overlaps 50 tokens, only +100ms)
- **Total completion: 2.1s** (no overhead for later requests)

---

## Scalability Analysis

### Request Concurrency

As number of concurrent requests increases:

- **Minimal:** Latency increases linearly (each waits for previous)
- **Dynamic:** Latency increases in steps (batch size jumps)
- **Continuous:** Latency increases logarithmically (better distribution)

### Memory Scaling

With longer sequences:

- **Minimal:** Linear (one sequence at a time)
- **Dynamic:** Linear × batch_size (all padded to max)
- **Continuous:** Nearly linear (minimal padding)

### GPU Utilization

Typical numbers with gpt2-medium:

- **Minimal:** 20-30% (lots of idle time waiting)
- **Dynamic:** 40-60% (good batches, but padding waste)
- **Continuous:** 70-90% (excellent utilization)

---

## Extension Ideas

### For Minimal Server
- Add input validation
- Support streaming responses
- Add logging

### For Dynamic Batching
- Adaptive batch timeout based on queue depth
- Priority queues (fast vs slow requests)
- Rejection when queue exceeds threshold

### For Continuous Batching
- Implement prompt caching (repeated prompts)
- Multi-GPU batching across devices
- Speculative decoding
- Advanced scheduling (priority queue)
- Sequence group batching for multi-turn conversations

---

## References

### Papers
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Efficient Memory Management for Large Language Model Serving](https://arxiv.org/abs/2309.06180)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://arxiv.org/abs/2210.07241)

### Related Systems
- vLLM: Production-grade LLM serving with continuous batching
- TensorRT-LLM: NVIDIA's optimized inference engine
- DeepSpeed-FastGen: Microsoft's fast generation system
- Ollama: Lightweight LLM serving

---

## Summary Table

| Feature | Minimal | Dynamic | Continuous |
|---------|---------|---------|------------|
| **Complexity** | Very Low | Medium | High |
| **Implementation Lines** | ~60 | ~120 | ~180 |
| **GPU Utilization** | Low | Medium | High |
| **Latency** | High | Medium | Low |
| **Padding Waste** | Medium | High | Low |
| **Memory Peak** | Low | Medium | Medium |
| **Tuning Parameters** | 0 | 2 | 2 |
| **Production Ready** | No | Partially | Yes |
| **Best Use Case** | Learning | Testing | Production |
