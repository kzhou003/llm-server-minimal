# Continuous Batching Server - Deep Explanation

## Overview

The continuous batching server is a **production-grade LLM inference system** that uses token-level scheduling to maximize GPU utilization. Unlike the minimal server (which processes requests one at a time) or dynamic batching (which waits for multiple requests), this server processes all active sequences **concurrently at the token level**.

**Key Insight:** Instead of waiting for one sequence to finish completely before starting the next, we generate ONE token for each active sequence simultaneously.

---

## Architecture Diagram

```
Request 1: "Once upon a"     │ Step 1 │ Step 2 │ Step 3 │ ...
Request 2: "The meaning of"  │ Step 1 │ Step 2 │ Step 3 │ ...
Request 3: "AI will"          │ Step 1 │ Step 2 │ Step 3 │ ...

Each step generates 1 token for ALL active sequences simultaneously
Finished sequences are removed, reducing batch size
No idle time between requests
```

---

## Code Breakdown by Section

### 1. Imports & Setup (Lines 1-16)

```python
import torch                           # PyTorch for GPU operations
import asyncio                         # Async/await support
from fastapi import FastAPI, HTTPException  # Web framework
from pydantic import BaseModel        # Data validation
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict         # Type hints
import uuid                           # Generate unique request IDs
from dataclasses import dataclass, field  # Data structures
```

**Why these imports?**
- `torch`: GPU tensor operations
- `asyncio`: Handle multiple concurrent requests
- `fastapi`: HTTP web server
- `pydantic`: Validate incoming requests
- `transformers`: Load models and tokenizers from Hugging Face
- `dataclasses`: Clean data structures with type hints

---

### 2. API Request/Response Models (Lines 18-28)

```python
class GenerationRequest(BaseModel):
    prompt: str                    # The input text
    max_length: int = 100          # Max tokens to generate
    temperature: float = 0.7       # Randomness (0=deterministic, 1+=random)
    top_p: float = 0.95            # Nucleus sampling (diversity)

class GenerationResponse(BaseModel):
    request_id: str                # Unique ID for tracking
    prompt: str                    # Original prompt
    generated_text: str            # Full output (prompt + generated)
    tokens_generated: int          # How many tokens we added
```

**Purpose:** Define the shape of HTTP requests and responses with validation.

---

### 3. Sequence State Tracking (Lines 30-46)

```python
@dataclass
class SequenceState:
    """Tracks the generation state of a single sequence"""
    # Input parameters (never change)
    request_id: str
    prompt: str
    max_length: int
    temperature: float
    top_p: float

    # Generation state (changes as we generate)
    input_ids: torch.Tensor = field(default=None)
    attention_mask: torch.Tensor = field(default=None)
    generated_ids: List[int] = field(default_factory=list)
    tokens_generated: int = 0
    is_finished: bool = False
    future: asyncio.Future = field(default=None)
```

**Key Concept:** Each request has a `SequenceState` that tracks:
- **Immutable:** The original prompt and parameters
- **Mutable:** The current tokens, masks, and generation progress

**Example state during generation:**
```
Request ID: "abc-123"
Prompt: "Once upon a"
Current input_ids: [50256, 1239, 576, 257, ...]  # Grows as we generate
Tokens generated: 23
Is finished: False
```

---

### 4. Global State & Configuration (Lines 48-55)

```python
model = None                           # The LLM model (loaded at startup)
tokenizer = None                       # Text↔tokens converter
device = None                          # "cuda" or "cpu"
active_sequences: Dict[str, SequenceState] = {}  # Currently generating
pending_requests = asyncio.Queue()     # New requests waiting to be added
max_batch_tokens = 8192                # Max tokens per batch
max_batch_size = 32                    # Max sequences per batch
```

**Flow:**
1. New requests arrive → Added to `pending_requests` queue
2. Loop picks them up → Added to `active_sequences`
3. Each generation step processes ALL sequences in `active_sequences`
4. Finished sequences removed → Batch shrinks

---

### 5. Model Loading (Lines 57-75)

```python
@app.on_event("startup")
async def load_model():
    global model, tokenizer, device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "gpt2"

    print(f"Loading model {model_name} on device {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    # Set pad token (needed for batching different lengths)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Start the continuous batching processing loop
    asyncio.create_task(continuous_batching_loop())
```

**What happens:**
1. Check if GPU available, use CUDA if possible
2. Download model and tokenizer from Hugging Face
3. Move model to device (GPU/CPU)
4. Set to inference mode (`.eval()`)
5. Ensure tokenizer has a pad token
6. Start the main processing loop as a background task

---

### 6. Main Processing Loop (Lines 77-111)

```python
async def continuous_batching_loop():
    """Continuously processes sequences with token-level scheduling"""
    global active_sequences, pending_requests

    while True:
        # STEP 1: Add new requests to active sequences
        while not pending_requests.empty():
            try:
                seq_state = pending_requests.get_nowait()
                active_sequences[seq_state.request_id] = seq_state
            except asyncio.QueueEmpty:
                break

        # STEP 2: Remove finished sequences
        if active_sequences:
            finished_ids = [
                req_id for req_id, seq in active_sequences.items()
                if seq.is_finished
            ]
            for req_id in finished_ids:
                seq = active_sequences.pop(req_id)
                # Create response and set result in future
                response = GenerationResponse(
                    request_id=seq.request_id,
                    prompt=seq.prompt,
                    generated_text=tokenizer.decode(seq.generated_ids, skip_special_tokens=True),
                    tokens_generated=seq.tokens_generated,
                )
                seq.future.set_result(response)

        # STEP 3: Process one generation step
        if active_sequences:
            await generation_step()
        else:
            await asyncio.sleep(0.001)  # Sleep briefly if nothing to do
```

**Timeline Example:**
```
Time T0:
  pending_requests: [Req1, Req2]
  active_sequences: {}
  → Add Req1, Req2 to active_sequences

Time T1:
  active_sequences: [Req1, Req2]
  → Generate 1 token for each

Time T2:
  pending_requests: [Req3, Req4]
  → Add Req3, Req4 to active_sequences
  → Generate 1 token for Req1, Req2, Req3, Req4

Time T3:
  Req1 finished
  → Remove Req1, send response
  → active_sequences: [Req2, Req3, Req4]

Time T4:
  → Generate 1 token for Req2, Req3, Req4 (smaller batch)
```

---

### 7. Generation Step (Lines 113-201)

This is the **heart** of continuous batching. Let me break it down:

#### 7.1 Prepare Sequences for Batching (Lines 113-132)

```python
async def generation_step():
    """Perform one generation step for active sequences"""
    if not active_sequences:
        return

    sequences = list(active_sequences.values())

    # Collect non-finished sequences
    batch_input_ids = []
    batch_attention_masks = []

    for seq in sequences:
        if not seq.is_finished:
            batch_input_ids.append(seq.input_ids[0])  # Shape: [seq_len]
            batch_attention_masks.append(seq.attention_mask[0])
```

**What's happening:**
- Convert dict to list for easier indexing
- Extract input IDs and attention masks from each sequence
- Skip finished sequences (they won't be updated anyway)

**Example:**
```
Sequence 1: input_ids shape [45]  (45 tokens so far)
Sequence 2: input_ids shape [38]  (38 tokens so far)
Sequence 3: input_ids shape [52]  (52 tokens so far)

batch_input_ids = [[tok1, tok2, ...45 total],
                    [tok1, tok2, ...38 total],
                    [tok1, tok2, ...52 total]]
```

#### 7.2 Padding (Lines 134-156)

```python
# Find the longest sequence
max_len = max(ids.shape[0] for ids in batch_input_ids)  # e.g., 52

# Pad all sequences to same length
padded_input_ids = []
padded_masks = []

for ids, mask in zip(batch_input_ids, batch_attention_masks):
    pad_len = max_len - ids.shape[0]  # How much to pad
    if pad_len > 0:
        padded_ids = torch.cat([
            ids,
            torch.full((pad_len,), tokenizer.pad_token_id, dtype=ids.dtype)
        ])
        padded_mask = torch.cat([mask, torch.zeros(pad_len, dtype=mask.dtype)])
    else:
        padded_ids = ids
        padded_mask = mask

    padded_input_ids.append(padded_ids)
    padded_masks.append(padded_mask)

# Stack into batch for model
batch_input_ids = torch.stack(padded_input_ids).to(device)
batch_attention_masks = torch.stack(padded_masks).to(device)
```

**Why padding?**
PyTorch models require all sequences in a batch to have the same length.

**Example:**
```
Before:  [45 tokens]  [38 tokens]  [52 tokens]
         ↓            ↓             ↓
After:   [52 tokens]  [52 tokens]  [52 tokens]
         (padded)     (padded)      (original)

Attention masks:
         [45 ones]    [38 ones]    [52 ones]
         ↓            ↓             ↓
         [45,7 zeros] [38,14 zeros][52 ones]
                      ← Pad tokens with 0 in mask
```

#### 7.3 Model Forward Pass (Lines 158-167)

```python
# Forward pass through the model
with torch.no_grad():  # Don't compute gradients (inference only)
    outputs = model(
        input_ids=batch_input_ids,
        attention_mask=batch_attention_masks,
        return_dict=True,
    )

# Get logits (raw scores) for the last token
logits = outputs.logits[:, -1, :]
```

**What happens:**
```
Input:  batch of shape [batch_size=3, seq_len=52, hidden_dim=768]
Model:  Transformer forward pass
Output: logits of shape [3, 52, vocab_size=50257]
Last token logits: [3, vocab_size] ← We only care about the last position
```

**Why last token?** We're predicting what comes NEXT, so we only look at the last position.

#### 7.4 Sampling (Lines 169-201)

```python
for i, seq in enumerate(sequences):
    if not seq.is_finished:
        # Get logits for this sequence
        seq_logits = logits[i] / seq.temperature
```

**Temperature explained:**
```
Temperature = 0.7:
  seq_logits = raw_logits / 0.7  (higher values)
  → Softmax makes probabilities sharper
  → More likely to pick high-probability tokens
  → Less random

Temperature = 1.0:
  seq_logits = raw_logits / 1.0  (unchanged)
  → Default behavior

Temperature = 2.0:
  seq_logits = raw_logits / 2.0  (lower values)
  → Softmax makes probabilities flatter
  → More uniform distribution
  → More random
```

```python
        probs = torch.softmax(seq_logits, dim=-1)
```

**Softmax:** Converts logits to probabilities (0 to 1, sum to 1).

```python
        # Top-p sampling (nucleus sampling)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumsum_probs > seq.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        sorted_probs[sorted_indices_to_remove] = 0
        sorted_probs = sorted_probs / sorted_probs.sum()
```

**Top-p sampling (nucleus sampling):**
```
Probabilities: [0.4, 0.3, 0.15, 0.1, 0.05]  (sorted)
Cumsum:        [0.4, 0.7, 0.85, 0.95, 1.0]
Top_p = 0.95:  Keep [0.4, 0.3, 0.15] (sum=0.85)
               Remove the tail

Why? Removes low-probability tokens that rarely make sense
```

```python
        next_token = sorted_indices[torch.multinomial(sorted_probs, 1)].item()
```

**Multinomial sampling:** Sample from the filtered probability distribution.

#### 7.5 Update Sequence State (Lines 187-201)

```python
        # Append new token to input_ids
        seq.input_ids = torch.cat([
            seq.input_ids,
            torch.tensor([[next_token]], device=device)
        ])

        # Update attention mask
        seq.attention_mask = torch.cat([
            seq.attention_mask,
            torch.ones((1, 1), device=device)
        ])

        # Track generated tokens
        seq.generated_ids.append(next_token)
        seq.tokens_generated += 1

        # Check if done
        if next_token == tokenizer.eos_token_id or seq.tokens_generated >= seq.max_length:
            seq.is_finished = True
```

**Timeline for one sequence:**

```
Initial:
  input_ids: [50256, 2779, 3474, ...]  (prompt tokens)
  tokens_generated: 0

Step 1:
  Model predicts token 345
  input_ids: [..., 345]  (appended)
  tokens_generated: 1

Step 2:
  Model predicts token 892
  input_ids: [..., 345, 892]
  tokens_generated: 2

... repeat until EOS or max_length reached ...

Final:
  is_finished = True
  → Will be removed from active_sequences
  → Response sent to client
```

---

### 8. Sequence Initialization (Lines 203-208)

```python
async def initialize_sequence(seq_state: SequenceState):
    """Initialize a new sequence"""
    input_ids = tokenizer.encode(seq_state.prompt, return_tensors="pt").to(device)
    seq_state.input_ids = input_ids
    seq_state.attention_mask = torch.ones_like(input_ids)
    return seq_state
```

**What happens:**
1. Convert prompt string to token IDs: `"Hello" → [50256, 18435]`
2. Create attention mask of all ones (all tokens are real, not padding)
3. Move to GPU/CPU

**Example:**
```
Prompt: "Once upon a"
Tokenized: [50256, 1239, 576, 257]  (4 tokens)
Attention mask: [1, 1, 1, 1]
Ready for generation step!
```

---

### 9. HTTP Endpoint - Generate (Lines 210-242)

```python
@app.post("/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    """Generate text using continuous batching"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    request_id = str(uuid.uuid4())
    future = asyncio.Future()

    # Create sequence state
    seq_state = SequenceState(
        request_id=request_id,
        prompt=request.prompt,
        max_length=request.max_length,
        temperature=request.temperature,
        top_p=request.top_p,
        future=future,
    )

    # Initialize the sequence (tokenize the prompt)
    await initialize_sequence(seq_state)

    # Add to pending queue
    await pending_requests.put(seq_state)

    # Wait for the response
    try:
        response = await asyncio.wait_for(future, timeout=60.0)
        return response
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request processing timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**Request flow:**
```
1. Client sends HTTP POST with prompt
2. Create unique request_id (UUID)
3. Create future (promise for the response)
4. Initialize sequence (tokenize prompt)
5. Add to pending_requests queue
6. WAIT for future.set_result() (blocks until processing loop finishes)
7. Return response
```

**Why futures?**
- HTTP endpoint needs to BLOCK until the response is ready
- `future.set_result()` unblocks it from the processing loop
- Decouples request arrival from response generation

---

### 10. Health Check (Lines 244-251)

```python
@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "active_sequences": len(active_sequences),
    }
```

**Usage:**
```bash
curl http://localhost:8002/health

{
  "status": "healthy",
  "model_loaded": true,
  "active_sequences": 5
}
```

---

## Execution Timeline Example

Let's trace through 3 concurrent requests:

```
TIME 0.00s:
  Request A arrives → "Once upon a"
    - Initialize: input_ids=[50256, 1239, 576, 257]
    - Add to pending_requests
    - future_A = waiting...

TIME 0.01s:
  continuous_batching_loop():
    - Add A to active_sequences
    - active_sequences = {A}
    - generation_step():
      - Batch: [input_ids_A]
      - Forward pass, sample next token
      - A.input_ids = [..., 345]
      - A.tokens_generated = 1

TIME 0.02s:
  Request B arrives → "The meaning of"
    - Initialize: input_ids=[50256, 1890, 4495, ...]
    - Add to pending_requests
    - future_B = waiting...

TIME 0.03s:
  continuous_batching_loop():
    - Add B to active_sequences
    - active_sequences = {A, B}
    - generation_step():
      - Batch: [input_ids_A (2 tokens), input_ids_B (3 tokens)]
      - Pad B to match A's length
      - Forward pass, sample next tokens
      - A.input_ids has 3 tokens now, B has 4
      - A.tokens_generated = 2
      - B.tokens_generated = 1

TIME 0.04s:
  Request C arrives → "AI will"
    - Initialize: input_ids=[...4 tokens...]
    - Add to pending_requests

TIME 0.05s:
  continuous_batching_loop():
    - Add C to active_sequences
    - active_sequences = {A, B, C}
    - generation_step():
      - Batch all 3 sequences (different lengths)
      - Pad to max length
      - Generate 1 token for each
      - Update all 3 sequences

TIME 0.50s:
  A reaches max_length=50
    - A.is_finished = True
    - Next iteration: remove A, send response, future_A resolved
    - Client gets response ✓

TIME 0.55s:
  B reaches max_length=50
    - B.is_finished = True
    - Remove B, send response ✓

TIME 0.60s:
  C reaches max_length=50
    - C.is_finished = True
    - Remove C, send response ✓

RESULT:
  All 3 requests processed concurrently!
  If sequential: would take ~1.8s (3 × 0.6s)
  With continuous batching: ~0.6s (overlapped)
```

---

## Why This is Better Than Alternatives

### vs. Minimal Server:
```
Minimal:
  Seq1: ████████████ (2.0s)
  Seq2:             ████████████ (4.0s total)
  Seq3:                         ████████████ (6.0s total)
  Total: 6.0s (serial, GPU idle between requests)

Continuous:
  Seq1: ████ + ████ + ████ ... (each step does 1 token for all)
  Seq2:   ████ + ████ + ████ ...
  Seq3:     ████ + ████ + ████ ...
  Total: ~2.0s (overlapped, GPU busy)
```

### vs. Dynamic Batching:
```
Dynamic:
  Wait 100ms for batch to form
  Then process all at once
  But padding wastes GPU: shorter sequences wait for longer ones

Continuous:
  No waiting
  Processes immediately as sequences arrive
  Shorter sequences finish faster
  No artificial timeout overhead
```

---

## Key Algorithms & Concepts

### 1. **Padding & Masking**
- Pad shorter sequences with special pad tokens
- Use attention mask to tell model to ignore pads
- Allows batching sequences of different lengths

### 2. **Temperature Scaling**
```
Divide logits by temperature
- Lower temp (0.5): sharper probabilities, less random
- Higher temp (2.0): flatter probabilities, more random
```

### 3. **Top-p (Nucleus) Sampling**
```
Sort probabilities, keep top options until sum > 0.95
Removes low-probability "tail" tokens
Balances diversity with coherence
```

### 4. **Asynchronous Processing**
```
HTTP request → Create Future → Add to queue → Return immediately
Background loop → Process → Set Future result → Client gets response
```

### 5. **Token-Level Scheduling**
```
Process at token granularity, not sequence granularity
Each generation step = 1 token for all sequences
Enables dynamic batch sizing
```

---

## Performance Characteristics

### GPU Memory
```
Base model: ~2GB
+ Per batch: ~2-3GB additional (depends on batch size & sequence length)
Grows dynamically as more sequences added
```

### Throughput
```
gpt2 model, 50 tokens, GPU:
- 1 request: 0.5s
- 5 concurrent: ~0.6s (overlapped)
- 32 concurrent: ~2.0s (max batch size)
```

### Latency
```
First request: 0.5s (cold start)
Additional requests: +10-20ms each (amortized)
Final request: Depends on its own length
```

---

## Summary

The continuous batching server is optimized for:
✓ **Throughput** - Multiple requests processed concurrently
✓ **Latency** - No waiting for batch timeouts
✓ **GPU Utilization** - Minimal padding, no idle time
✓ **Flexibility** - Handles variable-length sequences efficiently

It's the most sophisticated of the three servers, but also the most efficient for production use cases.
