# LLM Server Implementations

This repository contains three implementations of LLM inference servers in Python, demonstrating different batching strategies and their impact on throughput and latency.

## Overview

### Minimal Server (`minimal_server.py`)
- **Port:** 8000
- **Strategy:** Direct inference without batching
- **Use case:** Simple, single-request processing
- **Pros:** Easy to understand, minimal setup
- **Cons:** Poor GPU utilization with concurrent requests, high latency

### Dynamic Batching Server (`dynamic_batching_server.py`)
- **Port:** 8001
- **Strategy:** Batches requests that arrive within a time window
- **Use case:** Web servers with bursty traffic patterns
- **Pros:** Better GPU utilization, reduced latency variance
- **Cons:** Fixed timeout may be suboptimal, all sequences need to finish before batch completes

### Continuous Batching Server (`continuous_batching_server.py`)
- **Port:** 8002
- **Strategy:** Token-level scheduling with sequence-level pooling
- **Use case:** Production systems with high throughput requirements
- **Pros:** Excellent GPU utilization, minimal idle time, handles variable-length sequences efficiently
- **Cons:** More complex implementation, requires careful synchronization

## Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (optional, but recommended)
- `uv` package manager

### Installation

1. **Install `uv`** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone and setup the project:**
   ```bash
   cd llm-server-minimal
   uv sync
   ```

3. **Verify installation:**
   ```bash
   uv run python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   uv run python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
   ```

## Running the Servers

Each server runs independently on a different port.

### Run Minimal Server
```bash
uv run python minimal_server.py
```

### Run Dynamic Batching Server
```bash
uv run python dynamic_batching_server.py
```

### Run Continuous Batching Server
```bash
uv run python continuous_batching_server.py
```

### Run All Servers (in separate terminals)
```bash
# Terminal 1
uv run python minimal_server.py

# Terminal 2
uv run python dynamic_batching_server.py

# Terminal 3
uv run python continuous_batching_server.py
```

## Testing

### Test Single Server
```bash
# In a new terminal
uv run python -c "
import asyncio
import httpx

async def test():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            'http://localhost:8000/generate',
            json={
                'prompt': 'Once upon a time',
                'max_length': 50,
                'temperature': 0.7,
                'top_p': 0.95
            }
        )
        print(response.json())

asyncio.run(test())
"
```

### Run Benchmarks
```bash
# Make sure all three servers are running first
uv run python client.py
```

This will:
1. Check health of all servers
2. Send 5 concurrent requests to each server
3. Display benchmark results (latency, throughput)
4. Compare performance across implementations

## API Reference

### POST /generate
Generate text from a prompt.

**Request:**
```json
{
  "prompt": "Once upon a time",
  "max_length": 100,
  "temperature": 0.7,
  "top_p": 0.95
}
```

**Response:**
```json
{
  "prompt": "Once upon a time",
  "generated_text": "Once upon a time there was a...",
  "tokens_generated": 15,
  "request_id": "uuid-string"  // Only in batching servers
}
```

### GET /health
Check server health and status.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "queue_size": 0  // Or active_sequences for continuous batching
}
```

## Implementation Details

### Minimal Server
```
Request → Tokenize → Generate → Decode → Response
(Sequential processing, one request at a time)
```

### Dynamic Batching
```
Request Queue → Wait for batch/timeout → Tokenize batch → Generate → Decode → Responses
(Batches requests that arrive within 100ms window)
```

### Continuous Batching
```
Request → Initialize sequence → Active sequence pool
                                      ↓
                        Token generation loop:
                        - Batch sequences
                        - Generate next token
                        - Remove finished sequences
                        - Repeat until all done
```

## Performance Characteristics

### Throughput (requests/sec)
- **Minimal:** ~0.5-1 requests/sec (single request at a time)
- **Dynamic Batching:** ~2-4 requests/sec (batches of ~8)
- **Continuous Batching:** ~3-6 requests/sec (efficient token scheduling)

### Latency (per request)
- **Minimal:** ~2-5 seconds (depends on sequence length)
- **Dynamic Batching:** ~1-3 seconds (shared generation overhead)
- **Continuous Batching:** ~0.5-2 seconds (minimal idle time)

*Note: These are approximate values with gpt2 model. Results will vary based on:*
- *GPU capabilities*
- *Batch size*
- *Sequence lengths*
- *Model size*

## Key Differences

| Aspect | Minimal | Dynamic Batching | Continuous Batching |
|--------|---------|------------------|---------------------|
| GPU Utilization | Low | Medium | High |
| Latency | High | Medium | Low |
| Implementation | Simple | Medium | Complex |
| Memory Usage | Low | Medium | High |
| Overhead per Request | High | Low | Very Low |
| Variable Length Handling | Poor | Medium | Excellent |

## Configuration

You can adjust the following parameters:

### Minimal Server
- Model name: Change `model_name = "gpt2"` to any huggingface model

### Dynamic Batching Server
- `batch_size`: Number of requests to batch (default: 8)
- `batch_timeout`: Time window in seconds (default: 0.1)

### Continuous Batching Server
- `max_batch_tokens`: Maximum tokens per batch (default: 8192)
- `max_batch_size`: Maximum sequences per batch (default: 32)

## Advanced Features

### Using Different Models

Change the `model_name` variable in any server:

```python
# Larger model (better quality, slower)
model_name = "gpt2-medium"

# Or any huggingface model
model_name = "mistralai/Mistral-7B"
```

### Custom Generation Parameters

Modify the generation call in each server to support additional parameters:

```python
output = model.generate(
    input_ids,
    max_length=...,
    temperature=...,
    top_p=...,
    top_k=10,  # Add top-k sampling
    num_beams=4,  # Add beam search
    repetition_penalty=1.2,  # Penalize repetition
)
```

## Troubleshooting

### Server won't start
- Ensure all dependencies are installed: `uv sync`
- Check port availability: `lsof -i :8000` (or 8001, 8002)

### Out of memory errors
- Use a smaller model: `model_name = "gpt2"`
- Reduce batch size / max_batch_tokens
- Enable gradient checkpointing (for training)

### Slow generation
- Ensure you're using GPU: Check device in server output
- Try a smaller model
- Reduce `max_length` in requests

### Benchmark shows no improvement
- Ensure all servers are running
- Use more concurrent requests: Modify `client.py`
- Use a larger model to see more difference

## References

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LLM Batching Techniques](https://arxiv.org/abs/2305.18742) (vLLM paper)
- [Continuous Batching](https://www.anyscale.com/blog/continuous-batching-llm-inference)

## License

MIT
