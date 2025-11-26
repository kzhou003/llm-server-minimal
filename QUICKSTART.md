# Quick Start Guide

## 1. Install Dependencies

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
cd llm-server-minimal
uv sync
```

## 2. Run a Server

Choose one of the three servers:

```bash
# Option A: Minimal Server (easiest to understand)
uv run python minimal_server.py

# Option B: Dynamic Batching Server (better throughput)
uv run python dynamic_batching_server.py

# Option C: Continuous Batching Server (best performance)
uv run python continuous_batching_server.py
```

## 3. Test the Server

In a new terminal:

```bash
# Single request test
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Once upon a time",
    "max_length": 50,
    "temperature": 0.7,
    "top_p": 0.95
  }'
```

Or using Python:

```bash
uv run python -c "
import asyncio
import httpx

async def test():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            'http://localhost:8000/generate',
            json={
                'prompt': 'The future of AI is',
                'max_length': 50
            }
        )
        result = response.json()
        print('Generated:', result['generated_text'])

asyncio.run(test())
"
```

## 4. Compare All Three Servers

Run all servers in separate terminals:

```bash
# Terminal 1
uv run python minimal_server.py

# Terminal 2
uv run python dynamic_batching_server.py

# Terminal 3
uv run python continuous_batching_server.py

# Terminal 4 - Run benchmarks
uv run python client.py
```

## 5. Key Differences Summary

| Server | Best For | Key Feature |
|--------|----------|------------|
| **Minimal** | Learning | Simple, direct inference |
| **Dynamic Batching** | Bursty traffic | Batches requests within time window |
| **Continuous Batching** | Production | Token-level scheduling for max efficiency |

## 6. Common Customizations

### Use a Different Model

Edit the server file and change:
```python
model_name = "gpt2"  # Change this to any HuggingFace model
```

Examples:
- `"gpt2-medium"` - Better quality, slower
- `"distilgpt2"` - Faster, lower quality
- `"mistralai/Mistral-7B"` - Larger, better
- `"facebook/opt-125m"` - Different architecture

### Adjust Batch Settings

In `dynamic_batching_server.py`:
```python
batch_size = 8          # Number of requests to batch
batch_timeout = 0.1     # Time window in seconds
```

In `continuous_batching_server.py`:
```python
max_batch_tokens = 8192  # Maximum tokens per batch
max_batch_size = 32      # Maximum sequences per batch
```

## 7. Troubleshooting

**Server fails to start:**
```bash
# Check if port is already in use
lsof -i :8000
# Kill the process if needed
kill -9 <PID>
```

**Out of memory:**
```bash
# Use a smaller model
model_name = "distilgpt2"

# Or reduce batch size
batch_size = 2
```

**Slow generation:**
- Make sure you're using GPU (check server startup logs)
- Try a smaller model
- Reduce the `max_length` parameter

## 8. Next Steps

- Read [README.md](README.md) for detailed documentation
- Check implementation details in each server file
- Run `client.py` to benchmark and compare performance
- Experiment with different models and parameters
