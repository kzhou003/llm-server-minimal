# LLM Server Implementations - Project Summary

## Project Structure

```
├── pyproject.toml                    - UV project configuration and dependencies
├── minimal_server.py                 - Simple direct inference (port 8000)
├── dynamic_batching_server.py        - Time-window batching (port 8001)
├── continuous_batching_server.py     - Token-level scheduling (port 8002)
├── client.py                         - Benchmarking and testing client
├── README.md                         - Complete documentation
├── QUICKSTART.md                     - Quick start guide
├── ARCHITECTURE.md                   - Architecture and design decisions
└── .gitignore                        - Git ignore rules
```

## Quick Start

### 1. Install dependencies

```bash
uv sync
```

### 2. Run a server (choose one)

```bash
# Learning/debugging
uv run python minimal_server.py

# Bursty traffic
uv run python dynamic_batching_server.py

# Production
uv run python continuous_batching_server.py
```

### 3. Test it

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Once upon a time", "max_length": 50}'
```

### 4. Benchmark all three

```bash
# Run all servers in separate terminals, then:
uv run python client.py
```

## Server Comparison

### Minimal Server (`minimal_server.py`)
- **Port:** 8000
- **Processing:** Direct, sequential
- **Best for:** Learning, debugging, single requests
- **GPU Util:** Low (20-30%)
- **Latency:** High (2-5s per request)

### Dynamic Batching (`dynamic_batching_server.py`)
- **Port:** 8001
- **Processing:** Batches requests within 100ms window
- **Best for:** Web services, bursty traffic
- **GPU Util:** Medium (40-60%)
- **Latency:** Medium (1-3s per request)

### Continuous Batching (`continuous_batching_server.py`)
- **Port:** 8002
- **Processing:** Token-level scheduling, dynamic batch size
- **Best for:** Production, high throughput
- **GPU Util:** High (70-90%)
- **Latency:** Low (0.5-2s per request)

## Key Features

- ✅ FastAPI-based HTTP servers
- ✅ Support for temperature and top-p sampling
- ✅ Async/concurrent request handling
- ✅ Health check endpoints
- ✅ Comprehensive error handling
- ✅ Benchmarking tools included
- ✅ Easy to customize (model, parameters, batch size)
- ✅ Detailed documentation and architecture guides

## API Endpoints

### POST /generate

**Request:**
```json
{
  "prompt": "str",
  "max_length": "int",
  "temperature": "float",
  "top_p": "float"
}
```

**Response:**
```json
{
  "generated_text": "str",
  "tokens_generated": "int",
  "..."
}
```

### GET /health

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": "bool",
  "..."
}
```

## Dependencies

### Required

- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `torch` - PyTorch for GPU support
- `transformers` - Hugging Face model loading
- `pydantic` - Data validation
- `numpy` - Numerical computing

### Optional (testing)

- `pytest` - Testing framework
- `httpx` - HTTP client for testing
- `aiofiles` - Async file operations

## Configuration

### Minimal Server

No configuration needed beyond model selection

### Dynamic Batching Server

```python
batch_size = 8              # Requests per batch
batch_timeout = 0.1         # Time window (seconds)
```

### Continuous Batching Server

```python
max_batch_tokens = 8192     # Total tokens per batch
max_batch_size = 32         # Max sequences per batch
```

### Model Selection (any server)

```python
model_name = "gpt2"         # Change to any HuggingFace model
```

## Usage Examples

### 1. Single request (Python)

```python
import asyncio
import httpx

async def test():
    async with httpx.AsyncClient() as client:
        r = await client.post(
            'http://localhost:8000/generate',
            json={'prompt': 'Hello world', 'max_length': 50}
        )
        print(r.json()['generated_text'])

asyncio.run(test())
```

### 2. Concurrent requests

```bash
uv run python client.py
```

### 3. Custom model

Edit server file:
```python
model_name = "gpt2-medium"
# Or:
model_name = "mistralai/Mistral-7B"
```

### 4. Adjust batch settings

In `dynamic_batching_server.py`:
```python
batch_size = 4           # Smaller batches
batch_timeout = 0.05     # Faster timeout
```

## Performance Expectations (with gpt2)

### Minimal Server
- Single request: 1-2 seconds
- 5 concurrent: 5-10 seconds total
- Throughput: ~0.5-1 req/sec

### Dynamic Batching
- Single request: 0.5-1 second (with batch wait)
- 5 concurrent: 2-3 seconds total
- Throughput: ~2-4 req/sec

### Continuous Batching
- Single request: 0.5-1 second (no batch wait)
- 5 concurrent: 2-3 seconds total
- Throughput: ~3-6 req/sec

> **Note:** Times vary based on GPU, model size, and sequence length. Larger models will show more dramatic differences.

## Troubleshooting

### Port already in use

```bash
lsof -i :8000
kill -9 <PID>
```

### Out of memory

```python
model_name = "distilgpt2"  # Use smaller model
batch_size = 2             # Reduce batch size
```

### Model won't load

- Check internet connection (downloading from HuggingFace)
- Verify GPU VRAM (use smaller model)

### Slow generation

- Check GPU is being used (see server startup logs)
- Use smaller model
- Reduce `max_length` parameter

## Next Steps

1. Read [QUICKSTART.md](QUICKSTART.md) for immediate hands-on experience
2. Read [README.md](README.md) for complete documentation
3. Read [ARCHITECTURE.md](ARCHITECTURE.md) for design details and theory
4. Run servers and benchmark them with `client.py`
5. Experiment with different models and parameters
6. Extend implementations with your own features
