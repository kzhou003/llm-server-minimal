"""
Example client script to test the LLM servers
"""
import asyncio
import httpx
import time
from typing import List

async def test_single_request(base_url: str, prompt: str) -> dict:
    """Send a single generation request"""
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{base_url}/generate",
            json={
                "prompt": prompt,
                "max_length": 50,
                "temperature": 0.7,
                "top_p": 0.95,
            },
            timeout=30.0,
        )
        return response.json()

async def test_concurrent_requests(base_url: str, prompts: List[str]) -> List[dict]:
    """Send multiple requests concurrently"""
    tasks = [test_single_request(base_url, prompt) for prompt in prompts]
    return await asyncio.gather(*tasks)

async def benchmark_server(base_url: str, num_requests: int = 10) -> dict:
    """Benchmark the server with concurrent requests"""
    print(f"\nBenchmarking {base_url}")
    print(f"Number of requests: {num_requests}")

    prompts = [
        "Once upon a time",
        "The meaning of life is",
        "Artificial intelligence will",
        "In the beginning",
        "The future of technology",
        "I wandered lonely as",
        "All you need is",
        "It was the best of times",
        "Call me",
        "It is a truth universally acknowledged",
    ]

    # Extend prompts if needed
    while len(prompts) < num_requests:
        prompts.extend(prompts)
    prompts = prompts[:num_requests]

    start_time = time.time()

    try:
        results = await test_concurrent_requests(base_url, prompts)
        elapsed = time.time() - start_time

        print(f"✓ Completed {len(results)} requests in {elapsed:.2f}s")
        print(f"  Average latency: {elapsed / len(results):.2f}s per request")
        print(f"  Throughput: {len(results) / elapsed:.2f} requests/sec")

        # Show first result
        if results:
            print(f"\nFirst result:")
            print(f"  Prompt: {results[0]['prompt'][:50]}...")
            print(f"  Generated: {results[0]['generated_text'][len(results[0]['prompt']):150]}")
            print(f"  Tokens: {results[0]['tokens_generated']}")

        return {
            "total_time": elapsed,
            "num_requests": len(results),
            "avg_latency": elapsed / len(results),
            "throughput": len(results) / elapsed,
        }
    except Exception as e:
        print(f"✗ Error: {e}")
        return None

async def test_health(base_url: str):
    """Check server health"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{base_url}/health", timeout=5.0)
            return response.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}

async def main():
    servers = [
        ("http://localhost:8000", "Minimal Server"),
        ("http://localhost:8001", "Dynamic Batching Server"),
        ("http://localhost:8002", "Continuous Batching Server"),
    ]

    print("=" * 60)
    print("LLM SERVER COMPARISON")
    print("=" * 60)

    # Check health of each server
    print("\nHealth Check:")
    for base_url, name in servers:
        health = await test_health(base_url)
        status = "✓" if health.get("status") == "healthy" else "✗"
        print(f"{status} {name}: {health}")

    # Run benchmarks
    print("\n" + "=" * 60)
    print("BENCHMARKS")
    print("=" * 60)

    results = {}
    for base_url, name in servers:
        try:
            result = await benchmark_server(base_url, num_requests=5)
            results[name] = result
        except Exception as e:
            print(f"Failed to benchmark {name}: {e}")
            results[name] = None

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Server':<30} {'Latency (s)':<15} {'Throughput':<15}")
    print("-" * 60)
    for name, result in results.items():
        if result:
            print(f"{name:<30} {result['avg_latency']:<15.3f} {result['throughput']:<15.2f} req/s")
        else:
            print(f"{name:<30} {'N/A':<15} {'N/A':<15}")

if __name__ == "__main__":
    asyncio.run(main())
