.PHONY: help install run-minimal run-dynamic run-continuous test-minimal test-dynamic test-continuous benchmark compare clean

help:
	@echo "LLM Server Makefile Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install              Install dependencies with uv"
	@echo ""
	@echo "Run servers:"
	@echo "  make run-minimal          Run minimal server (port 8000)"
	@echo "  make run-dynamic          Run dynamic batching server (port 8001)"
	@echo "  make run-continuous       Run continuous batching server (port 8002)"
	@echo ""
	@echo "Testing:"
	@echo "  make test-minimal         Test minimal server"
	@echo "  make test-dynamic         Test dynamic batching server"
	@echo "  make test-continuous      Test continuous batching server"
	@echo ""
	@echo "Benchmarking:"
	@echo "  make benchmark            Run benchmark against all servers"
	@echo "  make compare              Show architecture comparison"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean                Remove __pycache__ and .pyc files"

install:
	uv sync

run-minimal:
	uv run python minimal_server.py

run-dynamic:
	uv run python dynamic_batching_server.py

run-continuous:
	uv run python continuous_batching_server.py

test-minimal:
	@echo "Testing minimal server at http://localhost:8000"
	curl -X POST http://localhost:8000/generate \
		-H "Content-Type: application/json" \
		-d '{"prompt": "Once upon a time", "max_length": 50}'
	@echo "\n"

test-dynamic:
	@echo "Testing dynamic batching server at http://localhost:8001"
	curl -X POST http://localhost:8001/generate \
		-H "Content-Type: application/json" \
		-d '{"prompt": "The meaning of life is", "max_length": 50}'
	@echo "\n"

test-continuous:
	@echo "Testing continuous batching server at http://localhost:8002"
	curl -X POST http://localhost:8002/generate \
		-H "Content-Type: application/json" \
		-d '{"prompt": "Artificial intelligence will", "max_length": 50}'
	@echo "\n"

benchmark:
	uv run python client.py

compare:
	uv run python compare_architectures.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*~" -delete

.DEFAULT_GOAL := help
