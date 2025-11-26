"""
Dynamic Batching LLM Server - Batches requests that arrive within a time window
"""
import torch
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
import uuid
from dataclasses import dataclass
import time

app = FastAPI()

class GenerationRequest(BaseModel):
    prompt: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.95

class GenerationResponse(BaseModel):
    request_id: str
    prompt: str
    generated_text: str
    tokens_generated: int

@dataclass
class PendingRequest:
    """Represents a request waiting to be processed"""
    request_id: str
    prompt: str
    max_length: int
    temperature: float
    top_p: float
    future: asyncio.Future

# Global state
model = None
tokenizer = None
device = None
request_queue = []
batch_size = 8
batch_timeout = 0.1  # seconds
processing = False

@app.on_event("startup")
async def load_model():
    global model, tokenizer, device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "gpt2"

    print(f"Loading model {model_name} on device {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    print(f"Model loaded successfully")

    # Start the batch processing loop
    asyncio.create_task(batch_processing_loop())

async def batch_processing_loop():
    """Continuously processes batches of requests"""
    global request_queue

    while True:
        if request_queue:
            # Wait for batch to fill up or timeout
            start_time = time.time()
            while len(request_queue) < batch_size:
                if time.time() - start_time > batch_timeout:
                    break
                await asyncio.sleep(0.01)

            # Process the batch
            batch = request_queue[:min(batch_size, len(request_queue))]
            request_queue = request_queue[len(batch):]

            await process_batch(batch)
        else:
            await asyncio.sleep(0.01)

async def process_batch(batch: List[PendingRequest]):
    """Process a batch of requests"""
    try:
        prompts = [req.prompt for req in batch]

        # Tokenize all prompts
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)

        # Find the maximum sequence length for this batch
        max_new_tokens = max([req.max_length for req in batch])

        # Generate for the entire batch
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=inputs["input_ids"].shape[1] + max_new_tokens,
                temperature=batch[0].temperature,  # Use first request's temperature
                top_p=batch[0].top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode and set results
        for i, req in enumerate(batch):
            generated_text = tokenizer.decode(outputs[i], skip_special_tokens=True)
            tokens_generated = outputs[i].shape[0] - inputs["input_ids"][i].shape[0]

            response = GenerationResponse(
                request_id=req.request_id,
                prompt=req.prompt,
                generated_text=generated_text,
                tokens_generated=tokens_generated,
            )
            req.future.set_result(response)
    except Exception as e:
        for req in batch:
            req.future.set_exception(e)

@app.post("/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    """Generate text from a prompt using dynamic batching"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    request_id = str(uuid.uuid4())
    future = asyncio.Future()

    # Add request to queue
    pending = PendingRequest(
        request_id=request_id,
        prompt=request.prompt,
        max_length=request.max_length,
        temperature=request.temperature,
        top_p=request.top_p,
        future=future,
    )
    request_queue.append(pending)

    # Wait for the response
    try:
        response = await asyncio.wait_for(future, timeout=30.0)
        return response
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request processing timeout")

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "queue_size": len(request_queue),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
