"""
Continuous Batching LLM Server - Processes requests with different sequence lengths
Uses token-level scheduling for better GPU utilization
"""
import torch
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict
import uuid
from dataclasses import dataclass, field
import heapq
from collections import defaultdict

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
class SequenceState:
    """Tracks the generation state of a single sequence"""
    request_id: str
    prompt: str
    max_length: int
    temperature: float
    top_p: float

    # Generation state
    input_ids: torch.Tensor = field(default=None)
    attention_mask: torch.Tensor = field(default=None)
    past_key_values = field(default=None)
    generated_ids: List[int] = field(default_factory=list)
    tokens_generated: int = 0
    is_finished: bool = False
    future: asyncio.Future = field(default=None)

# Global state
model = None
tokenizer = None
device = None
active_sequences: Dict[str, SequenceState] = {}
pending_requests = asyncio.Queue()
max_batch_tokens = 8192
max_batch_size = 32

@app.on_event("startup")
async def load_model():
    global model, tokenizer, device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "gpt2"

    print(f"Loading model {model_name} on device {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded successfully")

    # Start the continuous batching processing loop
    asyncio.create_task(continuous_batching_loop())

async def continuous_batching_loop():
    """Continuously processes sequences with token-level scheduling"""
    global active_sequences, pending_requests

    while True:
        # Add new requests to active sequences
        while not pending_requests.empty():
            try:
                seq_state = pending_requests.get_nowait()
                active_sequences[seq_state.request_id] = seq_state
            except asyncio.QueueEmpty:
                break

        if active_sequences:
            # Remove finished sequences
            finished_ids = [
                req_id for req_id, seq in active_sequences.items()
                if seq.is_finished
            ]
            for req_id in finished_ids:
                seq = active_sequences.pop(req_id)
                # Set result in future
                response = GenerationResponse(
                    request_id=seq.request_id,
                    prompt=seq.prompt,
                    generated_text=tokenizer.decode(seq.generated_ids, skip_special_tokens=True),
                    tokens_generated=seq.tokens_generated,
                )
                seq.future.set_result(response)

            # Process one iteration for all active sequences
            if active_sequences:
                await generation_step()
        else:
            await asyncio.sleep(0.001)

async def generation_step():
    """Perform one generation step for active sequences"""
    if not active_sequences:
        return

    sequences = list(active_sequences.values())

    # Prepare batch - pad all sequences to the same length
    batch_input_ids = []
    batch_attention_masks = []
    sequence_indices = []

    for seq in sequences:
        if not seq.is_finished:
            batch_input_ids.append(seq.input_ids[0])
            batch_attention_masks.append(seq.attention_mask[0])
            sequence_indices.append(sequences.index(seq))

    if not batch_input_ids:
        return

    # Pad sequences in the batch
    max_len = max(ids.shape[0] for ids in batch_input_ids)
    padded_input_ids = []
    padded_masks = []

    for ids, mask in zip(batch_input_ids, batch_attention_masks):
        pad_len = max_len - ids.shape[0]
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

    # Stack into batch
    batch_input_ids = torch.stack(padded_input_ids).to(device)
    batch_attention_masks = torch.stack(padded_masks).to(device)

    # Generate next token
    with torch.no_grad():
        outputs = model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_masks,
            return_dict=True,
        )

    # Sample next tokens
    logits = outputs.logits[:, -1, :]

    # Apply temperature
    for i, seq in enumerate(sequences):
        if not seq.is_finished:
            seq_logits = logits[i] / seq.temperature
            probs = torch.softmax(seq_logits, dim=-1)

            # Top-p sampling
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumsum_probs > seq.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            sorted_probs[sorted_indices_to_remove] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()

            next_token = sorted_indices[torch.multinomial(sorted_probs, 1)].item()

            # Update sequence
            seq.input_ids = torch.cat([
                seq.input_ids,
                torch.tensor([[next_token]], device=device)
            ])
            seq.attention_mask = torch.cat([
                seq.attention_mask,
                torch.ones((1, 1), device=device)
            ])
            seq.generated_ids.append(next_token)
            seq.tokens_generated += 1

            # Check if finished
            if next_token == tokenizer.eos_token_id or seq.tokens_generated >= seq.max_length:
                seq.is_finished = True

async def initialize_sequence(seq_state: SequenceState):
    """Initialize a new sequence"""
    input_ids = tokenizer.encode(seq_state.prompt, return_tensors="pt").to(device)
    seq_state.input_ids = input_ids
    seq_state.attention_mask = torch.ones_like(input_ids)
    return seq_state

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

    # Initialize the sequence
    await initialize_sequence(seq_state)

    # Add to pending queue
    await pending_requests.put(seq_state)

    # Wait for response
    try:
        response = await asyncio.wait_for(future, timeout=60.0)
        return response
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request processing timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "active_sequences": len(active_sequences),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
