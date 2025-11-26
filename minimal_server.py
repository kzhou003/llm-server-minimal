"""
Minimal LLM Server - Direct inference without batching
"""
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import asyncio

app = FastAPI()

class GenerationRequest(BaseModel):
    prompt: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.95

class GenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    tokens_generated: int

# Load model and tokenizer once at startup
model = None
tokenizer = None
device = None

@app.on_event("startup")
async def load_model():
    global model, tokenizer, device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "gpt2"  # Use a small model for testing

    print(f"Loading model {model_name} on device {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    print(f"Model loaded successfully")

@app.post("/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    """Generate text from a single prompt"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Tokenize input
        input_ids = tokenizer.encode(request.prompt, return_tensors="pt").to(device)

        # Generate
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=len(input_ids[0]) + request.max_length,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
        tokens_generated = output.shape[1] - input_ids.shape[1]

        return GenerationResponse(
            prompt=request.prompt,
            generated_text=generated_text,
            tokens_generated=tokens_generated,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
