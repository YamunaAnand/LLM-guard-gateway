import os
import time
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="LLM Guard Gateway",
    description="Low-latency AI Security & Prompt Injection Firewall",
    version="0.1.0",
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    user_id: str = Field(default="anonymous")


class ChatResponse(BaseModel):
    status: str
    response: str
    latency_ms: float


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "llm-guard-gateway"}


@app.post("/v1/chat", response_model=ChatResponse)
async def chat_proxy(payload: ChatRequest):
    start_time = time.perf_counter()

    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": payload.prompt}],
        "temperature": 0.7,
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        upstream = await client.post(GROQ_URL, headers=headers, json=body)

    if upstream.status_code != 200:
        raise HTTPException(status_code=upstream.status_code, detail="Upstream LLM error")

    data = upstream.json()
    reply_text = data["choices"][0]["message"]["content"]
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return ChatResponse(
        status="allowed",
        response=reply_text,
        latency_ms=elapsed_ms,
    )