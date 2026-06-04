from fastapi import FastAPI
from pydantic import BaseModel
from inference import load_model, generate

app = FastAPI()
model, tokenizer = load_model()

class ChatRequest(BaseModel):
    prompt: str

class ChatResponse(BaseModel):
    response: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    response = generate(request.prompt, model, tokenizer)
    return ChatResponse(response=response)