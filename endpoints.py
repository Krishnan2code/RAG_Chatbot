from fastapi import FastAPI
from chatbot import rag_pipeline

app = FastAPI()

@app.post("/ask")
async def ask_question(payload: dict):
    query = payload["query"]
    return {"answer": rag_pipeline(query)}
