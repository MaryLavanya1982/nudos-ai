from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from sentence_transformers import SentenceTransformer
import requests

from database import SessionLocal, engine, Base
from models import Memory
import os

app = FastAPI()

# Create tables
Base.metadata.create_all(bind=engine)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# HuggingFace free inference API
API_TOKEN = os.getenv("HF_API_KEY")

def query_hf_model(prompt: str):
    API_URL = "https://api-inference.huggingface.co/v1/engines/gpt2/completions"  # free small model
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    response = requests.post(API_URL, headers=headers, json={"inputs": prompt})
    result = response.json()
    if isinstance(result, list) and "generated_text" in result[0]:
        return result[0]["generated_text"]
    elif isinstance(result, dict) and "error" in result:
        return f"Error: {result['error']}"
    else:
        return str(result)

# -----------------------------
# Pydantic models
# -----------------------------
class MemoryInput(BaseModel):
    content: str

class QuestionInput(BaseModel):
    question: str

# -----------------------------
# POST /memory
# -----------------------------
@app.post("/memory")
def add_memory(memory: MemoryInput):
    db = SessionLocal()
    embedding = model.encode(memory.content, convert_to_numpy=True).astype('float32')
    
    db_memory = Memory(
        content=memory.content,
        embedding=embedding.tobytes()
    )
    
    db.add(db_memory)
    db.commit()
    db.close()

    return {"message": "Memory stored successfully"}

# -----------------------------
# GET /memories
# -----------------------------
@app.get("/memories")
def get_memories():
    db = SessionLocal()
    memories = db.query(Memory).all()
    db.close()
    return [{"id": m.id, "content": m.content} for m in memories]

# -----------------------------
# GET /search
# -----------------------------
@app.get("/search")
def search_memory(query: str):
    db = SessionLocal()
    memories = db.query(Memory).all()
    query_embedding = model.encode(query)
    
    best_memory = None
    best_score = -1
    for memory in memories:
        memory_embedding = np.frombuffer(memory.embedding, dtype=np.float32)
        score = np.dot(query_embedding, memory_embedding)
        if score > best_score:
            best_score = score
            best_memory = memory
    db.close()

    if best_memory:
        return {"memory": best_memory.content}
    return {"memory": None}

# -----------------------------
# POST /ask
# -----------------------------
@app.post("/ask")
def ask_ai(input: QuestionInput):
    db = SessionLocal()
    memories = db.query(Memory).all()
    query_embedding = model.encode(input.question)
    
    best_memory = None
    best_score = -1
    for memory in memories:
        memory_embedding = np.frombuffer(memory.embedding, dtype=np.float32)
        score = np.dot(query_embedding, memory_embedding)
        if score > best_score:
            best_score = score
            best_memory = memory
    db.close()

    context = best_memory.content if best_memory else ""
    prompt = f"Memory context: {context}\nQuestion: {input.question}"
    answer = query_hf_model(prompt)

    return {"answer": answer}