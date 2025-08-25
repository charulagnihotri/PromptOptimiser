import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import json
import faiss
import numpy as np
import subprocess
from sentence_transformers import SentenceTransformer

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------
# ✅ FastAPI App Setup
# ---------------------------------------
app = FastAPI()

# Enable CORS so browser-based clients (like a Chrome extension) can connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to ["chrome-extension://<your-id>"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------
# ✅ Request Body Schema
# ---------------------------------------
class PromptRequest(BaseModel):
    prompt: str

# ---------------------------------------
# ✅ Load JSON Knowledge Base and FAISS
# ---------------------------------------
with open('data/prompt_knowledge_base.json') as f:
    knowledge_base = json.load(f)

index = faiss.read_index("embeddings/faiss_index.faiss")
model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------------------------------
# ✅ Retrieve Similar Prompt Techniques
# ---------------------------------------
def retrieve_prompt_techniques(query, top_k=2):
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    return [knowledge_base[i] for i in indices[0]]

# ---------------------------------------
# ✅ Construct Input for LLM
# ---------------------------------------
def construct_llm_input(user_prompt, techniques):
    formatted_techniques = "\n".join([
        f"- {t['title']}: {t['content']}" for t in techniques
    ])

    llm_prompt = f"""
You are an AI assistant trained to optimize and rewrite prompts using best practices from prompt engineering, especially Chain-of-Thought and related techniques.

Given:
1. A raw user prompt.

Your job:
- Rewrite the prompt using the techniques to improve structure, clarity, specificity, and reasoning.
- Maintain the original intent but make the prompt more effective for use with large language models (LLMs).
- Return only the improved version of the prompt.

Raw Prompt:
\"\"\"{user_prompt}\"\"\"

Relevant Techniques:
{formatted_techniques}

Improved Prompt:
"""
    return llm_prompt.strip()

# ---------------------------------------
# ✅ Call Ollama (LLaMA 3)
# ---------------------------------------
def call_ollama(prompt, model='llama3'):
    try:
        result = subprocess.run(
            ['ollama', 'run', model],
            input=prompt.encode('utf-8'),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        return result.stdout.decode('utf-8').strip()
    except Exception as e:
        return f"❌ Error using Ollama: {e}"

# ---------------------------------------
# ✅ API Route to Optimize Prompt
# ---------------------------------------
@app.post("/optimize")
def optimize_prompt(request: PromptRequest):
    raw_prompt = request.prompt
    techniques = retrieve_prompt_techniques(raw_prompt)
    llm_input = construct_llm_input(raw_prompt, techniques)
    optimized = call_ollama(llm_input, model='llama3')
    return {"optimized_prompt": optimized}