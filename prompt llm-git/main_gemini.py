import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import json
import faiss
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import streamlit as st

# Initialize Gemini
genai.configure(api_key='x')  

# Load data (JSON knowledge base)
with open('data/prompt_knowledge_base.json') as f:
    knowledge_base = json.load(f)

# Load FAISS index and embedding model
index = faiss.read_index("embeddings/faiss_index.faiss")
model = SentenceTransformer('all-MiniLM-L6-v2')

def retrieve_prompt_techniques(query, top_k=2):
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    return [knowledge_base[i] for i in indices[0]]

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

def call_gemini(prompt, model='gemini-pro'):
    try:
        llm = genai.GenerativeModel(model)
        response = llm.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error using Gemini: {e}"

if __name__ == "__main__":
    try:
        print("Enter your raw prompt:")
        raw_prompt = input("> ")

        techniques = retrieve_prompt_techniques(raw_prompt)
        llm_input = construct_llm_input(raw_prompt, techniques)

        print("\nGenerating optimized prompt using Gemini...")
        optimized_prompt = call_gemini(llm_input)

        print("\nOptimized Prompt:\n")
        print(optimized_prompt)

    except Exception as e:
        print("Something went wrong:", e)

st.set_page_config(page_title="Prompt Optimizer", page_icon="✨", layout="wide")
st.title("Prompt Optimizer")

st.markdown("""
This app helps you **optimize raw prompts** using prompt engineering techniques from your knowledge base and Google's Gemini model.
""")

raw_prompt = st.text_area("Enter your raw prompt:", height=150, placeholder="Type your prompt here...")

if st.button("Optimize Prompt", type="primary"):
    if raw_prompt.strip():
        with st.spinner("🔍 Retrieving techniques and generating optimized prompt..."):
            techniques = retrieve_prompt_techniques(raw_prompt)
            llm_input = construct_llm_input(raw_prompt, techniques)
            optimized_prompt = call_gemini(llm_input)

        st.subheader("Optimized Prompt: ")
        st.code(optimized_prompt, language="markdown")

        with st.expander("View Retrieved Techniques"):
            for t in techniques:
                st.markdown(f"**{t['title']}**: {t['content']}")
    else:
        st.warning("⚠️ Please enter a prompt before optimizing.")