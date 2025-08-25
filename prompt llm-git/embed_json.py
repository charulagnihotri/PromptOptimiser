import json
from sentence_transformers import SentenceTransformer
import numpy as np

# Load data
with open('prompt_knowledge_base.json', 'r') as f:
    data = json.load(f)

model = SentenceTransformer('all-MiniLM-L6-v2')  # light embedding model + can run without GPU
# Embed content
texts = [entry['content'] for entry in data]
embeddings = model.encode(texts, convert_to_numpy=True)

# Save embeddings to file 
np.save("embeddings.npy", embeddings)

print(f"✅ Embedded {len(embeddings)} entries")