import faiss
import numpy as np

# Load embeddings
embeddings = np.load("embeddings.npy")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index
faiss.write_index(index, "faiss_index.faiss")
print("✅ FAISS index saved to faiss_index.faiss")