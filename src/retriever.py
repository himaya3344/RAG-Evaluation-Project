
import json
import os
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHUNKS_FILE = os.path.join(BASE_DIR, "data", "chunks.json")
INDEX_FILE = os.path.join(BASE_DIR, "data", "faiss.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "metadata.pkl")

print("Loading chunks...")

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["content"] for chunk in chunks]

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = embeddings.astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Save index and metadata
faiss.write_index(index, INDEX_FILE)

with open(METADATA_FILE, "wb") as file:
    pickle.dump(chunks, file)

print("\nRETRIEVAL INDEX CREATED")
print("Total indexed chunks:", index.ntotal)
print("Embedding dimension:", dimension)
