
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(BASE_DIR, "data", "extracted_documents.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "chunks.json")

CHUNK_SIZE = 500
OVERLAP = 50

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

all_chunks = []
chunk_id = 1

for document in documents:

    words = document["content"].split()

    start = 0

    while start < len(words):

        end = start + CHUNK_SIZE
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunk = {
            "chunk_id": f"CHUNK_{chunk_id:05d}",
            "document_id": document["document_id"],
            "filename": document["filename"],
            "page_number": document["page_number"],
            "content": " ".join(chunk_words)
        }

        all_chunks.append(chunk)
        chunk_id += 1

        start += CHUNK_SIZE - OVERLAP

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, indent=4, ensure_ascii=False)

print("CHUNKING COMPLETED")
print("Total chunks:", len(all_chunks))
print("Saved to:", OUTPUT_FILE)
