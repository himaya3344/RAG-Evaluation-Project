
import os
import pickle
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(BASE_DIR, ".env"))

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key)

INDEX_FILE = os.path.join(BASE_DIR, "data", "faiss.index")
METADATA_FILE = os.path.join(BASE_DIR, "data", "metadata.pkl")

index = faiss.read_index(INDEX_FILE)

with open(METADATA_FILE, "rb") as file:
    chunks = pickle.load(file)

model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve(question, k=5):

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "score": float(score),
            **chunks[idx]
        })

    return results


def generate_answer(question):

    results = retrieve(question)

    context = "\n\n".join(
        f"Source: {item['filename']}, Page: {item['page_number']}\n"
        f"{item['content']}"
        for item in results
    )

    prompt = f"""
You are a document-based renewable energy assistant.

Answer using ONLY the supplied context.

Rules:
1. Do not invent information.
2. If information is missing, clearly say so.
3. If information is partially available, explain what is
   available and what is missing.
4. If sources disagree, identify both sources and explain
   the disagreement.
5. Cite document names and page numbers.
6. Never pretend that unsupported information is verified.

Context:
{context}

Question:
{question}

Provide a clear answer:
"""

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

    return {
        "question": question,
        "answer": response.text,
        "retrieved_documents": results
    }


if __name__ == "__main__":

    question = input("Enter your question: ")

    result = generate_answer(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nRETRIEVED SOURCES:")

    for item in result["retrieved_documents"]:
        print(
            item["filename"],
            "| Page:", item["page_number"],
            "| Score:", round(item["score"], 3)
        )
