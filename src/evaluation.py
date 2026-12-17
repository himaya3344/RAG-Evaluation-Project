
import json
import os
import pandas as pd

from generator import retrieve

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "test_questions.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "results", "retrieval_results.csv")

K = 5


def calculate_metrics(retrieved_docs, expected_docs, k=K):

    # Get unique document IDs in retrieval order.
    unique_docs = []

    for doc in retrieved_docs:
        doc_id = doc["document_id"]

        if doc_id not in unique_docs:
            unique_docs.append(doc_id)

    top_k = unique_docs[:k]

    relevant_found = sum(
        1 for doc in top_k if doc in expected_docs
    )

    # Precision@K: relevant documents among the top K positions.
    
def calculate_metrics(retrieved_docs, expected_docs, k=K):

    # Get unique retrieved document IDs in ranking order.
    unique_docs = []

    for doc in retrieved_docs:
        doc_id = doc["document_id"]

        if doc_id not in unique_docs:
            unique_docs.append(doc_id)

    # Remove duplicate expected document IDs.
    expected_docs = list(dict.fromkeys(expected_docs))

    top_k = unique_docs[:k]

    relevant_found = sum(
        1 for doc in top_k if doc in expected_docs
    )

    # Standard fixed-cutoff Precision@K.
    precision = relevant_found / k

    # Recall@K.
    recall = (
        relevant_found / len(expected_docs)
        if expected_docs else None
    )

    # Mean Reciprocal Rank.
    reciprocal_rank = 0

    for rank, doc in enumerate(top_k, start=1):
        if doc in expected_docs:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank, top_k


    # Recall@K: relevant documents retrieved / all expected documents.
    recall = (
        relevant_found / len(expected_docs)
        if expected_docs else None
    )

    # Reciprocal rank of the first relevant document.
    reciprocal_rank = 0

    for rank, doc in enumerate(top_k, start=1):
        if doc in expected_docs:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank, top_k


with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

results = []

for item in questions:

    question_id = item["question_id"]
    answer_type = item["answer_type"].strip().lower()
    expected_docs = item["expected_documents"]

    print("\nEvaluating:", question_id)

    # Retrieve 20 chunks, then evaluate the unique documents.
    retrieved = retrieve(item["question"], k=20)

    # Keep retrieved documents for analysis, even for unavailable questions.
    unique_docs = list(dict.fromkeys(
        doc["document_id"] for doc in retrieved
    ))

    if answer_type == "unavailable" or not expected_docs:

        precision = None
        recall = None
        mrr = None
        top_docs = unique_docs[:K]

        print("Unavailable question: retrieval metrics marked N/A.")

    else:

        precision, recall, mrr, top_docs = calculate_metrics(
            retrieved,
            expected_docs,
            K
        )

        print("Expected:", expected_docs)
        print("Retrieved:", top_docs)
        print("Precision@5:", precision)
        print("Recall@5:", recall)
        print("MRR:", mrr)

    results.append({
        "question_id": question_id,
        "question": item["question"],
        "answer_type": answer_type,
        "expected_documents": ", ".join(expected_docs),
        "retrieved_documents": ", ".join(top_docs),
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr": mrr
    })


df = pd.DataFrame(results)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nRetrieval evaluation completed!")
print("Results saved to:", OUTPUT_FILE)
print("\nUnavailable questions were excluded from retrieval metrics.")
