
import os
import json
import pandas as pd

from generator import retrieve

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "test_questions.json")
REVIEW_FILE = os.path.join(BASE_DIR, "results", "generation_review.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "results", "generation_review_with_context.csv")

with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

# Read existing human-reviewed results.
df = pd.read_csv(REVIEW_FILE, keep_default_na=False)

context_records = []

for item in questions:
    print("Retrieving context for", item["question_id"])

    sources = retrieve(item["question"], k=5)

    passages = []
    for source in sources:
        passages.append(
            f"Document: {source['filename']}\n"
            f"Page: {source['page_number']}\n"
            f"Similarity score: {source['score']:.4f}\n"
            f"Content:\n{source['content']}"
        )

    context_records.append({
        "question_id": item["question_id"],
        "retrieved_context": "\n\n---\n\n".join(passages)
    })

context_df = pd.DataFrame(context_records)

# Merge context without replacing existing answers or manual scores.
df = df.drop(columns=["retrieved_context"], errors="ignore")
df = df.merge(context_df, on="question_id", how="left")

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nRetrieved context saved successfully!")
print("Output:", OUTPUT_FILE)
print("Existing answers and manual scores have been preserved.")
