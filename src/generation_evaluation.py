
import json
import os
import pandas as pd

from generator import generate_answer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "test_questions.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "results", "generation_review.csv")

with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

results = []

for item in questions:

    print("\n" + "=" * 60)
    print("Question:", item["question_id"])
    print(item["question"])

    try:
        result = generate_answer(item["question"])

        answer = result["answer"]

        sources = result["retrieved_documents"]

        source_names = []

        for source in sources:
            source_names.append(
                f'{source["document_id"]} '
                f'(Page {source["page_number"]})'
            )

        print("\nGenerated Answer:")
        print(answer)

        print("\nRetrieved Sources:")
        print(", ".join(source_names))

        results.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "answer_type": item["answer_type"],
            "generated_answer": answer,
            "retrieved_sources": "; ".join(source_names),
            "faithfulness_1_to_5": "",
            "context_relevance_1_to_5": "",
            "answer_correctness_1_to_5": "",
            "total_factual_claims": "",
            "unsupported_claims": "",
            "hallucination_rate_percent": "",
            "review_comments": ""
        })

    except Exception as error:
        print("Error:", error)

        results.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "answer_type": item["answer_type"],
            "generated_answer": f"ERROR: {error}",
            "retrieved_sources": "",
            "faithfulness_1_to_5": "",
            "context_relevance_1_to_5": "",
            "answer_correctness_1_to_5": "",
            "total_factual_claims": "",
            "unsupported_claims": "",
            "hallucination_rate_percent": "",
            "review_comments": ""
        })

df = pd.DataFrame(results)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nGeneration evaluation completed!")
print("Review file saved to:", OUTPUT_FILE)
