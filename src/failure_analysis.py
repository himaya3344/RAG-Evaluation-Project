
import json
import os
import re
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "test_questions.json")
GENERATION_FILE = os.path.join(BASE_DIR, "results", "generation_review.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "results", "failure_analysis.csv")


def extract_document_ids(source_text):
    """Extract unique document IDs in their original order."""
    return list(dict.fromkeys(
        re.findall(r"DOC\d+", str(source_text))
    ))


def detect_abstention(answer):
    """Check whether the answer communicates missing information."""

    abstention_phrases = [
        "information is missing",
        "not available",
        "not provided",
        "cannot be determined",
        "cannot be confirmed",
        "does not provide",
        "do not provide",
        "insufficient information",
        "not enough information",
        "documents do not contain",
        "sources do not contain",
        "cannot be found in the documents",
        "not covered in the documents"
    ]

    answer = str(answer).lower()

    return any(
        phrase in answer for phrase in abstention_phrases
    )


def classify_failure(
    answer_type,
    relevant_found,
    correctness,
    faithfulness,
    unsupported,
    answer
):
    """Determine the main outcome of a RAG question."""

    answer_type = str(answer_type).strip().lower()

    # Unavailable questions should be evaluated for abstention.
    if answer_type == "unavailable":

        if pd.isna(correctness):
            return "Needs Manual Review"

        if detect_abstention(answer) and correctness >= 4:
            return "Successful Abstention"

        return "Generation Failure"

    # Expected documents were not retrieved.
    if not relevant_found:
        return "Retrieval Failure"

    # Manual review identified unsupported claims.
    if pd.notna(unsupported) and unsupported > 0:
        return "Potential Hallucination"

    # Missing correctness score.
    if pd.isna(correctness):
        return "Needs Manual Review"

    # Poor answer quality.
    if correctness <= 2:
        return "Generation Failure"

    # Good answer quality.
    if (
        correctness >= 4
        and pd.notna(faithfulness)
        and faithfulness >= 4
    ):

        if answer_type == "partially_available":
            return "Successful Partial Answer"

        return "Successful Answer"

    return "Needs Manual Review"


# --------------------------------------------------
# 1. Load expected document mapping
# --------------------------------------------------

with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

expected_mapping = {
    item["question_id"]: item["expected_documents"]
    for item in questions
}


# --------------------------------------------------
# 2. Load manually reviewed generation results
# --------------------------------------------------

df = pd.read_csv(
    GENERATION_FILE,
    keep_default_na=False
)

results = []


# --------------------------------------------------
# 3. Analyse each question
# --------------------------------------------------

for _, row in df.iterrows():

    question_id = row["question_id"]

    answer_type = str(row["answer_type"]).strip().lower()

    expected_docs = expected_mapping.get(question_id, [])

    retrieved_docs = extract_document_ids(
        row["retrieved_sources"]
    )

    relevant_found = [
        doc for doc in retrieved_docs
        if doc in expected_docs
    ]

    faithfulness = pd.to_numeric(
        row["faithfulness_1_to_5"], errors="coerce"
    )

    correctness = pd.to_numeric(
        row["answer_correctness_1_to_5"], errors="coerce"
    )

    unsupported = pd.to_numeric(
        row["unsupported_claims"], errors="coerce"
    )

    answer = str(row["generated_answer"])

    # Independent hallucination indicator.
    if pd.isna(unsupported):
        hallucination_flag = "Not Reviewed"

    elif unsupported > 0:
        hallucination_flag = "Yes"

    else:
        hallucination_flag = "No"

    # Main classification.
    classification = classify_failure(
        answer_type,
        relevant_found,
        correctness,
        faithfulness,
        unsupported,
        answer
    )

    # Retrieval status.
    if answer_type == "unavailable":
        retrieval_success = "Not Applicable"
    else:
        retrieval_success = (
            "Yes" if relevant_found else "No"
        )

    results.append({

        "question_id": question_id,

        "answer_type": answer_type,

        "expected_documents": ", ".join(expected_docs),

        "retrieved_documents": ", ".join(retrieved_docs),

        "relevant_documents_found": ", ".join(relevant_found),

        "retrieval_success": retrieval_success,

        "failure_classification": classification,

        "potential_hallucination": hallucination_flag,

        "faithfulness": row["faithfulness_1_to_5"],

        "answer_correctness": row["answer_correctness_1_to_5"],

        "unsupported_claims": row["unsupported_claims"],

        "review_comments": row["review_comments"]
    })


# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

result_df = pd.DataFrame(results)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 5. Display analysis summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("RAG FAILURE ANALYSIS")
print("=" * 55)

print("\nQuestion-wise analysis:")

for _, row in result_df.iterrows():

    print(
        f'{row["question_id"]}: '
        f'{row["failure_classification"]} '
        f'| Hallucination: {row["potential_hallucination"]}'
    )


print("\nClassification Summary:")

print(
    result_df["failure_classification"].value_counts()
)


print("\nHallucination Summary:")

print(
    result_df["potential_hallucination"].value_counts()
)


print("\nResults saved to:")
print(OUTPUT_FILE)
