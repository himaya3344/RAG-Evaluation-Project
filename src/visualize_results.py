
import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHART_DIR = os.path.join(RESULTS_DIR, "charts")

os.makedirs(CHART_DIR, exist_ok=True)

# Load evaluation results
retrieval = pd.read_csv(
    os.path.join(RESULTS_DIR, "retrieval_results.csv")
)

generation = pd.read_csv(
    os.path.join(RESULTS_DIR, "generation_review.csv")
)

failure = pd.read_csv(
    os.path.join(RESULTS_DIR, "failure_analysis.csv")
)


# ---------------------------------
# Chart 1: Retrieval performance
# ---------------------------------

metrics = ["precision_at_5", "recall_at_5", "mrr"]

for metric in metrics:
    retrieval[metric] = pd.to_numeric(
        retrieval[metric], errors="coerce"
    )

# Exclude unavailable questions from retrieval averages.
available_retrieval = retrieval[
    retrieval["answer_type"] != "unavailable"
]

average_metrics = available_retrieval[metrics].mean()

plt.figure(figsize=(8, 5))
average_metrics.plot(kind="bar")

plt.title("Average RAG Retrieval Performance")
plt.ylabel("Score")
plt.xlabel("Evaluation Metrics")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "retrieval_performance.png")
)
plt.close()


# ---------------------------------
# Chart 2: Question-wise retrieval
# ---------------------------------

available_retrieval.set_index("question_id")[
    ["precision_at_5", "recall_at_5", "mrr"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Retrieval Performance by Question")
plt.ylabel("Score")
plt.xlabel("Question ID")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "question_retrieval.png")
)
plt.close()


# ---------------------------------
# Chart 3: Generation evaluation
# ---------------------------------

score_columns = [
    "faithfulness_1_to_5",
    "context_relevance_1_to_5",
    "answer_correctness_1_to_5"
]

for column in score_columns:
    generation[column] = pd.to_numeric(
        generation[column], errors="coerce"
    )

generation_averages = generation[score_columns].mean()

plt.figure(figsize=(9, 5))
generation_averages.plot(kind="bar")

plt.title("Average Generation Evaluation Scores")
plt.ylabel("Average Score (1–5)")
plt.xlabel("Evaluation Metrics")
plt.ylim(0, 5.5)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "generation_performance.png")
)
plt.close()


# ---------------------------------
# Chart 4: Failure classification
# ---------------------------------

failure_counts = failure[
    "failure_classification"
].value_counts()

plt.figure(figsize=(10, 6))
failure_counts.plot(kind="bar")

plt.title("RAG Failure Analysis")
plt.ylabel("Number of Questions")
plt.xlabel("Failure Classification")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "failure_analysis.png")
)
plt.close()



# ---------------------------------
# Chart 5: Hallucination rate
# ---------------------------------

if "hallucination_rate_percent" in generation.columns:

    hallucination = pd.to_numeric(
        generation["hallucination_rate_percent"],
        errors="coerce"
    )

    if hallucination.notna().any():

        plt.figure(figsize=(9, 5))

        plt.bar(
            generation["question_id"],
            hallucination
        )

        plt.title("Hallucination Rate by Question")
        plt.ylabel("Hallucination Rate (%)")
        plt.xlabel("Question ID")
        plt.ylim(0, 100)
        plt.tight_layout()

        plt.savefig(
            os.path.join(CHART_DIR, "hallucination_rate.png")
        )
        plt.close()

    else:
        print(
            "\nHallucination chart skipped: "
            "No verified hallucination rates are available yet."
        )

else:
    print(
        "\nHallucination chart skipped: "
        "Hallucination rate column is missing."
    )


# ---------------------------------
# Print evaluation summary
# ---------------------------------

print("\n" + "=" * 50)
print("RAG EVALUATION SUMMARY")
print("=" * 50)

print("\nAverage Retrieval Metrics:")
print(average_metrics.round(3))

print("\nAverage Generation Scores:")
print(generation_averages.round(2))

print("\nFailure Classification:")
print(failure_counts)

print("\nCharts saved in:")
print(CHART_DIR)

print("\nVisualization completed successfully!")
