
import os
import sys
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

# ----------------------------------
# Project paths and imports
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHART_DIR = os.path.join(RESULTS_DIR, "charts")

sys.path.insert(0, BASE_DIR)

from src.generator import generate_answer


# ----------------------------------
# Page configuration
# ----------------------------------

st.set_page_config(
    page_title="Renewable Energy RAG Evaluation",
    page_icon="🌱",
    layout="wide"
)


# ----------------------------------
# Custom Dashboard Styling
# ----------------------------------

st.markdown("""
<style>

/* Hide sidebar */
[data-testid="stSidebar"] {
    display: none;
}

[data-testid="collapsedControl"] {
    display: none;
}

/* Main content area */
.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Main title */
h1 {
    font-size: 1.8rem !important;
}

/* Section headings */
h2 {
    font-size: 1.35rem !important;
}

/* Subheadings */
h3 {
    font-size: 1.1rem !important;
}

/* Normal text */
p, label {
    font-size: 0.9rem;
}

/* Metric values */
[data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    font-size: 0.85rem !important;
}

/* Buttons */
.stButton button {
    font-size: 0.9rem;
    padding: 0.4rem 1rem;
}

/* Navigation links */
.nav-link {
    padding: 10px !important;
    font-size: 14px !important;
}

/* Expanders */
[data-testid="stExpander"] {
    font-size: 0.9rem;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# Header
# ----------------------------------

st.title("🌱 Renewable Energy RAG Assistant")

st.caption(
    "Retrieval-Augmented Generation System "
    "with Performance Evaluation"
)


# ----------------------------------
# Helper functions
# ----------------------------------

def load_csv(filename):

    path = os.path.join(RESULTS_DIR, filename)

    if os.path.exists(path):
        return pd.read_csv(path)

    return pd.DataFrame()


def show_chart(filename, title):

    path = os.path.join(CHART_DIR, filename)

    if os.path.exists(path):

        st.subheader(title)
        st.image(path, width=750)

    else:
        st.info(f"{filename} is not available yet.")


# ----------------------------------
# Navigation Bar
# ----------------------------------

page = option_menu(
    menu_title=None,

    options=[
        "Ask RAG Assistant",
        "Evaluation Dashboard",
        "Failure Analysis",
        "Dataset and Sources"
    ],

    icons=[
        "chat-dots",
        "bar-chart-line",
        "exclamation-triangle",
        "database"
    ],

    default_index=0,
    orientation="horizontal",

    styles={
        "container": {
            "padding": "5px",
            "background-color": "#F0F2F6",
            "border-radius": "10px",
        },

        "icon": {
            "color": "#087F8C",
            "font-size": "18px",
        },

        "nav-link": {
            "font-size": "14px",
            "text-align": "center",
            "margin": "3px",
            "padding": "10px",
            "color": "#263238",
            "background-color": "#F0F2F6",
            "--hover-color": "#DCEFEB",
        },

        "nav-link-selected": {
            "background-color": "#087F8C",
            "color": "#FFFFFF",
            "font-weight": "bold",
        },
    }
)


# ==================================
# PAGE 1: RAG ASSISTANT
# ==================================

if page == "Ask RAG Assistant":

    st.header("Ask a Question")

    question = st.text_area(
        "Enter your renewable energy question:",

        placeholder=(
            "Example: How much renewable energy "
            "capacity was added globally in 2024?"
        ),

        height=100
    )

    if st.button("Generate Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving documents and generating answer..."
            ):

                try:

                    result = generate_answer(question)

                    st.subheader("Generated Answer")
                    st.markdown(result["answer"])

                    st.subheader("Retrieved Sources")

                    sources = result["retrieved_documents"]

                    if sources:

                        for source in sources:

                            with st.expander(
                                f'{source["document_id"]} | '
                                f'Page {source["page_number"]}'
                            ):

                                st.write(
                                    "Filename:",
                                    source["filename"]
                                )

                                st.write(
                                    "Similarity Score:",
                                    round(source["score"], 4)
                                )

                                st.write("Retrieved Text:")
                                st.write(source["content"])

                    else:

                        st.warning(
                            "No relevant sources were retrieved."
                        )

                except Exception as error:

                    st.error(f"An error occurred: {error}")


# ==================================
# PAGE 2: EVALUATION DASHBOARD
# ==================================

elif page == "Evaluation Dashboard":

    st.header("RAG Performance Evaluation")

    retrieval = load_csv("retrieval_results.csv")
    generation = load_csv("generation_review.csv")

    if retrieval.empty or generation.empty:

        st.warning(
            "Evaluation files are missing. "
            "Run the evaluation scripts first."
        )

    else:

        # Retrieval metrics

        for col in [
            "precision_at_5",
            "recall_at_5",
            "mrr"
        ]:

            retrieval[col] = pd.to_numeric(
                retrieval[col],
                errors="coerce"
            )

        available_retrieval = retrieval[
            retrieval["answer_type"] != "unavailable"
        ]

        precision = available_retrieval[
            "precision_at_5"
        ].mean()

        recall = available_retrieval[
            "recall_at_5"
        ].mean()

        mrr = available_retrieval["mrr"].mean()

        st.subheader("Retrieval Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Precision@5",
            f"{precision:.3f}" if pd.notna(precision) else "N/A"
        )

        col2.metric(
            "Recall@5",
            f"{recall:.3f}" if pd.notna(recall) else "N/A"
        )

        col3.metric(
            "MRR",
            f"{mrr:.3f}" if pd.notna(mrr) else "N/A"
        )

        st.caption(
            "Unavailable questions are excluded from retrieval metrics."
        )

        show_chart(
            "retrieval_performance.png",
            "Original Retrieval Performance"
        )

        show_chart(
            "question_retrieval.png",
            "Question-wise Retrieval Performance"
        )

        st.divider()

        # Generation metrics

        st.subheader("Generation Metrics")

        score_columns = [
            "faithfulness_1_to_5",
            "context_relevance_1_to_5",
            "answer_correctness_1_to_5"
        ]

        for col in score_columns:

            generation[col] = pd.to_numeric(
                generation[col],
                errors="coerce"
            )

        averages = generation[score_columns].mean()

        gen_col1, gen_col2, gen_col3 = st.columns(3)

        gen_col1.metric(
            "Faithfulness",
            f'{averages["faithfulness_1_to_5"]:.2f}/5'
            if pd.notna(averages["faithfulness_1_to_5"])
            else "N/A"
        )

        gen_col2.metric(
            "Context Relevance",
            f'{averages["context_relevance_1_to_5"]:.2f}/5'
            if pd.notna(averages["context_relevance_1_to_5"])
            else "N/A"
        )

        gen_col3.metric(
            "Answer Correctness",
            f'{averages["answer_correctness_1_to_5"]:.2f}/5'
            if pd.notna(averages["answer_correctness_1_to_5"])
            else "N/A"
        )

        show_chart(
            "generation_performance.png",
            "Generation Performance"
        )

        show_chart(
            "hallucination_rate.png",
            "Hallucination Rate"
        )

        st.subheader("Retrieval Evaluation Details")

        st.dataframe(
            retrieval,
            use_container_width=True
        )


# ==================================
# PAGE 3: FAILURE ANALYSIS
# ==================================

elif page == "Failure Analysis":

    st.header("RAG Failure Analysis")

    failure = load_csv("failure_analysis.csv")

    if failure.empty:

        st.warning(
            "Failure analysis data is not available."
        )

    else:

        counts = failure[
            "failure_classification"
        ].value_counts()

        st.subheader("Classification Summary")

        st.bar_chart(counts)

        show_chart(
            "failure_analysis.png",
            "Failure Classification Chart"
        )

        st.subheader("Question-wise Results")

        st.dataframe(
            failure,
            use_container_width=True
        )

        st.subheader("Interpretation")

        st.markdown("""
        - **Successful Answer:** Relevant information was retrieved
          and the answer was assessed as correct.

        - **Successful Partial Answer:** The system answered the
          available part of a question.

        - **Successful Abstention:** The system identified missing
          information instead of inventing an answer.

        - **Retrieval Failure:** Expected documents were not found.

        - **Generation Failure:** The generated answer was incorrect
          despite relevant information being available.

        - **Needs Manual Review:** Further human verification is needed.
        """)


# ==================================
# PAGE 4: DATASET AND SOURCES
# ==================================

elif page == "Dataset and Sources":

    st.header("Dataset and Document Sources")

    source_path = os.path.join(
        BASE_DIR,
        "data",
        "document_sources.csv"
    )

    question_path = os.path.join(
        BASE_DIR,
        "data",
        "test_questions.json"
    )

    if os.path.exists(source_path):

        st.subheader("PDF Documents")

        sources = pd.read_csv(source_path)

        st.dataframe(
            sources,
            use_container_width=True
        )

    if os.path.exists(question_path):

        st.subheader("Evaluation Questions")

        questions = pd.read_json(question_path)

        st.dataframe(
            questions,
            use_container_width=True
        )

    st.subheader("Technology Stack")

    st.markdown("""
    - Python: Main programming language
    - PyMuPDF: PDF text extraction
    - Sentence Transformers: Text embeddings
    - FAISS: Similarity-based document retrieval
    - Gemini API: Answer generation
    - Pandas: Evaluation and data processing
    - Matplotlib: Performance visualizations
    - Streamlit: User interface
    """)


# ----------------------------------
# Footer
# ----------------------------------

st.divider()

st.caption(
    "Renewable Energy RAG Evaluation Project | "
    "Academic Demonstration"
)
