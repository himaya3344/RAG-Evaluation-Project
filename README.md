# Renewable Energy RAG Evaluation System

An evaluation-focused Retrieval-Augmented Generation (RAG) application that answers questions using trusted renewable energy reports and evaluates retrieval performance, answer quality, and potential hallucinations.

## 1. Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system using renewable energy reports published by the International Energy Agency (IEA) and the International Renewable Energy Agency (IRENA).

Users can ask questions about renewable energy and receive answers generated using information retrieved from the selected PDF documents.

Unlike a basic LLM chatbot, this application retrieves relevant document content before generating an answer. It also evaluates the system's retrieval effectiveness, generation quality, and factual grounding.

## 2. Project Objectives

- Develop a document-based RAG application using renewable energy reports.
- Extract and process information from PDF documents.
- Divide extracted text into smaller chunks for efficient retrieval.
- Generate semantic embeddings and store them in a FAISS vector index.
- Retrieve relevant document sections based on user questions.
- Generate context-grounded answers using the Gemini API.
- Evaluate retrieval performance using Precision@5, Recall@5, and Mean Reciprocal Rank (MRR).
- Assess generated answers using faithfulness, context relevance, and answer correctness.
- Analyse potential hallucinations and retrieval failures.
- Present evaluation results through an interactive Streamlit dashboard.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Google Gemini API | LLM-based answer generation |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Sentence embedding model |
| FAISS | Vector similarity search |
| PyMuPDF | PDF text extraction |
| Pandas | Data processing and evaluation |
| NumPy | Numerical operations |
| Matplotlib | Evaluation visualisations |

## 4. System Architecture

The application follows a document-processing, retrieval, generation, and evaluation workflow.

### RAG Workflow

1. **Document Collection:** Collect renewable energy reports in PDF format.
2. **Text Extraction:** Extract text and page information using PyMuPDF.
3. **Text Chunking:** Divide extracted text into smaller chunks.
4. **Embedding Generation:** Convert text chunks into numerical vector representations using Sentence Transformers.
5. **Vector Storage:** Store embeddings in a FAISS index.
6. **Question Processing:** Accept a user's question through the Streamlit interface.
7. **Information Retrieval:** Retrieve relevant document chunks using semantic similarity.
8. **Answer Generation:** Provide retrieved context to the Gemini model to generate a grounded response.
9. **Evaluation:** Assess retrieval quality, answer quality, and potential hallucinations.

### Architecture Diagram

```mermaid
flowchart TD
    A[Renewable Energy PDF Reports] --> B[PDF Text Extraction]
    B --> C[Text Chunking]
    C --> D[Sentence Transformers]
    D --> E[FAISS Vector Index]

    F[User Question] --> G[Query Embedding]
    G --> H[Semantic Retrieval]
    E --> H

    H --> I[Retrieved Context]
    I --> J[Gemini LLM]
    J --> K[Generated Answer]

    H --> L[Retrieval Evaluation]
    K --> M[Generation Evaluation]
    K --> N[Hallucination Analysis]

    L --> O[Evaluation Dashboard]
    M --> O
    N --> O
```

## 5. Dataset and Document Sources

The project uses four PDF reports:

1. IEA Renewables 2025
2. IRENA Renewable Capacity Statistics 2025
3. IRENA Renewable Capacity Highlights 2025
4. IEA Renewables 2024

These documents provide information about renewable energy technologies, renewable energy capacity, and related statistics and forecasts.

## 6. Project Structure

```text
RAG_Evaluation_Project/
│
├── documents/
│   ├── DOC01_IEA_Renewables_2025.pdf
│   ├── DOC02_IRENA_Capacity_Statistics_2025.pdf
│   ├── DOC03_IRENA_Capacity_Highlights_2025.pdf
│   └── DOC04_IEA_Renewables_2024.pdf
│
├── data/
│   ├── document_sources.csv
│   ├── extracted_documents.json
│   ├── chunks.json
│   ├── faiss.index
│   ├── metadata.pkl
│   └── test_questions.json
│
├── src/
│   ├── document_processor.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── generator.py
│   ├── evaluation.py
│   ├── generation_evaluation.py
│   ├── failure_analysis.py
│   ├── visualize_results.py
│   └── collect_retrieved_context.py
│
├── results/
│   ├── charts/
│   ├── retrieval_results.csv
│   ├── generation_review.csv
│   ├── generation_review_with_context.csv
│   └── failure_analysis.csv
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 7. Evaluation Methodology

The project evaluates the RAG system using retrieval and generation evaluation methods.

### 7.1 Retrieval Evaluation

Retrieval performance is measured using:

- **Precision@5:** Measures the proportion of relevant documents among the top five retrieved document positions.
- **Recall@5:** Measures how many of the expected relevant documents were successfully retrieved within the top five unique document results.
- **Mean Reciprocal Rank (MRR):** Measures how highly the first relevant document appears in the retrieval results.

The evaluation uses unique document-level results. Precision@5 uses a fixed denominator of five, even though the document collection contains four unique source documents.

### 7.2 Generation Evaluation

Generated answers are manually assessed using three criteria:

- **Faithfulness:** Measures whether the generated answer is supported by the retrieved context.
- **Context Relevance:** Measures whether the retrieved information is relevant to the question.
- **Answer Correctness:** Measures whether the answer correctly addresses the question.

Each criterion is scored on a scale of 1 to 5.

### 7.3 Hallucination Analysis

Hallucination analysis examines factual claims in generated answers.

The hallucination rate is calculated as:

Hallucination Rate (%) = (Unsupported Claims / Total Factual Claims) × 100

An unsupported claim is a factual statement that cannot be supported by the retrieved context.

Incomplete answers and retrieval failures are not automatically classified as hallucinations.

## 8. Evaluation Results

The system was evaluated using eight test questions.

### 8.1 Retrieval Performance

Average retrieval results across the five questions with expected relevant source documents:

| Metric | Average Result |
|---|---:|
| Precision@5 | 0.32 |
| Recall@5 | 0.80 |
| MRR | 0.60 |

**Interpretation:**

The system achieved a Recall@5 of 0.80, indicating that it retrieved a substantial proportion of the expected relevant documents. However, Precision@5 of 0.32 indicates that retrieval precision still has room for improvement.

Q02 was identified as a retrieval failure because the expected relevant documents were not successfully retrieved.

### 8.2 Generation Evaluation

Average manual evaluation scores:

| Evaluation Criterion | Average Score |
|---|---:|
| Faithfulness | 4.88 / 5 |
| Context Relevance | 4.63 / 5 |
| Answer Correctness | 4.25 / 5 |

**Interpretation:**

The results indicate that generated answers were generally faithful to the retrieved context. However, answer correctness was comparatively lower, showing that grounded answers may still be incomplete or may not fully address the question.

### 8.3 Hallucination Analysis

| Metric | Result |
|---|---:|
| Test questions reviewed | 8 |
| Total factual claims | 33 |
| Unsupported claims | 0 |
| Aggregate hallucination rate | 0% |

**Interpretation:**

No unsupported factual claims were identified during the manual review of the eight test questions.

This result applies only to the evaluated test set and does not guarantee that the system will never generate hallucinations.

## 9. Streamlit Application

The application provides an interactive interface with four main sections:

1. **Ask RAG Assistant:** Allows users to submit questions and receive answers based on retrieved renewable energy documents.
2. **Evaluation Dashboard:** Presents retrieval and generation evaluation results through metrics and visualisations.
3. **Failure Analysis:** Displays retrieval failures and potential hallucination analysis.
4. **Dataset and Sources:** Provides information about the documents and evaluation dataset.

## 10. Installation and Execution

### Prerequisites

- Python 3.10 or later
- Git
- Google Gemini API key

### Step 1: Clone the repository

```bash
git clone https://github.com/himaya3344/RAG-Evaluation-Project.git
```

### Step 2: Navigate to the project directory

```bash
cd RAG-Evaluation-Project
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure the Gemini API key

Create a `.env` file in the project root and add your Gemini API key using the environment variable name expected by `src/generator.py`.

Keep your actual API key private. Never upload the `.env` file to GitHub.

### Step 7: Run the application

```bash
streamlit run app.py
```

The Streamlit application will open in your web browser.

**Note:** The repository includes the processed document data, FAISS index, and metadata used by the application. The embedding model may be downloaded automatically when required.

## 11. Future Improvements

- Improve retrieval precision through better chunking and retrieval strategies.
- Experiment with reranking techniques.
- Expand the renewable energy document collection.
- Increase the size and diversity of the evaluation dataset.
- Automate parts of the generation evaluation process.
- Introduce additional evaluation metrics.
- Improve answer completeness and handling of partially available information.

## 12. Limitations

- The evaluation dataset contains only eight test questions.
- Generation evaluation is based on manual assessment.
- Retrieval performance depends on document quality, chunking, and embedding similarity.
- A zero hallucination rate on the current test set does not guarantee zero hallucinations in future queries.
- The application depends on access to the Gemini API for answer generation.

## 13. Author

**Himaya Rathnayaka**

BSc (Hons) in Information Technology – Data Science

GitHub: [@himaya3344](https://github.com/himaya3344)

## 14. Repository

[Renewable Energy RAG Evaluation System – GitHub](https://github.com/himaya3344/RAG-Evaluation-Project)

---

*Developed as an academic project to implement and evaluate a Retrieval-Augmented Generation system using renewable energy reports.*