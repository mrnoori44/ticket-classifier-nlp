# NLP-Based Ticket Classification and FAQ Retrieval System

## Project Overview

This project is an NLP-based customer support ticket classification system designed to automate the identification of customer inquiries and help users find relevant information from a predefined FAQ knowledge base.

The system combines **machine learning-based text classification** with **semantic search and retrieval-augmented techniques** to provide a more efficient approach to handling customer support requests.

It uses a trained classification pipeline to predict the intent behind an incoming ticket and a semantic retrieval component to identify relevant FAQ entries based on the meaning of the submitted query, rather than relying solely on exact keyword matching.

The project provides a REST API built with FastAPI and an interactive user interface developed with Streamlit, allowing users to interact with the underlying NLP components through a simple application.

## Key Features

### 1. Automated Ticket Classification

The system uses a supervised machine learning pipeline to identify the intent of incoming customer support messages.

Given a text-based inquiry, the classifier processes the input and predicts its corresponding intent category. The trained model is stored and loaded using Joblib, allowing predictions to be made without retraining the model every time the application starts.

The Banking77 dataset is included in the project for training and evaluation purposes.

### 2. Semantic FAQ Search

In addition to ticket classification, the system includes a semantic search component for retrieving relevant answers from a predefined FAQ knowledge base.

Unlike traditional keyword-based search, semantic search focuses on the contextual meaning of the input text.

This component uses:

- **Sentence Transformers:** To convert text queries and FAQ entries into dense vector embeddings.
- **FAISS:** To efficiently perform similarity searches over the stored FAQ embeddings.
- **Precomputed Embeddings:** To avoid unnecessary recomputation when the application starts.

When a user submits a query, the system generates its embedding and searches for semantically similar FAQ entries using the FAISS index.

### 3. REST API

The backend is developed using FastAPI and provides an interface for accessing the system's NLP functionality.

It handles incoming requests and connects the application interface with the underlying classification and retrieval components.

FastAPI also provides automatically generated API documentation through Swagger UI.

### 4. Interactive User Interface

A Streamlit application provides a straightforward interface for interacting with the system.

It communicates with the FastAPI backend and allows users to submit customer inquiries and interact with the available NLP features without directly calling API endpoints.

## System Architecture

The project consists of two main application layers supported by independent NLP components.

**Backend (FastAPI)**
- Receives and processes incoming text requests.
- Performs text preprocessing.
- Loads the trained ticket classification pipeline.
- Executes intent prediction.
- Provides access to the FAQ retrieval functionality.

**Frontend (Streamlit)**
- Provides an interactive interface.
- Accepts customer support inquiries.
- Communicates with the backend through HTTP requests.
- Presents the results to the user.

**NLP Components**
- A supervised machine learning pipeline for intent classification.
- A Sentence Transformers-based embedding model for semantic representation.
- A FAISS index for efficient FAQ similarity retrieval.

### High-Level Workflow

1. A user submits a customer support inquiry through the Streamlit interface.
2. The frontend sends the request to the FastAPI backend.
3. The text is processed by the appropriate NLP component.
4. The classification pipeline predicts the intent of the submitted inquiry.
5. The semantic retrieval component searches the FAQ knowledge base for relevant entries.
6. The application presents the available results to the user.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | Backend REST API |
| Streamlit | Interactive frontend |
| Scikit-learn | Machine learning and text classification |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| Joblib | Saving and loading trained models |
| Pandas & NumPy | Data manipulation and numerical operations |
| NLTK | Natural language preprocessing |

## Project Structure

```text
ticket-classifier-nlp/
│
├── app/
│   ├── classifier.py
│   ├── main.py
│   ├── preprocessor.py
│   ├── rag.py
│   └── schemas.py
│
├── data/
│   ├── banking77_train.csv
│   ├── banking77_test.csv
│   ├── train_filtered.csv
│   └── test_filtered.csv
│
├── models/
│   ├── intent_pipeline.pkl
│   ├── faqs.csv
│   ├── faq_embeddings.npy
│   └── faiss_index.bin
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_preprocessing_and_training.ipynb
│
├── ui/
│   ├── app.py
│   └── requirements.txt
│
├── requirements.txt
├── .gitignore
└── Readme.md
```

## Installation and Setup

### Prerequisites

- Python installed on your system.
- Git installed.
- pip package manager.

### 1. Clone the Repository

```bash
git clone https://github.com/mrnoori44/ticket-classifier-nlp.git
```

Navigate to the project directory:

```bash
cd ticket-classifier-nlp
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the backend dependencies:

```bash
pip install -r requirements.txt
```

Install the frontend dependencies:

```bash
pip install -r ui/requirements.txt
```

### 4. Run the FastAPI Backend

From the project root directory, execute:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

You can access the automatically generated API documentation at:

```text
http://127.0.0.1:8000/docs
```

### 5. Run the Streamlit Application

Open a second terminal, activate the same virtual environment, and navigate to the UI directory:

```bash
cd ui
```

Start the application:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal, typically:

```text
http://localhost:8501
```

**Note:** Keep the FastAPI backend running while using the Streamlit application.

## Dataset and Model Artifacts

The project includes the Banking77 training and testing datasets, along with filtered versions used during experimentation.

The `models/` directory contains the serialized classification pipeline and the supporting artifacts required by the FAQ retrieval component, including the FAQ dataset, precomputed embeddings, and FAISS index.

These precomputed artifacts allow the application to use the trained models and retrieval index without repeating the entire training and indexing process during every execution.

## Project Goals

This project explores how Natural Language Processing and machine learning techniques can be applied to customer support automation.

By combining intent classification with semantic FAQ retrieval, it demonstrates a practical application of several NLP concepts, including:

- Supervised text classification.
- Natural language preprocessing.
- Sentence embedding generation.
- Vector similarity search.
- Retrieval-based information access.
- Deployment of NLP components through a REST API.

The project also provides practical experience in integrating machine learning models with backend services and interactive web applications.

---

**Author:** [Mohammadreza Noori](https://github.com/mrnoori44)