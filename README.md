# SMS Spam Detection — NLP and LLM Application

## 1. Project Overview

An end-to-end SMS Spam Detection application developed using Natural Language Processing (NLP), Machine Learning, Deep Learning embeddings, and Large Language Models (LLMs).

The project integrates text preprocessing, tokenization, vectorization, similarity retrieval, and SMS classification into a REST API developed with FastAPI.

**Development environment:** Windows, VS Code, Python 3.12.10.

## 2. Project Objectives

- Clean and normalize SMS messages.
- Implement Byte Pair Encoding (BPE) and WordPiece tokenization.
- Generate TF-IDF and Word2Vec representations.
- Generate contextual BERT embeddings.
- Retrieve similar messages using cosine similarity.
- Train a Logistic Regression SMS classifier.
- Implement zero-shot and few-shot classification.
- Integrate all components through FastAPI.
- Evaluate classification performance and API functionality.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| NLP | NLTK, Gensim |
| Tokenization | Hugging Face Tokenizers, SentencePiece |
| Deep learning | PyTorch |
| Transformer models | BERT, DistilBART, FLAN-T5 |
| API | FastAPI, Uvicorn, Pydantic |
| Testing | Pytest, HTTPX |
| Development | VS Code, Jupyter Notebook |

## 4. Dataset

**Source:** UCI SMS Spam Collection.

| Description | Records |
|---|---:|
| Original dataset | 5,574 |
| Duplicate records removed | 414 |
| Cleaned dataset | 5,160 |
| Ham messages | 4,518 |
| Spam messages | 642 |

Stratified training and testing split:

- Training records: 4,128
- Testing records: 1,032

## 5. NLP Implementation

### Text preprocessing
- Lowercase normalization.
- URL replacement.
- Email replacement.
- Numerical normalization.
- Whitespace normalization.

### Tokenization
- Byte Pair Encoding (BPE).
- WordPiece.
- Vocabulary size: 3,000 for each tokenizer.

### Vectorization and embeddings
- TF-IDF vectorization.
- Word2Vec with 100-dimensional embeddings.
- BERT contextual embeddings with 768 dimensions.

### Similarity retrieval

Cosine similarity was implemented to retrieve the most similar SMS messages using TF-IDF representations and BERT embeddings.

## 6. Classification Models

### Logistic Regression

A TF-IDF-based Logistic Regression model was trained for binary classification of SMS messages into ham and spam.

### Zero-shot classification

DistilBART MNLI was used to classify messages without task-specific supervised training.

### Few-shot classification

FLAN-T5 Small was used with example-based prompting to generate ham/spam classifications.

## 7. Model Evaluation

Logistic Regression evaluation on the 1,032-record test set:

| Metric | Result |
|---|---:|
| Accuracy | 98.93% |
| Spam precision | 95.35% |
| Spam recall | 96.09% |
| Spam F1-score | 95.72% |
| Balanced accuracy | 97.72% |
| ROC-AUC | 99.80% |

### Confusion matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 898 | 6 |
| Spam | 5 | 123 |

### LLM evaluation

Zero-shot and few-shot evaluation was performed on a 200-message subset.

The LLM evaluation metrics were:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| DistilBART Zero-shot | 78.50% | 28.57% | 48.00% | 35.82% |
| FLAN-T5 Few-shot | 41.00% | 17.02% | 96.00% | 28.92% |

**Evaluation note:** Logistic Regression was evaluated on 1,032 test records, whereas the LLM models were evaluated on 200 messages. These results are not a strictly controlled comparison because the evaluation sample sizes differ.

## 8. FastAPI Application

The application provides eight REST API endpoints.

| Method | Endpoint | Function |
|---|---|---|
| GET | `/health` | Application health and artifact verification |
| POST | `/preprocess` | SMS preprocessing |
| POST | `/tokenize` | BPE and WordPiece tokenization |
| POST | `/vectorize` | TF-IDF vectorization |
| POST | `/similarity` | Best matching SMS retrieval |
| POST | `/similarity/search` | Top-N similar SMS retrieval |
| POST | `/classify/ml` | Logistic Regression classification |
| POST | `/classify/llm` | Zero-shot and few-shot classification |

Interactive API documentation is available through Swagger UI at `/docs`.

## 9. Local Project Setup

### Requirements

- Windows operating system.
- Python 3.12.
- VS Code.
- Project dependencies installed in the virtual environment.
- Required local model and artifact directories.

### Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r sms_spam_api\requirements-api-generated.txt
```

### Start the FastAPI server

Run from the project root:

```powershell
python -m uvicorn app.main_generated:app --app-dir sms_spam_api --host 127.0.0.1 --port 8000
```

### Open API documentation

`http://127.0.0.1:8000/docs`

### Run automated tests

```powershell
python -m pytest .\sms_spam_api\tests\test_api.py -v
```

## 10. Testing and Validation

The application was tested through Swagger UI and automated Pytest tests.

All eight API endpoints were tested successfully through Swagger UI.

Automated testing results:

**9 passed, 1 warning.**

The tests covered:

1. Health verification.
2. Text preprocessing.
3. BPE and WordPiece tokenization.
4. TF-IDF vectorization.
5. Similarity matching.
6. Top-five similarity search.
7. Machine-learning classification.
8. Invalid LLM mode validation.
9. Empty input validation.

Zero-shot and few-shot inference were also tested separately through the API.

## 11. Model and Artifact Storage

The project uses locally stored model and artifact files.

Transformer model directories:

- `models/bert-base-uncased/`
- `models/distilbart-mnli/`
- `models/flan-t5-small/`

Important artifacts are stored in the root `artifacts/` directory, including:

- Logistic Regression pipelines.
- TF-IDF vectorizers.
- Similarity matrices.
- BPE and WordPiece tokenizer files.
- Word2Vec model.
- BERT embedding files.
- Reference SMS corpus.

Large transformer weights should be distributed separately or through Git LFS rather than committed directly to ordinary GitHub storage.

Only load Joblib files from trusted sources.

## 12. Limitations

- The dataset has an imbalanced ham/spam distribution.
- LLM models may produce incorrect classifications.
- LLM and Logistic Regression metrics were calculated using different evaluation sample sizes.
- CPU-based transformer inference can be slower than GPU inference.
- Similarity scores do not establish that two messages have identical meaning.
- The API requires its corresponding local artifacts and transformer models.

## 13. Future Improvements

- Evaluate all classifiers on the same test dataset.
- Optimize classification thresholds based on business requirements.
- Improve LLM prompting and output validation.
- Implement SHAP-based explainability.
- Develop a graphical user interface.
- Containerize the application with Docker.
- Deploy the application to a cloud platform.
- Add production monitoring and structured logging.

## 14. Conclusion

This project demonstrates an integrated SMS spam detection workflow combining traditional machine learning, NLP preprocessing, subword tokenization, text embeddings, similarity retrieval, and LLM-based classification.

The resulting FastAPI application exposes these capabilities through REST endpoints and provides a working interface for testing and demonstrating the implemented NLP and classification components.