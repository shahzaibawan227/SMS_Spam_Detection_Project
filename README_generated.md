# SMS Spam Detection — NLP and LLM Application

## Objective
Build an end-to-end NLP application that preprocesses SMS messages, compares tokenization and vectorization methods, retrieves similar messages, classifies spam, and exposes the functionality through FastAPI.

## Dataset
UCI SMS Spam Collection. Place the extracted `SMSSpamCollection` file at `data/raw/SMSSpamCollection`.

## Assignment coverage
- Day 1: text normalization, BPE, WordPiece, vocabulary/token-count/unknown-token comparison.
- Day 2: TF-IDF, Word2Vec, local BERT embeddings, cosine similarity and top-five retrieval.
- Day 3: TF-IDF + Logistic Regression, zero-shot DistilBART, few-shot FLAN-T5, and evaluation.
- Day 4: FastAPI endpoints for preprocessing, tokenization, vectorization, similarity, and classification.
- Day 5: integration tests, evaluation report, documentation, and GitHub preparation.

## Environment
Recommended: Python 3.12 and a virtual environment.

Activate on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

Install project dependencies:
```powershell
python -m pip install -r requirements.txt
```

## Data and local models
- `data/raw/SMSSpamCollection`
- `models/bert-base-uncased`
- `models/distilbart-mnli`
- `models/flan-t5-small`

Transformer models are loaded locally. The notebook uses CPU inference when CUDA is unavailable.

## Run the notebook
Open `notebooks/SMS_Spam_Detection_Master.ipynb` in VS Code and select the project's Python 3.12 virtual-environment kernel. Run cells in order.

## Run the API
From the project root:
```powershell
python -m uvicorn sms_spam_api.app.main:app --reload
```
Open `http://127.0.0.1:8000/docs`.

## API endpoints
- `GET /health`
- `POST /preprocess`
- `POST /tokenize`
- `POST /vectorize`
- `POST /similarity`
- `POST /similarity/search`
- `POST /classify/ml`
- `POST /classify/llm`

## Artifacts and reports
Trained models and vectorization artifacts are saved under `artifacts/`. Evaluation outputs are saved under `reports/`.

## Evaluation
The notebook calculates accuracy, spam precision, spam recall, F1-score, balanced accuracy, and ROC-AUC where applicable. Record actual executed results in the final report. LLM evaluation may use a configured subset for CPU runtime; document the subset size.

## Limitations
- The dataset is relatively small and may not represent current spam patterns.
- Word2Vec mean pooling loses word order.
- BERT mean pooling is a simple sentence-embedding baseline, not a dedicated sentence-transformer.
- Zero-shot and few-shot LLM outputs may be inconsistent and computationally expensive.
- Model performance does not establish that a message is malicious; review and threshold policy are application decisions.
- The local academic API is not hardened for public production use.

## Future improvements
- Add authentication, rate limiting, request logging, monitoring, and deployment configuration.
- Evaluate threshold selection and calibration using business costs.
- Add multilingual and contemporary spam datasets.
- Compare sentence-transformer embeddings and modern compact classifiers.
- Add automated tests and continuous integration.
