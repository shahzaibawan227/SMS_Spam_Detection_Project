from pathlib import Path
from functools import lru_cache
import re
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import load_npz
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

# API file: <project>/sms_spam_api/app/main_generated.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"

BERT_MODEL_PATH = MODELS_DIR / "bert-base-uncased"
DISTILBART_MODEL_PATH = MODELS_DIR / "distilbart-mnli"
FLAN_T5_MODEL_PATH = MODELS_DIR / "flan-t5-small"

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\b")
WHITESPACE_PATTERN = re.compile(r"\s+")

def normalize_sms(text: str) -> str:
    text = text.lower()
    text = URL_PATTERN.sub(" URLTOKEN ", text)
    text = EMAIL_PATTERN.sub(" EMAILTOKEN ", text)
    text = NUMBER_PATTERN.sub(" NUMTOKEN ", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()

app = FastAPI(
    title="SMS Spam Detection NLP API",
    description="Preprocessing, tokenization, vectorization, similarity and classification.",
    version="1.0.0"
)

class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)

class SimilarityRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    top_n: int = Field(5, ge=1, le=20)

class LLMRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    mode: str = Field("zero_shot", pattern="^(zero_shot|few_shot)$")

@lru_cache(maxsize=1)
def get_ml_pipeline():
    path = ARTIFACTS_DIR / "tfidf_logistic_pipeline.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"ML pipeline artifact missing: {path}")
    return joblib.load(path)

@lru_cache(maxsize=1)
def get_retrieval_assets():
    vectorizer_path = ARTIFACTS_DIR / "retrieval_tfidf_vectorizer.joblib"
    matrix_path = ARTIFACTS_DIR / "retrieval_tfidf_matrix.npz"
    corpus_path = ARTIFACTS_DIR / "sms_corpus.csv"
    if not all(p.is_file() for p in [vectorizer_path, matrix_path, corpus_path]):
        raise FileNotFoundError("Retrieval artifacts are missing. Run notebook Day 3 artifact-saving cell.")
    return (
        joblib.load(vectorizer_path),
        load_npz(matrix_path),
        pd.read_csv(corpus_path)
    )

@lru_cache(maxsize=1)
def get_bpe_tokenizer():
    from tokenizers import Tokenizer
    path = ARTIFACTS_DIR / "bpe_tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"BPE tokenizer missing: {path}")
    return Tokenizer.from_file(str(path))

@lru_cache(maxsize=1)
def get_wordpiece_tokenizer():
    from tokenizers import Tokenizer
    path = ARTIFACTS_DIR / "wordpiece_tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"WordPiece tokenizer missing: {path}")
    return Tokenizer.from_file(str(path))

@app.get("/health")
def health():
    required = [
        ARTIFACTS_DIR / "tfidf_logistic_pipeline.joblib",
        ARTIFACTS_DIR / "retrieval_tfidf_vectorizer.joblib",
        ARTIFACTS_DIR / "retrieval_tfidf_matrix.npz",
        ARTIFACTS_DIR / "sms_corpus.csv",
        ARTIFACTS_DIR / "bpe_tokenizer.json",
        ARTIFACTS_DIR / "wordpiece_tokenizer.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    return {
        "status": "ok" if not missing else "not_ready",
        "missing_artifacts": missing,
        "project_root": str(PROJECT_ROOT)
    }

@app.post("/preprocess")
def preprocess(request: TextRequest):
    return {"original_text": request.text, "cleaned_text": normalize_sms(request.text)}

@app.post("/tokenize")
def tokenize(request: TextRequest):
    try:
        text = normalize_sms(request.text)
        bpe = get_bpe_tokenizer().encode(text)
        wordpiece = get_wordpiece_tokenizer().encode(text)
        return {
            "cleaned_text": text,
            "bpe": {"tokens": bpe.tokens, "token_ids": bpe.ids},
            "wordpiece": {"tokens": wordpiece.tokens, "token_ids": wordpiece.ids}
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/vectorize")
def vectorize(request: TextRequest):
    try:
        vectorizer, _, _ = get_retrieval_assets()
        vector = vectorizer.transform([normalize_sms(request.text)])
        return {
            "dimensions": int(vector.shape[1]),
            "non_zero_features": int(vector.nnz),
            "features": [
                {"term": vectorizer.get_feature_names_out()[index], "weight": float(value)}
                for index, value in zip(vector.indices, vector.data)
            ][:20]
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/similarity")
def similarity(request: TextRequest):
    try:
        vectorizer, matrix, corpus = get_retrieval_assets()
        query_vector = vectorizer.transform([normalize_sms(request.text)])
        scores = cosine_similarity(query_vector, matrix).ravel()
        best = int(np.argmax(scores)) if len(scores) else None
        return {
            "query": request.text,
            "best_match": None if best is None else {
                "score": float(scores[best]),
                "text": str(corpus.iloc[best]["text"]),
                "label": str(corpus.iloc[best]["label"])
            }
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/similarity/search")
def similarity_search(request: SimilarityRequest):
    try:
        vectorizer, matrix, corpus = get_retrieval_assets()
        query_vector = vectorizer.transform([normalize_sms(request.text)])
        scores = cosine_similarity(query_vector, matrix).ravel()
        indices = np.argsort(scores)[::-1][:request.top_n]
        results = [
            {
                "rank": rank,
                "score": float(scores[index]),
                "text": str(corpus.iloc[index]["text"]),
                "label": str(corpus.iloc[index]["label"])
            }
            for rank, index in enumerate(indices, start=1)
        ]
        return {"query": request.text, "results": results}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/classify/ml")
def classify_ml(request: TextRequest):
    try:
        model = get_ml_pipeline()
        cleaned = normalize_sms(request.text)
        prediction = str(model.predict([cleaned])[0])
        probabilities = model.predict_proba([cleaned])[0]
        classes = [str(value) for value in model.classes_]
        return {
            "prediction": prediction,
            "probabilities": {label: float(prob) for label, prob in zip(classes, probabilities)}
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@lru_cache(maxsize=1)
def get_zero_shot_model():
    from transformers import pipeline
    if not DISTILBART_MODEL_PATH.is_dir():
        raise FileNotFoundError(f"DistilBART model folder missing: {DISTILBART_MODEL_PATH}")
    return pipeline(
        "zero-shot-classification",
        model=str(DISTILBART_MODEL_PATH),
        tokenizer=str(DISTILBART_MODEL_PATH),
        device=-1
    )

@lru_cache(maxsize=1)
def get_flan_components():
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    if not FLAN_T5_MODEL_PATH.is_dir():
        raise FileNotFoundError(f"FLAN-T5 model folder missing: {FLAN_T5_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(FLAN_T5_MODEL_PATH, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        FLAN_T5_MODEL_PATH, local_files_only=True
    )
    model.eval()
    return tokenizer, model

@app.post("/classify/llm")
def classify_llm(request: LLMRequest):
    cleaned = normalize_sms(request.text)
    try:
        if request.mode == "zero_shot":
            output = get_zero_shot_model()(
                cleaned,
                candidate_labels=["ham", "spam"],
                hypothesis_template="This SMS message is {}.",
                multi_label=False
            )
            return {
                "mode": "zero_shot",
                "prediction": output["labels"][0],
                "scores": {
                    label: float(score)
                    for label, score in zip(output["labels"], output["scores"])
                }
            }

        tokenizer, model = get_flan_components()
        prompt = (
            "Classify the SMS as ham (legitimate) or spam (unsolicited). "
            "Return only ham or spam.\n"
            "Message: Hey, are we still meeting for lunch?\nLabel: ham\n"
            "Message: You won a free prize. Claim now!\nLabel: spam\n"
            f"Message: {cleaned}\nLabel:"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with __import__("torch").inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        raw = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip().lower()
        match = re.search(r"\b(ham|spam)\b", raw)
        return {
            "mode": "few_shot",
            "prediction": match.group(1) if match else "unparsed",
            "raw_output": raw
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM inference failed: {exc}")
