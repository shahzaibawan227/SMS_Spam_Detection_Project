# FINAL PROJECT REPORT
# SMS Spam Detection Using NLP, Machine Learning and Large Language Models

## 1. Introduction

The objective of this project is to develop an end-to-end SMS Spam Detection system using Natural Language Processing (NLP), Machine Learning, Deep Learning embeddings, and Large Language Models (LLMs).

The system processes SMS messages, converts text into numerical representations, retrieves similar messages, and classifies messages as legitimate (ham) or unsolicited (spam).

A REST API developed using FastAPI integrates the implemented components into a single application.

## 2. Dataset Description

**Dataset:** UCI SMS Spam Collection

The original dataset contained 5,574 SMS messages.

| Dataset information | Value |
|---|---:|
| Original records | 5,574 |
| Duplicate records removed | 414 |
| Final cleaned records | 5,160 |
| Ham messages | 4,518 |
| Spam messages | 642 |

The dataset was divided using stratified sampling:

| Split | Records |
|---|---:|
| Training | 4,128 |
| Testing | 1,032 |
| Total | 5,160 |

The stratified split preserved the original class distribution across the training and testing datasets.

## 3. Text Preprocessing

The preprocessing stage included:

- Lowercase normalization.
- URL replacement.
- Email address replacement.
- Numerical value replacement.
- Whitespace normalization.
- Duplicate record removal.

These operations helped standardize SMS messages before tokenization and classification.

## 4. Tokenization

Two subword tokenization approaches were implemented.

### Byte Pair Encoding (BPE)

BPE was trained with a vocabulary size of 3,000.

Experimental results from 500 messages:

- Average tokens per message: 21.828
- Maximum tokens: 152
- Unknown-token rate: 0.009%

### WordPiece

WordPiece was trained with a vocabulary size of 3,000.

Experimental results from 500 messages:

- Average tokens per message: 23.194
- Maximum tokens: 161
- Unknown-token rate: 0.009%

Both tokenizers were integrated into the FastAPI application.

## 5. Text Vectorization and Embeddings

### TF-IDF

TF-IDF was implemented to represent SMS messages numerically.

Training matrix:

- Shape: 4,128 × 9,895
- Vocabulary size: 9,895
- Non-zero training entries: 77,520

A separate retrieval TF-IDF representation was also generated for similarity search.

### Word2Vec

Word2Vec was trained to generate dense word embeddings.

- Embedding dimension: 100
- Vocabulary size: 3,246
- Training message embedding matrix: 4,128 × 100
- Testing message embedding matrix: 1,032 × 100

### BERT

A locally stored BERT Base Uncased model was used to generate contextual embeddings.

- Model: BERT Base Uncased
- Embedding dimension: 768
- Messages embedded: 1,000
- Embedding matrix shape: 1,000 × 768

The model was loaded and tested successfully using CPU execution.

## 6. Similarity Search

Cosine similarity was implemented to retrieve messages similar to a given SMS.

Two approaches were explored:

1. TF-IDF-based similarity.
2. BERT embedding-based similarity.

For the test query:

"Congratulations! You have won a free prize."

The top five retrieved messages were spam for both TF-IDF and BERT similarity experiments.

The experiments demonstrated the ability to retrieve textually or semantically related SMS messages.

Similarity scores represent relative similarity and should not be interpreted as classification probabilities.

## 7. Machine Learning Classification

A Logistic Regression classifier was trained using TF-IDF features.

### Evaluation results

| Metric | Result |
|---|---:|
| Accuracy | 0.9893 |
| Spam precision | 0.9535 |
| Spam recall | 0.9609 |
| Spam F1-score | 0.9572 |
| Balanced accuracy | 0.9772 |
| ROC-AUC | 0.9980 |

### Confusion matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 898 | 6 |
| Spam | 5 | 123 |

The classifier correctly identified 898 ham messages and 123 spam messages.

It incorrectly classified six ham messages as spam and missed five actual spam messages.

The results indicate strong classification performance on the held-out test dataset.

## 8. Large Language Model Classification

Two LLM-based approaches were implemented.

### Zero-shot classification

Model: DistilBART MNLI

Evaluation results on a 200-message subset:

| Metric | Result |
|---|---:|
| Accuracy | 0.7850 |
| Spam precision | 0.2857 |
| Spam recall | 0.4800 |
| Spam F1-score | 0.3582 |
| Balanced accuracy | 0.6543 |
| ROC-AUC | 0.6517 |

### Few-shot classification

Model: FLAN-T5 Small

Evaluation results on a 200-message subset:

| Metric | Result |
|---|---:|
| Accuracy | 0.4100 |
| Spam precision | 0.1702 |
| Spam recall | 0.9600 |
| Spam F1-score | 0.2892 |
| Balanced accuracy | 0.6457 |

The few-shot model demonstrated high spam recall but low precision, indicating that it frequently classified legitimate messages as spam.

### Evaluation limitation

Logistic Regression was evaluated on 1,032 test messages, while the LLM models were evaluated on a 200-message subset.

Consequently, the results should not be treated as a fully controlled comparison. A fair comparison requires evaluating all models on the same test records.

## 9. FastAPI Application Development

FastAPI was used to integrate the NLP and classification components into a REST API.

The application implements eight endpoints:

| Method | Endpoint | Function |
|---|---|---|
| GET | `/health` | Application health and artifact verification |
| POST | `/preprocess` | SMS preprocessing |
| POST | `/tokenize` | BPE and WordPiece tokenization |
| POST | `/vectorize` | TF-IDF feature generation |
| POST | `/similarity` | Best matching SMS retrieval |
| POST | `/similarity/search` | Top-N similar message retrieval |
| POST | `/classify/ml` | Logistic Regression classification |
| POST | `/classify/llm` | Zero-shot and few-shot classification |

Interactive API documentation is accessible through Swagger UI at:

`http://127.0.0.1:8000/docs`

The application successfully loaded its required local artifacts and transformer models.

## 10. Testing and Validation

The application was tested through Swagger UI and automated Pytest tests.

All eight API endpoints were tested successfully through the live API interface.

Nine automated tests were executed:

| Test | Result |
|---|---|
| Health check | Passed |
| Text preprocessing | Passed |
| Tokenization | Passed |
| TF-IDF vectorization | Passed |
| Similarity matching | Passed |
| Similarity search | Passed |
| ML classification | Passed |
| Invalid LLM mode validation | Passed |
| Empty input validation | Passed |

**Automated test summary:**

- Tests collected: 9
- Passed: 9
- Failed: 0
- Execution time: 3.45 seconds
- Warning: 1 non-fatal Starlette deprecation warning

Zero-shot and few-shot classification inference were also tested separately through Swagger UI.

## 11. Development Environment

The project was developed and tested using:

- Operating system: Windows
- IDE: Visual Studio Code
- Python: 3.12.10
- CPU: Intel Core i7-1355U
- Memory: Approximately 16 GB RAM
- PyTorch: CPU execution

The transformer models were loaded from local directories.

## 12. Limitations

1. The dataset has an imbalanced class distribution.
2. The LLM models produced less reliable classification results than Logistic Regression in the reported experiments.
3. Model comparisons used different evaluation sample sizes.
4. Transformer inference on CPU can be computationally expensive.
5. Similarity scores do not establish that messages have identical meanings.
6. The application depends on the availability of the locally stored model and artifact files.

## 13. Future Enhancements

- Evaluate all models using the same test dataset.
- Improve LLM prompts and output validation.
- Tune classification thresholds according to business costs.
- Implement SHAP-based explainability.
- Develop a graphical user interface.
- Add structured logging and monitoring.
- Containerize the application using Docker.
- Deploy the application to a cloud platform.

## 14. Conclusion

The project successfully demonstrates an integrated SMS Spam Detection workflow using NLP preprocessing, subword tokenization, TF-IDF, Word2Vec, BERT embeddings, similarity retrieval, traditional machine learning, and LLM-based classification.

The Logistic Regression model achieved 98.93% accuracy and a 95.72% spam F1-score on the held-out test dataset.

The NLP and classification components were integrated into a FastAPI application with eight operational endpoints.

All nine automated API tests passed, and live endpoint testing was completed through Swagger UI.

The project provides a practical demonstration of combining traditional NLP, machine learning, transformer-based representations, and modern API development in an integrated text classification application.