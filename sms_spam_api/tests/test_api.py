
import pytest
from fastapi.testclient import TestClient

from sms_spam_api.app.main_generated import app


client = TestClient(app)

TEST_MESSAGE = (
    "Congratulations! You have won a FREE prize. "
    "Call NOW at 03001234567!"
)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["missing_artifacts"] == []


def test_preprocess():
    response = client.post(
        "/preprocess",
        json={"text": TEST_MESSAGE}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["original_text"] == TEST_MESSAGE
    assert "congratulations" in data["cleaned_text"]
    assert "NUMTOKEN" in data["cleaned_text"]

    assert response.status_code == 200

    data = response.json()
    assert "original_text" in data
    assert "cleaned_text" in data
    assert data["cleaned_text"].islower() is False or (
        "NUMTOKEN" in data["cleaned_text"]
    )


def test_tokenize():
    response = client.post(
        "/tokenize",
        json={"text": TEST_MESSAGE}
    )

    assert response.status_code == 200

    data = response.json()

    for tokenizer_name in ["bpe", "wordpiece"]:
        assert tokenizer_name in data

        tokens = data[tokenizer_name]["tokens"]
        token_ids = data[tokenizer_name]["token_ids"]

        assert len(tokens) > 0
        assert len(tokens) == len(token_ids)


def test_vectorize():
    response = client.post(
        "/vectorize",
        json={"text": TEST_MESSAGE}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["dimensions"] > 0
    assert data["non_zero_features"] > 0
    assert len(data["features"]) > 0


def test_similarity():
    response = client.post(
        "/similarity",
        json={"text": TEST_MESSAGE}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["best_match"] is not None
    assert "text" in data["best_match"]
    assert "label" in data["best_match"]
    assert 0 <= data["best_match"]["score"] <= 1


def test_similarity_search():
    response = client.post(
        "/similarity/search",
        json={
            "text": TEST_MESSAGE,
            "top_n": 5
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["results"]) == 5

    for result in data["results"]:
        assert "rank" in result
        assert "score" in result
        assert "text" in result
        assert "label" in result


def test_ml_classification():
    response = client.post(
        "/classify/ml",
        json={"text": TEST_MESSAGE}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in ["ham", "spam"]
    assert "probabilities" in data

    probabilities = data["probabilities"]

    assert set(probabilities.keys()) == {"ham", "spam"}
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_invalid_llm_mode():
    response = client.post(
        "/classify/llm",
        json={
            "text": TEST_MESSAGE,
            "mode": "invalid_mode"
        }
    )

    assert response.status_code == 422


def test_empty_text_validation():
    response = client.post(
        "/preprocess",
        json={"text": ""}
    )

    assert response.status_code == 422
