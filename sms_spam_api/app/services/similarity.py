from sklearn.metrics.pairwise import cosine_similarity


def calculate_similarity(
    text1: str,
    text2: str,
    vectorizer
) -> dict:
    """
    Calculate cosine similarity between two cleaned SMS messages.
    """

    # Validate inputs.
    if not isinstance(text1, str) or not isinstance(text2, str):
        raise TypeError("Both inputs must be strings.")

    # Convert both messages into TF-IDF vectors.
    vectors = vectorizer.transform([text1, text2])

    # Calculate cosine similarity.
    score = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return {
        "similarity_score": float(score),
        "similarity_percentage": round(float(score) * 100, 2)
    }
