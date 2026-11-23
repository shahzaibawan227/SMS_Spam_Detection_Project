def vectorize_text(text: str, vectorizer, top_n: int = 10) -> dict:
    """
    Convert cleaned SMS text into a TF-IDF vector.

    Returns vector dimensions, non-zero feature count,
    and the highest-weighted terms.
    """

    # Validate input text.
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Validate top_n.
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    # Transform text using the fitted TF-IDF vectorizer.
    vector = vectorizer.transform([text])

    # Extract non-zero feature indices and their weights.
    row = vector.getrow(0)
    feature_names = vectorizer.get_feature_names_out()

    weighted_terms = [
        {
            "term": feature_names[index],
            "weight": float(weight)
        }
        for index, weight in zip(row.indices, row.data)
    ]

    # Sort terms by descending TF-IDF weight.
    weighted_terms.sort(
        key=lambda item: item["weight"],
        reverse=True
    )

    return {
        "vector_shape": list(vector.shape),
        "feature_count": int(vector.shape[1]),
        "non_zero_features": int(vector.nnz),
        "top_terms": weighted_terms[:top_n]
    }
