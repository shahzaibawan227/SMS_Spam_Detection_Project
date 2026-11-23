from sklearn.metrics.pairwise import cosine_similarity


def search_similar_messages(
    query: str,
    reference_df,
    vectorizer,
    top_k: int = 5
) -> list:
    """
    Retrieve the most similar reference SMS messages.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    required_columns = {"message", "label"}

    if not required_columns.issubset(reference_df.columns):
        raise ValueError("Reference dataset must contain message and label columns.")

    if reference_df.empty:
        raise ValueError("Reference dataset cannot be empty.")

    query_vector = vectorizer.transform([query])

    reference_vectors = vectorizer.transform(
        reference_df["message"].astype(str)
    )

    scores = cosine_similarity(
        query_vector,
        reference_vectors
    ).flatten()

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "message": reference_df.iloc[index]["message"],
            "label": reference_df.iloc[index]["label"],
            "similarity_score": float(scores[index]),
            "similarity_percentage": round(float(scores[index]) * 100, 2)
        })

    return results
