def classify_ml(text: str, pipeline) -> dict:
    """
    Classify an SMS message using the trained ML pipeline.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    from app.services.preprocessing import clean_text

    cleaned_text = clean_text(text)

    prediction = pipeline.predict([cleaned_text])[0]

    probabilities = pipeline.predict_proba([cleaned_text])[0]

    class_probabilities = {
        label: float(probability)
        for label, probability in zip(
            pipeline.classes_,
            probabilities
        )
    }

    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "predicted_label": str(prediction),
        "class_probabilities": class_probabilities
    }
