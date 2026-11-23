
import re


def clean_text(text: str) -> str:
    """
    Normalize an SMS message for NLP processing.

    Operations:
    1. Convert text to lowercase.
    2. Remove HTML tags.
    3. Remove URLs.
    4. Normalize extra whitespace.
    """

    # Validate input.
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Convert text to lowercase.
    text = text.lower()

    # Remove HTML tags.
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Normalize multiple spaces.
    text = re.sub(r"\s+", " ", text).strip()

    return text
