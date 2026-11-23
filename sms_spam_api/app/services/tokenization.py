def tokenize_text(text: str, tokenizer, tokenizer_name: str) -> dict:
    """
    Convert cleaned SMS text into tokens and token IDs.

    Parameters:
        text: Preprocessed SMS text.
        tokenizer: Trained BPE or WordPiece tokenizer.
        tokenizer_name: Name of the tokenizer.

    Returns:
        Dictionary containing tokenizer name, tokens,
        token IDs, and token count.
    """

    # Validate text input.
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Validate tokenizer name.
    if tokenizer_name.lower() not in ("bpe", "wordpiece"):
        raise ValueError(
            "Tokenizer name must be 'bpe' or 'wordpiece'."
        )

    # Encode the input text.
    encoding = tokenizer.encode(text)

    # Extract tokens and token IDs.
    tokens = encoding.tokens
    token_ids = encoding.ids

    return {
        "tokenizer": tokenizer_name.lower(),
        "tokens": tokens,
        "token_ids": token_ids,
        "token_count": len(tokens)
    }
