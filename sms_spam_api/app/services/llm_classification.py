from pathlib import Path
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from app.services.preprocessing import clean_text


# Local FLAN-T5 model directory.
MODEL_PATH = (
    "/kaggle/input/datasets/shahzaibkhalid0786/"
    "flan-t5-small/flan-t5-small-kaggle"
)

# Global references for lazy model loading.
_tokenizer = None
_model = None


def load_llm():
    """
    Load FLAN-T5 tokenizer and model only once.
    """

    global _tokenizer, _model

    if _tokenizer is None or _model is None:

        model_path = Path(MODEL_PATH)

        if not model_path.exists():
            raise FileNotFoundError(
                f"FLAN-T5 model directory not found: {MODEL_PATH}"
            )

        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            local_files_only=True
        )

        _model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_PATH,
            local_files_only=True
        )

        _model.eval()

    return _tokenizer, _model


def classify_llm(text: str) -> dict:
    """
    Classify an SMS using FLAN-T5 few-shot prompting.
    """

    # Validate input.
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    # Preprocess input.
    cleaned_text = clean_text(text)

    # Load model when first required.
    tokenizer, model = load_llm()

    # Few-shot classification prompt.
    prompt = f"""
Classify the following SMS messages as either ham or spam.

Examples:

Message: Hey, are we still meeting for lunch tomorrow?
Label: ham

Message: Congratulations! You have won a free prize.
Label: spam

Message: I'll call you when I reach home.
Label: ham

Message: URGENT! Claim your cash prize now. Call immediately!
Label: spam

Now classify this message.

Message: {cleaned_text}

Return only one word: ham or spam.
Label:
"""

    # Tokenize prompt.
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    # Generate classification response.
    with torch.no_grad():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False
        )

    # Decode generated response.
    generated_text = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip().lower()

    # Normalize model response.
    predicted_label = (
        generated_text.split()[0].strip(".,:;")
        if generated_text else ""
    )

    if predicted_label not in ("ham", "spam"):
        raise ValueError(
            f"Unexpected LLM classification output: {generated_text}"
        )

    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "predicted_label": predicted_label,
        "model": "FLAN-T5-Small",
        "method": "few-shot classification",
        "generated_output": generated_text
    }
