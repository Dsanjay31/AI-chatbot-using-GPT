"""
Dual-Mode Conversational Engine for the Local GPT AI Chatbot.
-------------------------------------------------------------
1. Fast RAG Assistant (Default): Uses scikit-learn TF-IDF cosine similarity over
   `data/knowledge_base.json` for instant, zero-download responses.
2. Local GPT-2 (Hugging Face): Loads the free, open-source `distilgpt2` model
   locally via `transformers` & `torch` — no paid API keys required.
"""

import json
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
KB_FILE = os.path.join(DATA_DIR, "knowledge_base.json")
PROMPTS_FILE = os.path.join(DATA_DIR, "sample_prompts.json")


def load_knowledge_base() -> list[dict]:
    """Load the local JSON knowledge base."""
    with open(KB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sample_prompts() -> list[str]:
    """Load starter prompt suggestions for the UI."""
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


class RAGFallbackEngine:
    """Lightweight TF-IDF retriever for instant offline answers."""

    def __init__(self, kb: list[dict]):
        self.kb = kb
        self.corpus = [
            f"{item['topic']} {' '.join(item['keywords'])} {item['answer']}"
            for item in kb
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.corpus)

    def reply(self, user_text: str) -> tuple[str, str]:
        """Return (response_text, matched_topic) using cosine similarity."""
        query = user_text.strip().lower()
        if any(greet in query.split() for greet in ["hi", "hello", "hey", "namaste"]):
            return (
                "Hello! I'm your local AI chatbot. Ask me about GPT, Transformers, "
                "Python, RAG, or Data Science—or switch to **Local DistilGPT-2** in the "
                "sidebar for neural text generation.",
                "Greeting",
            )

        q_vec = self.vectorizer.transform([user_text])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])

        if best_score < 0.08:
            return (
                "I couldn't find an exact match in my local knowledge base. Try asking about "
                "**GPT**, **RAG**, **AI/ML**, **Python**, **Data Science workflows**, or "
                "**evaluation metrics**, or switch to **Local DistilGPT-2** mode for open-ended generation.",
                "General Fallback",
            )

        match = self.kb[best_idx]
        return (
            f"**[{match['topic']}]** {match['answer']}",
            f"{match['topic']} (score: {best_score:.2f})",
        )


def generate_with_local_gpt2(
    prompt: str,
    model_name: str = "distilgpt2",
    max_new_tokens: int = 80,
    temperature: float = 0.7,
) -> str:
    """
    Generate a continuation locally using a free Hugging Face GPT-2 model.
    Imports transformers lazily so the app starts instantaneously in RAG mode.
    """
    from transformers import pipeline

    generator = pipeline("text-generation", model=model_name)
    formatted_prompt = f"User: {prompt}\nAssistant:"
    output = generator(
        formatted_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        pad_token_id=50256,
    )[0]["generated_text"]

    # Extract only the newly generated assistant reply
    reply = output.split("Assistant:", 1)[-1].strip()
    if "User:" in reply:
        reply = reply.split("User:", 1)[0].strip()
    return reply if reply else output.strip()


def history_to_csv_bytes(messages: list[dict]) -> bytes:
    """Convert chat history into downloadable UTF-8 CSV bytes."""
    df = pd.DataFrame(messages)
    return df.to_csv(index=False).encode("utf-8")
