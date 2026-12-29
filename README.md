# Local GPT AI Chatbot

A clean, open-source conversational AI application built with **Python**, **Streamlit**, **scikit-learn**, and **Hugging Face Transformers (`distilgpt2`)**. It works out of the box with zero paid API keys or subscriptions.

## Features
- **Dual Response Engines:**
  - **Instant RAG Mode (Default):** Uses TF-IDF cosine similarity over a local JSON knowledge base for fast, grounded answers with no model download.
  - **Local DistilGPT-2 Mode:** Runs the free, open-source `distilgpt2` Transformer model locally via Hugging Face `transformers` and PyTorch, with adjustable temperature and token limits.
- **Starter Prompts:** One-click sample questions in the sidebar to test the chatbot immediately.
- **Chat Export:** Download the full conversation history as a CSV file.
- **Graceful Fallback:** Automatically falls back to RAG mode if local neural model weights aren't available.

## Tech Stack
- **UI:** Streamlit
- **Retrieval / ML:** scikit-learn (`TfidfVectorizer`, cosine similarity), pandas
- **Neural Generation:** Hugging Face `transformers` (`distilgpt2`), PyTorch
- **Data Storage:** Local JSON knowledge base (`data/knowledge_base.json`)

## Project Structure
```text
gpt_ai_chatbot/
├── app.py                   # Main Streamlit chat application
├── chat_engine.py           # RAG retriever, DistilGPT-2 generator & CSV export
├── requirements.txt         # Open-source Python dependencies
├── README.md                # Project documentation
└── data/
    ├── knowledge_base.json  # Pre-seeded AI/ML/Data Science Q&A entries
    └── sample_prompts.json  # Starter prompts for the sidebar
```

## Setup & Run Locally
1. **Extract** the `.zip` archive and enter the project folder:
   ```bash
   cd gpt_ai_chatbot
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
The app will open automatically in your browser at `http://localhost:8501`.
