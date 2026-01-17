"""
Project Plan: AI Text Summarizer

1. Setup
    Install dependencies
        pip install transformers torch sentencepiece

2. Choose a Pretrained Model
    Some great summarization models on Hugging Face:
        BART → "facebook/bart-large-cnn" (fast, widely used)
        T5 → "t5-small" / "t5-base" (flexible, supports summarization and more)
        Pegasus → "google/pegasus-xsum" (state-of-the-art for summaries)
"""

"""
Perfect bro 🙌 let’s make this AI Text Summarizer FAANG-level project step by step.
We’ll move slowly and set up each piece properly so by the end you’ll have:

    A working summarization engine (multiple models)
    Fine-tuning pipeline
    Evaluation (ROUGE, BLEU)
    API + UI    
    Deployment ready project

Step 1: Setup Project Folder

    Let’s start with the folder structure on your desktop:

    z_AI_textsummariser/
    │── data/                 # datasets
    │── models/               # saved/fine-tuned models
    │── src/                  # source code
    │   ├── __init__.py
    │   ├── preprocess.py
    │   ├── summarizer.py
    │   ├── evaluation.py
    │── notebooks/
    │   ├── exploration.ipynb
    │── requirements.txt
    │── README.md

Step 2: Install Dependencies

    In your terminal (Anaconda/venv preferred):
    pip install transformers torch datasets evaluate rouge-score nltk sentencepiece fastapi uvicorn streamlit


    This gives us:
        transformers, torch, datasets → Hugging Face + PyTorch
        evaluate, rouge-score → metrics
        nltk → text preprocessing
        fastapi, uvicorn → backend API
        streamlit → frontend

🔹 Step 3: First Summarizer (Base Engine)

Inside src/summarizer.py:

from transformers import pipeline

class Summarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.summarizer = pipeline("summarization", model=model_name)

    def summarize(self, text, max_length=120, min_length=30, do_sample=False):
        summary = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample
        )
        return summary[0]['summary_text']

if __name__ == "__main__":
    text = ""
    Artificial Intelligence (AI) refers to the simulation of human intelligence 
    in machines that are programmed to think like humans and mimic their actions. 
    The term may also be applied to any machine that exhibits traits associated 
    with a human mind such as learning and problem-solving.
    ""
    model = Summarizer(model_name="google/pegasus-xsum")
    print("Summary:\n", model.summarize(text))


✅ This ensures we have a reusable class instead of raw pipeline() calls.
Later we’ll extend it with T5, Pegasus, Hybrid summarization.

🔹 Step 4: Confirm It Runs

Run:

python src/summarizer.py


Expected:

It loads the model (first time downloads weights).

Prints a summary that is abstractive.
"""