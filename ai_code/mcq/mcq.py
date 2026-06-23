# from Copilot_MCQ.embedding import vector_store
from typing import List, Dict
import json
import uuid
import time
import logging
import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq
import streamlit as st

load_dotenv()

# ==============================
# Environment Validation
# ==============================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY is not set in .env file")
    st.stop()

# ==============================
# Initialize Groq LLM (UPDATED MODEL)
# ==============================
try:
    llm = ChatGroq(
        model="llama-3.1-8b-instant",  # ✅ Stable & Supported Model
        groq_api_key=GROQ_API_KEY,
        temperature=0.7
    )
except Exception as e:
    st.error(f"❌ Failed to initialize Groq LLM: {e}")
    st.stop()

# ==============================
# Logging
# ==============================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EDUCATION_LEVEL = "college"


# ==============================
# MCQ Generator Function
# ==============================
def generate_mcqs(topic: str, num_questions: int) -> List[Dict]:
    """Generate MCQs for a topic using Groq."""

    prompt = f"""
Generate {num_questions} multiple-choice questions for the topic "{topic}" 
suitable for a {EDUCATION_LEVEL} student.

Each question must contain:
- A clear question
- 4 options labeled A, B, C, D
- Correct answer as one letter (A/B/C/D)
- Short explanation

Return ONLY valid JSON.
Do NOT add markdown.
Do NOT add extra explanation.
Do NOT wrap response in ```.

JSON format:
[
    {{
        "question": "Question text",
        "options": {{
            "A": "Option A",
            "B": "Option B",
            "C": "Option C",
            "D": "Option D"
        }},
        "correct_answer": "A",
        "explanation": "Explanation text"
    }}
]
"""

    try:
        response = llm.invoke(prompt)
        raw_output = response.content.strip()

        logger.info(f"Raw Groq Response: {raw_output}")

        # ==============================
        # Clean Output (Remove unwanted text)
        # ==============================
        json_match = re.search(r"\[.*\]", raw_output, re.DOTALL)

        if not json_match:
            logger.error("❌ No valid JSON array found in response")
            return []

        clean_json = json_match.group(0)

        mcqs = json.loads(clean_json)

        if not isinstance(mcqs, list):
            raise ValueError("Response is not a list")

        return mcqs

    except json.JSONDecodeError as e:
        logger.error(f"❌ JSON Decode Error: {e}")
        return []

    except Exception as e:
        logger.error(f"❌ Failed to generate MCQs for {topic}: {e}")
        return []