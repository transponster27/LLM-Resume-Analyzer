import os
import json
import re
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

def _basic_skill_extract(text: str) -> List[str]:
    # Simple baseline (keyword list) for offline mode
    SKILLS = [
        "python", "sql", "docker", "kubernetes", "aws", "sagemaker",
        "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow",
        "nlp", "llm", "transformers", "fastapi", "streamlit",
        "mlops", "git", "linux"
    ]
    lower = text.lower()
    found = [s for s in SKILLS if re.search(rf"\b{re.escape(s)}\b", lower)]
    return sorted(set(found))

def analyze_resume(text: str) -> Dict:
    """
    Returns structured resume info. Uses OpenAI if enabled, otherwise offline mock.
    """
    if LLM_PROVIDER == "mock":
        return {
            "mode": "mock",
            "skills": _basic_skill_extract(text),
            "roles": [],
            "years_of_experience": None,
            "education": [],
            "summary": "Mock mode enabled: extracted skills using a lightweight keyword baseline."
        }

    # ---- OpenAI mode ----
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY missing. Set it in .env or environment variables.")

    from openai import OpenAI  # imported here so mock mode works without openai calls
    client = OpenAI(api_key=api_key)

    prompt = f"""
    Extract the following fields from the resume text and return VALID JSON only:
    - skills (list of strings)
    - roles (list of strings)
    - years_of_experience (number or null)
    - education (list of strings)
    - summary (1-2 sentences)

    Resume text:
    {text}
    """

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        content = resp.choices[0].message.content.strip()
        return json.loads(content)  # ensures valid JSON
    except Exception as e:
        # If quota or any other API error occurs, fail gracefully
        return {
            "mode": "openai_error_fallback",
            "error": str(e),
            "skills": _basic_skill_extract(text),
            "roles": [],
            "years_of_experience": None,
            "education": [],
            "summary": "OpenAI call failed; returned a baseline extraction instead."
        }
