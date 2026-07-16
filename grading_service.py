import json
import os
import re
from typing import Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv
from groq import Groq


STRICT_PROMPT = """You are an exam grader.

Model Answer: {model_answer}
Student Answer(May have simple OCR errors): {student_answer}
Max Score: {max_score}

Grade based on meaning and key concepts, not exact wording.
Strict mode: full marks if all key points are covered.
Reply with ONLY: {{"score": <integer from 0 to {max_score}>}}"""

LENIENT_PROMPT = """You are a lenient exam grader.

Model Answer: {model_answer}
Student Answer(May have simple OCR errors): {student_answer}
Max Score: {max_score}

Be generous. Only deduct marks for clearly wrong or completely missing key concepts.
If the student understood the main idea, give them most of the marks.
Reply with ONLY: {{"score": <integer from 0 to {max_score}>}}"""

MEANING_PROMPT = LENIENT_PROMPT


# Load environment variables from .env file
load_dotenv()


def initialize_groq() -> Optional[object]:
    """
    Initialize and configure the Groq API client.
    Reads API key from GROQ_API_KEY environment variable.
    """

    api_key = os.getenv('GROQ_API_KEY')

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable not set. "
            "Please create a .env file with: GROQ_API_KEY=your_api_key_here"
        )

    client = Groq(
        api_key=api_key
    )

    return client

# Initialize Groq client at module load time
groq_client = initialize_groq()


def grade_answer(model_answer: str, student_answer: str,
                 max_score: int = 10, mode: str = 'strict') -> dict:

    mode_lower = mode.lower()

    if mode_lower in ('strict',):
        prompt_template = STRICT_PROMPT
    else:
        prompt_template = LENIENT_PROMPT

    prompt = prompt_template.format(
        model_answer=model_answer,
        student_answer=student_answer,
        max_score=max_score,
    )

    print(f"[GRADE] Generating prompt for mode={mode_lower} max_score={max_score}")
    print(f"[GRADE] Prompt:\n{prompt}\n---END PROMPT---")

    try:
        response = groq_client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0,
    top_p=1
)

    except Exception as ex:
        print(f"[GRADE] Groq API request failed: {ex}")
        raise

    print(f"[GRADE] Groq response received")

    response_text = response.choices[0].message.content

    print(f"[GRADE] Groq response text:\n{response_text}\n---END RESPONSE---")


    try:
        raw = response_text.strip()
        raw = raw.replace('\n', '').replace(' ', '')

        match = re.search(r'\{.*?\}', raw, re.DOTALL)

        if match:
            try:
                score = max(
                    0,
                    min(
                        int(json.loads(match.group()).get('score', 0)),
                        max_score
                    )
                )

                print(f"[GRADE] Extracted score: {score}")

                return {"score": score}

            except Exception as ex:
                raise ValueError(
                    f"Failed to parse score from LLM response {match.group()}: {ex}"
                )

        else:
            raise ValueError(f"Invalid LLM response: {raw}")

    except Exception as ex:
        print(f"[GRADE] Failed to parse Groq response: {ex}")
        raise