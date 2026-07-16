import os
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


OCR_CORRECTION_PROMPT = """
You are an OCR text correction assistant.

The following text was extracted from a handwritten exam answer using OCR.

Correct ONLY obvious OCR mistakes.

Rules:
- Do NOT add information that is not present.
- Do NOT infer missing concepts.
- Do NOT rewrite or improve the student's answer.
- Preserve the student's intended meaning.
- Fix only:
  - spelling mistakes
  - broken words (e.g. "inver ted" -> "inverted")
  - merged words (e.g. "documentsand" -> "documents and")
  - obvious spacing errors
  - obvious punctuation errors
- If you are uncertain, keep the original text.
Do not change sentence structure or wording unless required to fix an obvious OCR error.
Return ONLY the corrected text.

OCR Text:
{ocr_text}
"""


def initialize_groq() -> Optional[Groq]:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    return Groq(api_key=api_key)


groq_client = initialize_groq()


def correct_ocr_text(ocr_text: str) -> str:

    if not ocr_text.strip():
        return ""

    prompt = OCR_CORRECTION_PROMPT.format(
        ocr_text=ocr_text
    )

    print("[OCR-CORRECTOR] Sending text to Groq...")

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        top_p=1,
    )

    corrected = response.choices[0].message.content.strip()

    print("[OCR-CORRECTOR] Before:")
    print(ocr_text)

    print("[OCR-CORRECTOR] After:")
    print(corrected)

    return corrected