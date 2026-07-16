from pathlib import Path

from grading_service import grade_answer
from ocr_service import extract_text_from_image


AI_PART_DIR = Path(__file__).resolve().parent


def main():
    print("Loading models... please wait")
    image_path = AI_PART_DIR / "D:\\evalify\\AI_part\\IR.png"
    model_answer = ("Index representation ways are Forward Index and Inverted Index, Inverted Index is better beacause Key is a term, value is a list of documents. Provides faster processing at query time.")
    max_score = 10
    mode = "lenient"

    student_answer = extract_text_from_image(image_path)
    print("Extracted text:", student_answer)

    result = grade_answer(model_answer, student_answer, max_score, mode)
    print("RESULT:", result)


if __name__ == '__main__':
    main()
