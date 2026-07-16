import base64
import os
import tempfile
import traceback
from pathlib import Path

from flask import Flask, jsonify, request
from dotenv import load_dotenv

from grading_service import grade_answer
from ocr_service import extract_text_from_image

# Load environment variables from .env file
load_dotenv()


AI_PART_DIR = Path(__file__).resolve().parent

app = Flask(__name__)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


@app.route('/evaluate', methods=['POST'])
def evaluate_endpoint():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "error": "JSON body required"}), 400

    image_base64 = data.get('image_base64', '')
    model_answer = data.get('model_answer', '')
    max_score = int(data.get('max_score', 10))
    mode = data.get('mode', 'strict')

    print(f"[EVALUATE] Received request mode={mode} max_score={max_score} model_answer_len={len(model_answer)} image_base64_len={len(image_base64)}")

    if not image_base64:
        return jsonify({"success": False, "error": "image_base64 is required"}), 400
    if not model_answer:
        return jsonify({"success": False, "error": "model_answer is required"}), 400

    try:
        image_bytes = base64.b64decode(image_base64)
        print(f"[EVALUATE] Decoded image bytes: {len(image_bytes)}")
    except Exception as e:
        return jsonify({"success": False, "error": f"Invalid base64: {e}"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name
    print(f"[EVALUATE] Written temp image to {tmp_path}")

    try:
        student_answer = extract_text_from_image(tmp_path)
        print(f"[EVALUATE] Extracted text: {student_answer}")

        grading_result = grade_answer(model_answer, student_answer, max_score, mode)
        score = grading_result['score']

        return jsonify({
            "success": True,
            "grade": score,
            "extracted_text": student_answer,
            "final_similarity": round(score / max_score, 4) if max_score > 0 else 0,
            "max_score": max_score,
            "mode": mode,
            "error": None,
        })
    except Exception as e:
        exc_trace = traceback.format_exc()
        print(f"[EVALUATE] Error during evaluation: {e}\n{exc_trace}")
        return jsonify({"success": False, "error": str(e), "trace": exc_trace}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except Exception as cleanup_ex:
            print(f"[EVALUATE] Failed to delete temp file {tmp_path}: {cleanup_ex}")


@app.route('/grade', methods=['POST'])
def grade_endpoint():
    data = request.json
    model_answer = data.get('model_answer', '')
    student_answer = data.get('student_answer', '')
    max_score = int(data.get('max_score', 10))
    mode = data.get('mode', 'strict')

    if not model_answer or not student_answer:
        return jsonify({"error": "model_answer and student_answer are required"}), 400

    result = grade_answer(model_answer, student_answer, max_score, mode)
    return jsonify(result)


@app.route('/grade_from_image', methods=['POST'])
def grade_from_image_endpoint():
    if 'image' not in request.files:
        return jsonify({"error": "image file is required"}), 400

    model_answer = request.form.get('model_answer', '')
    max_score = int(request.form.get('max_score', 10))
    mode = request.form.get('mode', 'strict')

    if not model_answer:
        return jsonify({"error": "model_answer is required"}), 400

    image_file = request.files['image']
    suffix = os.path.splitext(image_file.filename)[1] or '.jpg'

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        image_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        student_answer = extract_text_from_image(tmp_path)
        result = grade_answer(model_answer, student_answer, max_score, mode)
        result['extracted_text'] = student_answer
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)


def main():
    print("Loading models... please wait")

    app.run(
        host='0.0.0.0',
        port=5001,
        debug=False,
        use_reloader=False
    )


if __name__ == '__main__':
    main()

