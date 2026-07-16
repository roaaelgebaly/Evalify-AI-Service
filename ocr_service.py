import os
import time
from pathlib import Path

from matplotlib import text
from ocr_corrector import correct_ocr_text

AI_PART_DIR = Path(__file__).resolve().parent
MODEL_ROOT = AI_PART_DIR / "root" / ".paddlex" / "official_models"

os.environ["PADDLEOCR_HOME"] = str(MODEL_ROOT)
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "BOS"
BASE = MODEL_ROOT


def initialize_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_detection_model_dir=str(MODEL_ROOT / "PP-OCRv5_server_det" / "inference"),
        text_recognition_model_dir=str(MODEL_ROOT / "PP-OCRv5_server_rec_infer"),
        text_det_thresh=0.2,
        text_det_box_thresh=0.4,
        text_det_unclip_ratio=2.0,
        text_det_input_shape=(3, 1024, 1024),
        device="cpu",
    )


ocr = initialize_ocr()


def extract_text_from_image(image_path):
    start = time.time()

    try:
        file_size = Path(image_path).stat().st_size
    except Exception:
        file_size = None

    print(f"[OCR] Loading image: {image_path} size={file_size}")

    result = ocr.predict(str(image_path))

    print(f"[OCR] predict time: {time.time() - start:.2f}s")
    print(f"[OCR] raw result: {result}")

    text = ""

    for res in result:
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])

        for t, s in zip(texts, scores):
            if s > 0.5:
                text += t + " "

    text = text.strip()

    print(f"[OCR] Raw OCR text:")
    print(text)

    try:
      corrected_text = correct_ocr_text(text)
    except Exception as ex:
        print(f"[OCR] OCR correction failed: {ex}")
        corrected_text = text

    return corrected_text