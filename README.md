# Evalify AI Service

The AI service responsible for extracting handwritten answers, improving OCR results, and evaluating student responses automatically for the Evalify platform.

This service works as an AI processing layer between the application backend and the language models, providing OCR extraction and intelligent grading capabilities through REST APIs.

---

## Overview

The service follows a multi-stage AI pipeline:

1. **Handwritten Answer Extraction**
   - Converts answer images into text using OCR.

2. **OCR Correction**
   - Uses an LLM to identify and correct OCR mistakes while keeping the original meaning of the student's answer.

3. **Answer Evaluation**
   - Uses an LLM-based grading system to compare the corrected answer with the model answer and generate a score based on semantic understanding.

This approach improves grading accuracy by separating text recognition, correction, and evaluation into independent steps.

---

## AI Pipeline

```
Student Answer Image
          |
          v
        OCR
          |
          v
 Extracted Text
          |
          v
   LLM Correction
          |
          v
 Corrected Answer
          |
          v
   LLM Evaluation
          |
          v
       Score
```

---

## Features

- Handwritten answer extraction
- OCR error correction using LLMs
- Semantic answer evaluation
- Automated scoring based on reference answers
- REST API integration with the backend
- Modular AI service architecture

---

## Project Structure

```
AI_part/
│
├── app_factory.py          # Flask API and service startup
├── ocr_service.py          # OCR processing logic
├── grading_service.py      # LLM correction and grading logic
│
├── latest_requirements.txt # Python dependencies
├── root/                   # Local OCR model files
└── README.md
```

---

## Setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r latest_requirements.txt
```

Create a `.env` file:

```env
LLM_API_KEY=your_api_key_here
```

---

## Running the Service

Start the Flask service:

```bash
python app_factory.py
```

The service will run on:

```
http://localhost:5001
```

Health check endpoint:

```
GET /health
```

---

## API Endpoints

### POST `/evaluate`

Main endpoint used by the backend.

It receives a student answer image and performs:

- OCR extraction
- OCR correction
- Answer grading

---

### POST `/grade`

Evaluates a text answer directly without image processing.

---

### POST `/grade_from_image`

Accepts an uploaded answer image and returns the evaluation result.

---

## Technologies

- Python
- Flask
- OCR Engine
- Large Language Models (LLMs)
- python-dotenv

---

## Notes

- OCR model files are loaded locally.
- LLMs are used for language understanding tasks such as correction and evaluation.
- The service is designed to be integrated with the main Evalify backend.

---

## Limitations

- OCR performance depends on image quality and handwriting clarity.
- Evaluation quality depends on the provided reference answer and grading instructions.