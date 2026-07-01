from utils.openrouter_client import get_openrouter_client, MODEL, Part, generate_with_retry
from utils.file_helper import get_mime_type
from utils.json_helper import parse_json_object
from schemas.response import ExtractedQuestion


QUESTION_EXTRACTION_PROMPT = """
You are an expert at reading question papers.

Carefully read the provided question paper and extract ALL questions with their marks.

Return ONLY a valid JSON object in this exact format (no markdown, no extra text):
{
  "questions": [
    {"question_no": "Q1", "question": "Full question text here", "marks": 5},
    {"question_no": "Q2", "question": "Full question text here", "marks": 10}
  ]
}

Rules:
- Extract every question, including sub-questions (Q1a, Q1b, etc.)
- Include exact marks for each question
- Preserve the visible question numbering exactly and consistently
- Do not assume any subject, university, or discipline
- If a question contains or refers to a diagram, table, graph, formula, code block, case data, or image-based prompt, include that context in the question text
- Do not invent questions or marks
- Return ONLY the JSON, nothing else
"""


def extract_questions(file_path: str) -> list[ExtractedQuestion]:
    client = get_openrouter_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    mime_type = get_mime_type(file_path)

    response = generate_with_retry(
        client, MODEL,
        contents=[
            Part.from_bytes(data=file_bytes, mime_type=mime_type),
            Part.from_text(text=QUESTION_EXTRACTION_PROMPT),
        ],
    )

    data = parse_json_object(response.text)
    return [ExtractedQuestion(**q) for q in data.get("questions", [])]
