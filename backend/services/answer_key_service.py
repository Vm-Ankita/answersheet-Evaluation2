from utils.openrouter_client import get_openrouter_client, MODEL, Part, generate_with_retry
from utils.file_helper import get_mime_type
from utils.json_helper import parse_json_object


def build_answer_key_prompt(question_nos: list[str]) -> str:
    q_list = ", ".join(question_nos)
    return f"""
You are reading a model answer key / marking scheme.

The question numbers are: {q_list}

Extract the model answer for each question from this document.

Return ONLY a valid JSON object in this exact format (no markdown, no extra text):
{{
  "Q1": "Complete model answer for Q1 including all key points",
  "Q2": "Complete model answer for Q2 including all key points"
}}

Rules:
- Include ALL key points, definitions, steps, and marking criteria
- Preserve numerical methods, formulas, derivations, tables, diagram requirements, labels, code, algorithms, and rubric splits when present
- Do not assume any subject, university, or discipline
- If the answer key contains a diagram, table, graph, chemical/pharmacy structure, biological/anatomical figure, circuit, UML/ER diagram, flowchart, map, sketch, or construction, describe the scoring-relevant parts
- Do not invent answers for missing question numbers; return an empty string for a listed question only when the key truly has no answer for it
- Return ONLY the JSON, nothing else
"""


def extract_answer_key(file_path: str, question_nos: list[str]) -> dict[str, str]:
    client = get_openrouter_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    mime_type = get_mime_type(file_path)
    prompt = build_answer_key_prompt(question_nos)

    response = generate_with_retry(
        client, MODEL,
        contents=[
            Part.from_bytes(data=file_bytes, mime_type=mime_type),
            Part.from_text(text=prompt),
        ],
    )

    return parse_json_object(response.text)
