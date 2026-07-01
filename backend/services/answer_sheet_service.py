

import json
import logging
from io import BytesIO
from utils.openrouter_client import get_openrouter_client, MODEL, Part, generate_with_retry
from utils.file_helper import get_mime_type
from utils.json_helper import parse_json_object

logger = logging.getLogger("answer_sheet_service")


NOT_ATTEMPTED_ALIASES = {
    "",
    "-",
    "--",
    "—",
    "n/a",
    "na",
    "nil",
    "none",
    "no answer",
    "not answered",
    "not attempted",
    "unanswered",
    "blank",
    "skipped",
}

OCR_FLAGS = {"UNREADABLE", "IMAGE_QUALITY_POOR", "PAGE_CROPPED", "NOT_ATTEMPTED"}
MAPPING_AUDIT_MIN_CONFIDENCE = 0.65
REVIEW_MAPPING_CONFIDENCE = 0.69
VERY_LOW_MAPPING_CONFIDENCE = 0.30
PDF_EXTRACTION_CHUNK_SIZE = 4


def _normalise_answer(value) -> str:
    if value is None:
        return "NOT_ATTEMPTED"

    answer = str(value).strip()
    normalised = " ".join(answer.lower().replace("_", " ").split())
    if normalised in NOT_ATTEMPTED_ALIASES:
        return "NOT_ATTEMPTED"

    upper_answer = answer.upper()
    if upper_answer in OCR_FLAGS:
        return upper_answer

    return answer


def _compact_text(text: str, limit: int = 1800) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rsplit(" ", 1)[0] + "..."


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalise_pages(value) -> list[int]:
    if not isinstance(value, list):
        return []

    pages = []
    for page in value:
        try:
            page_number = int(page)
        except (TypeError, ValueError):
            continue
        if page_number > 0:
            pages.append(page_number)

    return sorted(set(pages))


def _get_pdf_page_count(file_path: str, mime_type: str) -> int | None:
    """Returns total page count if the file is a PDF, else None."""
    if mime_type != "application/pdf":
        return None
    try:
        from pypdf import PdfReader
        return len(PdfReader(file_path).pages)
    except Exception as e:
        logger.warning(f"Could not determine PDF page count: {e}")
        return None


def _iter_pdf_page_chunks(file_path: str, total_pages: int, chunk_size: int = PDF_EXTRACTION_CHUNK_SIZE):
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(file_path)
    for start_index in range(0, total_pages, chunk_size):
        writer = PdfWriter()
        end_index = min(start_index + chunk_size, total_pages)

        for page_index in range(start_index, end_index):
            writer.add_page(reader.pages[page_index])

        buffer = BytesIO()
        writer.write(buffer)
        yield start_index + 1, end_index, buffer.getvalue()


def build_answer_extraction_prompt(
    questions: list[dict],
    total_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
) -> str:
    question_list_text = "\n".join(
        f'- {q["question_no"]}: {_compact_text(q.get("question", ""), 1200)}'
        for q in questions
    )
    question_nos_str = ", ".join(q["question_no"] for q in questions)

    page_accounting_instruction = ""
    if total_pages and page_range:
        start_page, end_page = page_range
        page_accounting_instruction = f"""
CRITICAL - PAGE RANGE ACCOUNTING:
The attached file contains ONLY original answer-sheet pages {start_page} to {end_page} from a {total_pages}-page document.
- Use original page numbers in every "pages" array.
- Extract only content visible in pages {start_page} to {end_page}.
- If a question has no visible content in this page range, use "NOT_ATTEMPTED" for this chunk only.
- Do not infer from pages outside this range.
- Before returning, verify that every page from {start_page} to {end_page} with meaningful academic content appears in the "pages" array of at least one question.
"""
    elif total_pages:
        page_accounting_instruction = f"""
CRITICAL — PAGE ACCOUNTING:
The document has exactly {total_pages} pages.
Before returning your answer, verify that every page from 1 to {total_pages} appears in the "pages" array of AT LEAST ONE question below.
- Do not silently skip a page just because it's near the end of the document or doesn't clearly start with a question number.
- If a page contains handwriting/an answer but you are unsure which question it belongs to, assign it to your best-guess question and set mapping_confidence to 0.3 or lower. Do NOT mark a question "NOT_ATTEMPTED" if any unassigned page could plausibly belong to it.
- Only mark a question "NOT_ATTEMPTED" if you have checked all {total_pages} pages and found no content for it.
"""

    return f"""
You are an expert at reading handwritten student answer sheets.

The exam has the following questions:
{question_list_text}
{page_accounting_instruction}
Carefully read the ENTIRE answer sheet (all pages) and extract the answer written for each question.

This is a subject-agnostic ERP evaluation engine. Do not assume any subject, branch, university, or answer format.

IMPORTANT RULES FOR MULTI-PAGE ANSWERS:
- An answer may continue across multiple pages. Keep it attached to the same question.
- Do NOT split an answer just because of a page break.

LABEL-FIRST MAPPING:
- A page with NO question label at the top is a CONTINUATION of the most recently labeled question before it — do NOT assign it to the next question that starts after it.
- Example: if page 5 has no label and page 6 starts with "Q3-B", page 5 belongs to whichever question was labeled before page 5, NOT to Q3-B.
- When a new question starts mid-document, its "pages" array should start from the page where the student WROTE the question label, not from any preceding unlabeled diagram or continuation page.
- Preserve the question number written by the student whenever visible.
- Never map an answer to a later section merely because the sub-part letter matches. Q2-B and Q3-B are different questions.
- Use page sequence, visible answer numbering, headings, semantic similarity, OCR position, and answer continuity to confirm the target question.
- Avoid mapping the same answer body to multiple unrelated questions.
- Maintain answer order. If two mappings are plausible, prefer the one consistent with page order and visible numbering.
- If you are unsure, keep mapping_confidence below 0.50. Do not present a guess as high confidence.

IMPORTANT - ATTEMPT DETECTION:
- A question is attempted if there is any meaningful academic content: handwriting, sentences, keywords, definitions, formulas, equations, calculations, derivations, tables, diagrams, graphs, charts, code, pseudocode, algorithms, maps, labelled sketches, engineering drawings, pharmacy/chemical/biological/anatomical diagrams, circuits, UML, ER diagrams, flowcharts, architecture diagrams, geometric constructions, or any other academic representation.
- If a page contains a diagram/table/graph/sketch with little or no readable text, describe it in the answer field instead of returning NOT_ATTEMPTED.
- Only use NOT_ATTEMPTED when there is genuinely no meaningful answer content for that question after checking every page.
- If content exists but the target question is uncertain, assign it to the best question with low mapping_confidence; do not erase it.

IMPORTANT - JSON SIZE AND VALIDITY:
- Do not transcribe every line of long answers. In "answer", return a compact scoring-relevant summary with key steps, formulas, values, labels, diagram/table descriptions, and final conclusions.
- Keep each "answer" under 1500 characters unless more detail is absolutely necessary to avoid losing marks-relevant evidence.
- Escape quotes and line breaks correctly so the response is valid JSON.
- Finish and close the JSON object. Never return partial JSON.

IMPORTANT — QUESTION NUMBERS:
- Only use the exact question numbers listed above as keys in your output: {question_nos_str}
- Do NOT invent, rename, or add any question number that is not in this list.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "Q1-A": {{
    "answer": "Compact scoring-relevant answer evidence",
    "pages": [1],
    "mapping_confidence": 0.95,
    "detected_question_no": "Q1-A",
    "content_types": ["text", "diagram"],
    "mapping_reason": "Student wrote Q1-A"
  }}
}}

The question numbers to extract are: {question_nos_str}

Mapping confidence guide:
- 0.90-1.00 = Student clearly wrote the question number
- 0.70-0.89 = Inferred from context, confident
- 0.50-0.69 = Ambiguous
- 0.00-0.49 = Very uncertain

Special answer values:
- "UNREADABLE"          → completely illegible
- "IMAGE_QUALITY_POOR"  → too blurry to read
- "PAGE_CROPPED"        → answer cut off
- "NOT_ATTEMPTED"       → question skipped (only use this after checking ALL pages)

Return ONLY the JSON, nothing else.
"""


def _check_missing_pages(normalised: dict, total_pages: int | None) -> list[int]:
    """Returns list of page numbers not covered by any question's pages array."""
    if not total_pages:
        return []
    covered = set()
    for val in normalised.values():
        covered.update(val.get("pages", []))
    return [p for p in range(1, total_pages + 1) if p not in covered]


def _first_page(answer_data: dict) -> int:
    pages = answer_data.get("pages") or []
    if not pages:
        return 10**9
    numeric_pages = _normalise_pages(pages)
    return min(numeric_pages) if numeric_pages else 10**9


def _merge_answer_sources(question_no: str, sources: list[dict]) -> dict:
    ordered = sorted(sources, key=lambda item: (_first_page(item["data"]), item["source_id"]))
    answers = []
    pages = []
    confidences = []
    content_types = []

    for source in ordered:
        data = source["data"]
        answer = _normalise_answer(data.get("answer"))
        if answer in OCR_FLAGS:
            continue
        answers.append(f"[Answer segment pages {data.get('pages') or []}]\n{answer}")
        pages.extend(data.get("pages") or [])
        confidences.append(_safe_float(data.get("mapping_confidence"), 0.5))
        if isinstance(data.get("content_types"), list):
            content_types.extend(str(item) for item in data["content_types"])

    unique_pages = _normalise_pages(pages)
    confidence = min(confidences) if confidences else 0.5

    return {
        "answer": "\n\n".join(answers) if answers else "NOT_ATTEMPTED",
        "pages": unique_pages,
        "mapping_confidence": confidence,
        "content_types": sorted(set(content_types)),
        "mapping_audit_note": f"Mapped/merged answer source(s) for {question_no}",
    }


def _build_mapping_audit_prompt(questions: list[dict], answer_sources: list[dict]) -> str:
    question_text = "\n".join(
        f'- {q["question_no"]}: {_compact_text(q.get("question", ""), 1200)}'
        for q in questions
    )
    source_text = "\n".join(
        (
            f'- {src["source_id"]} (currently under {src["current_question_no"]}, '
            f'pages {src["pages"]}): {_compact_text(src["answer"], 2200)}'
        )
        for src in answer_sources
    )
    question_nos = ", ".join(q["question_no"] for q in questions)
    source_ids = ", ".join(src["source_id"] for src in answer_sources)

    return f"""
You are auditing answer-sheet question mapping before marks are awarded.

Your job is to match extracted answer SOURCES to the correct question IDs by reading the answer content and the question text.

QUESTIONS:
{question_text}

EXTRACTED ANSWER SOURCES:
{source_text}

VALID QUESTION IDS: {question_nos}
VALID SOURCE IDS: {source_ids}

Critical rules:
- Do not trust the current question number. It may be wrong.
- Match by visible student question number if present, otherwise by page sequence, answer heading, OCR position, answer subject/content, and continuation context.
- Q2-B and Q3-B are different questions. Never match by suffix letter alone.
- One source_id can be used for only one final question.
- A final question may use multiple source_ids when they are continuations of the same answer.
- If a source appears to be a continuation, attach it to the same final question as the earlier part.
- Diagrams, graphs, tables, formulas, calculations, code, and labelled sketches are valid answer content. Do not treat visual or symbolic answers as blank.
- Preserve real answer content even when the mapping is uncertain by assigning it with low confidence instead of marking it not attempted.
- If a source has a plausible best question but confidence is below {MAPPING_AUDIT_MIN_CONFIDENCE}, assign it to that question with the low confidence value so faculty review can see it.
- Put a source in unassigned_source_ids only when it has no plausible relationship to any valid question.
- If a question has no matching source, use an empty source_ids list for that question.
- Include every VALID QUESTION ID exactly once inside assignments, even when source_ids is empty.

Return ONLY a valid JSON object in this exact shape:
{{
  "assignments": {{
    "Q1-A": {{
      "source_ids": ["S1"],
      "confidence": 0.95,
      "reason": "The answer content matches this question"
    }}
  }},
  "unassigned_source_ids": []
}}
"""


def _answer_sources_from_mapping(normalised: dict[str, dict]) -> list[dict]:
    sources = []
    for q_no, data in normalised.items():
        answer = _normalise_answer(data.get("answer"))
        if answer in OCR_FLAGS:
            continue
        sources.append({
            "source_id": f"S{len(sources) + 1}",
            "current_question_no": q_no,
            "answer": answer,
            "pages": data.get("pages") or [],
            "data": data,
        })
    return sources


def _audit_and_rebuild_mapping(normalised: dict[str, dict], questions: list[dict]) -> dict[str, dict]:
    answer_sources = _answer_sources_from_mapping(normalised)
    valid_question_nos = {q["question_no"] for q in questions}

    if not answer_sources:
        return normalised

    prompt = _build_mapping_audit_prompt(questions, answer_sources)
    client = get_openrouter_client()
    response = generate_with_retry(client, MODEL, [Part.from_text(text=prompt)])
    audit = parse_json_object(response.text)

    assignments = audit.get("assignments", {})
    if not isinstance(assignments, dict):
        raise ValueError("Mapping audit returned invalid assignments format.")

    source_by_id = {src["source_id"]: src for src in answer_sources}
    used_source_ids = set()
    rebuilt = {
        q_no: {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}
        for q_no in valid_question_nos
    }

    for question in questions:
        q_no = question["question_no"]
        assignment = assignments.get(q_no)
        if assignment is None:
            logger.warning(f"{q_no}: missing from mapping audit response; forcing manual review.")
            rebuilt[q_no]["mapping_confidence"] = VERY_LOW_MAPPING_CONFIDENCE
            continue
        if not isinstance(assignment, dict):
            logger.warning(f"{q_no}: invalid mapping audit assignment; forcing manual review.")
            rebuilt[q_no]["mapping_confidence"] = VERY_LOW_MAPPING_CONFIDENCE
            continue

        source_ids = assignment.get("source_ids") or []
        if not isinstance(source_ids, list):
            logger.warning(f"{q_no}: invalid source_ids in mapping audit; forcing manual review.")
            rebuilt[q_no]["mapping_confidence"] = VERY_LOW_MAPPING_CONFIDENCE
            continue

        audit_confidence = _safe_float(assignment.get("confidence"), 0.0)

        selected_sources = []
        assignment_had_problem = False
        for source_id in source_ids:
            if source_id in used_source_ids:
                logger.warning(f"{q_no}: source {source_id} already used; ignoring duplicate assignment.")
                assignment_had_problem = True
                continue
            source = source_by_id.get(source_id)
            if not source:
                logger.warning(f"{q_no}: mapping audit returned unknown source {source_id}; ignoring.")
                assignment_had_problem = True
                continue
            selected_sources.append(source)
            used_source_ids.add(source_id)

        if not selected_sources:
            if source_ids or assignment_had_problem:
                rebuilt[q_no]["mapping_confidence"] = VERY_LOW_MAPPING_CONFIDENCE
            elif audit_confidence < MAPPING_AUDIT_MIN_CONFIDENCE:
                rebuilt[q_no]["mapping_confidence"] = min(
                    rebuilt[q_no]["mapping_confidence"],
                    max(audit_confidence, VERY_LOW_MAPPING_CONFIDENCE),
                )
            continue

        rebuilt[q_no] = _merge_answer_sources(q_no, selected_sources)
        rebuilt[q_no]["mapping_confidence"] = min(rebuilt[q_no]["mapping_confidence"], audit_confidence)
        rebuilt[q_no]["mapping_audit_reason"] = assignment.get("reason", "")

        if audit_confidence < MAPPING_AUDIT_MIN_CONFIDENCE:
            logger.warning(
                f"{q_no}: preserving low-confidence mapped answer "
                f"({audit_confidence:.2f}) for scoring and manual review."
            )
            rebuilt[q_no]["mapping_confidence"] = min(
                rebuilt[q_no]["mapping_confidence"],
                max(audit_confidence, VERY_LOW_MAPPING_CONFIDENCE),
            )

        moved_from = [src["current_question_no"] for src in selected_sources if src["current_question_no"] != q_no]
        if moved_from:
            logger.warning(f"{q_no}: mapping audit moved answer source(s) from {moved_from} to {q_no}.")
            rebuilt[q_no]["mapping_confidence"] = min(
                rebuilt[q_no]["mapping_confidence"],
                REVIEW_MAPPING_CONFIDENCE,
            )
        if assignment_had_problem:
            rebuilt[q_no]["mapping_confidence"] = min(
                rebuilt[q_no]["mapping_confidence"],
                REVIEW_MAPPING_CONFIDENCE,
            )

    for source in answer_sources:
        if source["source_id"] not in used_source_ids:
            logger.warning(
                f"Mapping audit left {source['source_id']} from {source['current_question_no']} "
                f"(pages {source['pages']}) unassigned."
            )
            current_q_no = source["current_question_no"]
            if current_q_no in rebuilt and rebuilt[current_q_no]["answer"] == "NOT_ATTEMPTED":
                rebuilt[current_q_no]["mapping_confidence"] = min(
                    rebuilt[current_q_no]["mapping_confidence"],
                    VERY_LOW_MAPPING_CONFIDENCE,
                )

    for q_no, data in normalised.items():
        answer = _normalise_answer(data.get("answer"))
        if q_no in rebuilt and answer in OCR_FLAGS and answer != "NOT_ATTEMPTED":
            rebuilt[q_no] = data

    return rebuilt


def _repair_answer_extraction_json(raw_text: str, questions: list[dict]) -> dict:
    question_nos = ", ".join(q["question_no"] for q in questions)
    prompt = f"""
Repair the following malformed answer-extraction JSON.

Return ONLY one valid JSON object. Do not use markdown.

Rules:
- Keep only these question IDs as top-level keys: {question_nos}
- Preserve recovered answer evidence, pages, mapping_confidence, detected_question_no, content_types, and mapping_reason where possible.
- Escape all quotes, backslashes, and line breaks correctly.
- If a question object cannot be recovered, return it as:
  {{"answer":"NOT_ATTEMPTED","pages":[],"mapping_confidence":0.3,"detected_question_no":null,"content_types":[],"mapping_reason":"Could not recover malformed extraction JSON"}}
- Do not invent new answer content.
- Close every string, object, and array.

MALFORMED JSON:
{raw_text}
"""
    client = get_openrouter_client()
    response = generate_with_retry(
        client,
        MODEL,
        [Part.from_text(text=prompt)],
        max_retries=1,
        max_tokens=16000,
    )
    return parse_json_object(response.text)


def _parse_or_repair_extraction_response(raw_text: str, questions: list[dict]) -> dict:
    try:
        return parse_json_object(raw_text)
    except json.JSONDecodeError as e:
        logger.warning(
            f"Answer extraction returned malformed JSON; attempting one repair. "
            f"Raw preview: {raw_text[:300]}"
        )
        try:
            return _repair_answer_extraction_json(raw_text, questions)
        except Exception:
            logger.error(f"Failed to parse repaired answer extraction response. Raw: {raw_text[:300]}")
            raise e


def _normalise_extraction_result(result: dict, questions: list[dict]) -> dict[str, dict]:
    valid_question_nos = {q["question_no"] for q in questions}
    normalised = {}

    for q_no, val in result.items():
        if q_no not in valid_question_nos:
            logger.warning(f"Model returned unrecognised question number '{q_no}' — discarding.")
            continue
        if isinstance(val, str):
            normalised[q_no] = {"answer": _normalise_answer(val), "pages": [], "mapping_confidence": 0.7}
        elif isinstance(val, dict):
            normalised[q_no] = {
                "answer": _normalise_answer(val.get("answer", "NOT_ATTEMPTED")),
                "pages": _normalise_pages(val.get("pages", [])),
                "mapping_confidence": _safe_float(val.get("mapping_confidence"), 0.7),
                "detected_question_no": str(val.get("detected_question_no", "") or "").strip(),
                "content_types": val.get("content_types", []) if isinstance(val.get("content_types", []), list) else [],
                "mapping_reason": str(val.get("mapping_reason", "") or "").strip(),
            }

    return normalised


def _merge_chunk_extractions(chunk_mappings: list[dict[str, dict]], questions: list[dict]) -> dict[str, dict]:
    valid_question_nos = [q["question_no"] for q in questions]
    merged = {}

    for q_no in valid_question_nos:
        sources = []
        for chunk_index, mapping in enumerate(chunk_mappings, start=1):
            data = mapping.get(q_no)
            if not data:
                continue
            answer = _normalise_answer(data.get("answer"))
            if answer == "NOT_ATTEMPTED":
                continue
            sources.append({
                "source_id": f"C{chunk_index}",
                "data": data,
            })

        if sources:
            merged[q_no] = _merge_answer_sources(q_no, sources)
        else:
            merged[q_no] = {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}

    return merged


def _extract_answers_from_pdf_chunks(
    file_path: str,
    questions: list[dict],
    total_pages: int,
) -> dict[str, dict]:
    client = get_openrouter_client()
    chunk_mappings = []

    for start_page, end_page, chunk_bytes in _iter_pdf_page_chunks(file_path, total_pages):
        logger.info(f"Extracting answer evidence from PDF pages {start_page}-{end_page}.")
        prompt = build_answer_extraction_prompt(
            questions,
            total_pages=total_pages,
            page_range=(start_page, end_page),
        )

        response = generate_with_retry(
            client,
            MODEL,
            contents=[
                Part.from_bytes(data=chunk_bytes, mime_type="application/pdf"),
                Part.from_text(text=prompt),
            ],
            max_tokens=12000,
        )

        result = _parse_or_repair_extraction_response(response.text, questions)
        chunk_mappings.append(_normalise_extraction_result(result, questions))

    return _merge_chunk_extractions(chunk_mappings, questions)


def extract_answers(file_path: str, questions: list[dict]) -> dict[str, dict]:
    logger.info(f"Extracting answers from: {file_path} for {len(questions)} questions.")
    client = get_openrouter_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()
    logger.info(f"Answer sheet loaded: {len(file_bytes)} bytes.")

    mime_type = get_mime_type(file_path)
    total_pages = _get_pdf_page_count(file_path, mime_type)
    if total_pages:
        logger.info(f"Document has {total_pages} pages.")

    if mime_type == "application/pdf" and total_pages and total_pages > PDF_EXTRACTION_CHUNK_SIZE:
        logger.info(
            f"Using chunked PDF extraction: {total_pages} pages, "
            f"{PDF_EXTRACTION_CHUNK_SIZE} pages per chunk."
        )
        normalised = _extract_answers_from_pdf_chunks(file_path, questions, total_pages)
        normalised = _audit_and_rebuild_mapping(normalised, questions)

        missing_pages = _check_missing_pages(normalised, total_pages)
        if missing_pages:
            logger.warning(
                f"Pages not accounted for in any answer mapping: {missing_pages}. "
                "Not applying a blanket penalty: pages may be blank, covers, or instructions."
            )

        logger.info(f"Answers extracted for: {list(normalised.keys())}")
        return normalised

    prompt = build_answer_extraction_prompt(questions, total_pages)

    try:
        response = generate_with_retry(
            client, MODEL,
            contents=[
                Part.from_bytes(data=file_bytes, mime_type=mime_type),
                Part.from_text(text=prompt),
            ],
            max_tokens=16000,
        )
    except Exception as e:
        logger.error(f"Answer extraction failed: {e}")
        raise

    result = _parse_or_repair_extraction_response(response.text, questions)
    normalised = _normalise_extraction_result(result, questions)

    valid_question_nos = {q["question_no"] for q in questions}

    for q_no in valid_question_nos:
        normalised.setdefault(
            q_no,
            {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0},
        )

    normalised = _audit_and_rebuild_mapping(normalised, questions)

    missing_pages = _check_missing_pages(normalised, total_pages)
    if missing_pages:
        logger.warning(
            f"Pages not accounted for in any answer mapping: {missing_pages}. "
            "Not applying a blanket penalty: pages may be blank, covers, or instructions."
        )

    logger.info(f"Answers extracted for: {list(normalised.keys())}")
    return normalised
