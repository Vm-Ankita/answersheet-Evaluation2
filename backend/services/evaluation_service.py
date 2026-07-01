import json
import math
import logging
import re
import urllib.request
from utils.openrouter_client import get_openrouter_client, MODEL, Part, generate_with_retry
from utils.json_helper import parse_json_object
from schemas.response import ExtractedQuestion, QuestionResult

logger = logging.getLogger("evaluation_service")

# ── Special answer flags ──────────────────────────────────────────────────────

OCR_ISSUES = {
    "UNREADABLE": "Handwriting unreadable",
    "IMAGE_QUALITY_POOR": "Image quality poor",
    "PAGE_CROPPED": "Page appears cropped or incomplete",
    "NOT_ATTEMPTED": "Question not attempted by student",
}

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

ACADEMIC_CONTENT_HINTS = {
    "definition", "explain", "diagram", "figure", "graph", "chart", "table",
    "formula", "equation", "calculation", "derivation", "proof", "algorithm",
    "pseudocode", "code", "flowchart", "circuit", "uml", "er diagram",
    "structure", "reaction", "anatomy", "labelled", "sketch", "map",
    "case study", "journal", "ledger", "balance sheet", "theorem",
}

SEGMENT_LABEL_RE = re.compile(r"\[answer segment pages? [^\]]*\]", re.IGNORECASE)


def _normalise_student_answer(value) -> str:
    if value is None:
        return "NOT_ATTEMPTED"

    answer = str(value).strip()
    normalised = " ".join(answer.lower().replace("_", " ").split())
    if normalised in NOT_ATTEMPTED_ALIASES:
        return "NOT_ATTEMPTED"

    upper_answer = answer.upper()
    if upper_answer in OCR_ISSUES:
        return upper_answer

    return answer


def has_meaningful_answer_content(value) -> bool:
    answer = _normalise_student_answer(value)
    if answer in OCR_ISSUES:
        return False

    text = SEGMENT_LABEL_RE.sub(" ", answer)
    text = " ".join(text.strip().split())
    if not text:
        return False

    normalised = text.lower().replace("_", " ")
    if normalised in NOT_ATTEMPTED_ALIASES:
        return False

    alnum_chars = re.findall(r"[A-Za-z0-9]", text)
    if len(alnum_chars) >= 8:
        return True

    if any(hint in normalised for hint in ACADEMIC_CONTENT_HINTS):
        return True

    # Mathematical, tabular, code-like, or labelled diagram notation can be
    # meaningful even when OCR extracts only a small amount of text.
    if re.search(r"[=+\-*/^<>∑√π≈≤≥]|[A-Za-z]\s*[:=]\s*[^,\s]+|\d+\s*[.)]", text):
        return True

    return False


# ── Image downloader ──────────────────────────────────────────────────────────

def _download_image(url: str):
    if not url:
        return None
    try:
        logger.info(f"Downloading image: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            image_bytes = resp.read()
            content_type = resp.headers.get("Content-Type", "image/png")
            mime = content_type.split(";")[0].strip()
            if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
                mime = "image/png"
            logger.info(f"Image downloaded: {len(image_bytes)} bytes, {mime}")
            return image_bytes, mime
    except Exception as e:
        logger.warning(f"Could not download image from {url}: {e}")
        return None


# ── Whole number scoring ──────────────────────────────────────────────────────

def _whole_score(score: float) -> float:
    return float(math.floor(score + 0.5))


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp_score(score: float, marks: float) -> float:
    score = min(_safe_float(score, 0.0), marks)
    score = max(0.0, score)
    return _whole_score(score)


def _clamp_confidence(confidence: float) -> float:
    return max(0.0, min(1.0, _safe_float(confidence, 0.5)))


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_eval_prompt_with_key(question: str, marks: float, answer_key: str, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

TOTAL MARKS: {marks}

MODEL ANSWER / ANSWER KEY:
{answer_key}

STUDENT'S ANSWER:
{student_answer}

Evaluate the student's answer against the model answer. Be a fair and slightly lenient examiner — award full marks for correct core concepts even if wording, examples, or minor details differ from the model answer. Only deduct marks for clearly incorrect or missing content, not for incomplete phrasing or missing minor specifics.

Use a deterministic, subject-agnostic rubric:
- First identify the answer content type: theory, definition, numerical solution, derivation, proof, formula, equation, table, diagram, graph, code, algorithm, case study, legal/accounting/design/research answer, or mixed content.
- Award marks only for evidence present in the student's answer. Do not infer missing work.
- Diagrams, graphs, tables, charts, chemical/pharmacy structures, biological/anatomical diagrams, circuits, UML/ER diagrams, flowcharts, architecture diagrams, maps, sketches, and geometric constructions are valid answer content. If such content is described in STUDENT'S ANSWER, do not say the diagram is missing.
- Apply the same scoring standard every time for the same evidence.

For numerical, procedural, or step-by-step problems (e.g. scheduling algorithms, page replacement, Banker's algorithm, Gantt charts, calculations):
- Compare the student's answer step-by-step against the model answer's method — do not just check if the final number matches.
- Mentally divide the available marks among setup/known data, method or formula, correct intermediate steps, final result, and required diagram/presentation. Award the marks earned in each completed component.
- Award full credit for every correct step up to the first actual error. If later work follows consistently from one earlier arithmetic or transcription error, apply one proportional deduction for that error instead of repeatedly penalizing every dependent step.
- A wrong or missing final answer must not erase credit for a correct setup, valid method, correct formulas, or correct intermediate results.
- Accept any academically valid alternative method or standard convention, even when it differs from the model answer. Do not label a method incorrect without verifying the assumptions under which it is valid.
- For a partially correct or incomplete answer, assign marks in proportion to the amount, importance, and quality of correct work demonstrated. Reserve 0 only for no relevant correct work or a fundamentally irrelevant approach.
- Clearly state in "missing_points" exactly which step went wrong, rather than marking the whole answer as incorrect.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point 1 the student missed>"],
  "confidence": <float between 0.0 and 1.0>,
  "review_issue": "NONE | HANDWRITING_UNCLEAR | ANSWER_INCOMPLETE | EXTRACTION_ISSUE | WRONG_QUESTION_MAPPING"
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- If STUDENT'S ANSWER is blank, says not attempted, or contains no meaningful academic content, score must be 0.
- If STUDENT'S ANSWER appears to answer a different question than QUESTION, score must be 0 and confidence must be <= 0.40.
- EXCEPTION: if the answer contains BOTH content matching this question AND content from a different question (e.g. a diagram from a previous answer followed by the actual solution), evaluate ONLY the content that matches this question and ignore the rest. Do not score 0 just because unrelated content appears at the start of the extracted answer.
- missing_points should be [] if answer is complete
- review_issue must be NONE for every readable, fully extracted answer, regardless of score or minor omissions. Use a review issue only when the handwriting cannot be read reliably, the extracted answer is visibly cut off/incomplete, extraction lost/corrupted content, or the answer is mapped to the wrong question.
- Return ONLY the JSON
"""
def build_eval_prompt_without_key(question: str, marks: float, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

Use your subject knowledge to evaluate this answer fairly and with slight leniency — award full marks for correct core concepts even if the explanation is brief, informally worded, or missing minor details. Only deduct marks for content that is clearly incorrect or missing entirely, not for incomplete phrasing.

Use a deterministic, subject-agnostic rubric:
- First identify the answer content type: theory, definition, numerical solution, derivation, proof, formula, equation, table, diagram, graph, code, algorithm, case study, legal/accounting/design/research answer, or mixed content.
- Award marks only for evidence present in the student's answer. Do not infer missing work.
- Diagrams, graphs, tables, charts, chemical/pharmacy structures, biological/anatomical diagrams, circuits, UML/ER diagrams, flowcharts, architecture diagrams, maps, sketches, and geometric constructions are valid answer content. If such content is described in STUDENT'S ANSWER, do not say the diagram is missing.
- Apply the same scoring standard every time for the same evidence.

For numerical, procedural, or step-by-step problems (e.g. scheduling algorithms, page replacement, Banker's algorithm, Gantt charts, calculations):
- First work out the correct solution yourself, step by step.
- Then compare the student's answer step-by-step against your own derivation — do not just check if the final number matches.
- Mentally divide the available marks among setup/known data, method or formula, correct intermediate steps, final result, and required diagram/presentation. Award the marks earned in each completed component.
- Award full credit for every correct step up to the first actual error. If later work follows consistently from one earlier arithmetic or transcription error, apply one proportional deduction for that error instead of repeatedly penalizing every dependent step.
- A wrong or missing final answer must not erase credit for a correct setup, valid method, correct formulas, or correct intermediate results.
- Accept any academically valid alternative method or standard convention. Do not label a method incorrect without verifying the assumptions under which it is valid.
- For a partially correct or incomplete answer, assign marks in proportion to the amount, importance, and quality of correct work demonstrated. Reserve 0 only for no relevant correct work or a fundamentally irrelevant approach.
- Clearly state in "missing_points" exactly which step went wrong, rather than marking the whole answer as incorrect.

QUESTION:
{question}

TOTAL MARKS: {marks}

STUDENT'S ANSWER:
{student_answer}

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<important point the student missed>"],
  "confidence": <float between 0.0 and 1.0>,
  "review_issue": "NONE | HANDWRITING_UNCLEAR | ANSWER_INCOMPLETE | EXTRACTION_ISSUE | WRONG_QUESTION_MAPPING"
}}

Confidence guide:
- 0.90-1.00 = Very clear answer
- 0.70-0.89 = Mostly clear
- 0.50-0.69 = Some ambiguity
- 0.00-0.49 = Very unclear

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- If STUDENT'S ANSWER is blank, says not attempted, or contains no meaningful academic content, score must be 0.
- If STUDENT'S ANSWER appears to answer a different question than QUESTION, score must be 0 and confidence must be <= 0.40.
- EXCEPTION: if the answer contains BOTH content matching this question AND content from a different question (e.g. a diagram from a previous answer followed by the actual solution), evaluate ONLY the content that matches this question and ignore the rest. Do not score 0 just because unrelated content appears at the start of the extracted answer.
- missing_points should be [] if answer is complete
- review_issue must be NONE for every readable, fully extracted answer, regardless of score or minor omissions. Do not confuse an academically weak answer with an extraction problem.
- Return ONLY the JSON
"""

def build_eval_prompt_with_hint(question: str, marks: float, answer_hint: str, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

TOTAL MARKS: {marks}

FACULTY MARKING HINTS / RUBRIC:
{answer_hint}

STUDENT'S ANSWER:
{student_answer}

Evaluate using the faculty's marking hints. Be a fair and slightly lenient examiner — award full marks for correct core concepts even if wording or minor details differ. Award partial marks fairly. Only deduct marks for clearly incorrect or missing content, not for incomplete phrasing or missing minor specifics.

Use a deterministic, subject-agnostic rubric:
- First identify the answer content type: theory, definition, numerical solution, derivation, proof, formula, equation, table, diagram, graph, code, algorithm, case study, legal/accounting/design/research answer, or mixed content.
- Award marks only for evidence present in the student's answer and the faculty hint/rubric.
- Diagrams, graphs, tables, charts, chemical/pharmacy structures, biological/anatomical diagrams, circuits, UML/ER diagrams, flowcharts, architecture diagrams, maps, sketches, and geometric constructions are valid answer content. If such content is described in STUDENT'S ANSWER, do not say the diagram is missing.
- Apply the same scoring standard every time for the same evidence.

For numerical, procedural, or step-by-step problems (e.g. scheduling algorithms, page replacement, Banker's algorithm, Gantt charts, calculations):
- Compare the student's answer step-by-step against the correct method implied by the marking hints — do not just check if the final number matches.
- Mentally divide the available marks among setup/known data, method or formula, correct intermediate steps, final result, and required diagram/presentation. Award the marks earned in each completed component.
- Award full credit for every correct step up to the first actual error. If later work follows consistently from one earlier arithmetic or transcription error, apply one proportional deduction for that error instead of repeatedly penalizing every dependent step.
- A wrong or missing final answer must not erase credit for a correct setup, valid method, correct formulas, or correct intermediate results.
- Accept any academically valid alternative method or standard convention consistent with the faculty rubric. Do not label a method incorrect without verifying the assumptions under which it is valid.
- For a partially correct or incomplete answer, assign marks in proportion to the amount, importance, and quality of correct work demonstrated. Reserve 0 only for no relevant correct work or a fundamentally irrelevant approach.
- Clearly state in "missing_points" exactly which step went wrong, rather than marking the whole answer as incorrect.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point the student missed>"],
  "confidence": <float between 0.0 and 1.0>,
  "review_issue": "NONE | HANDWRITING_UNCLEAR | ANSWER_INCOMPLETE | EXTRACTION_ISSUE | WRONG_QUESTION_MAPPING"
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- If STUDENT'S ANSWER is blank, says not attempted, or contains no meaningful academic content, score must be 0.
- If STUDENT'S ANSWER appears to answer a different question than QUESTION, score must be 0 and confidence must be <= 0.40.
- EXCEPTION: if the answer contains BOTH content matching this question AND content from a different question (e.g. a diagram from a previous answer followed by the actual solution), evaluate ONLY the content that matches this question and ignore the rest. Do not score 0 just because unrelated content appears at the start of the extracted answer.
- missing_points should be [] if answer is complete
- review_issue must be NONE for every readable, fully extracted answer, regardless of score or minor omissions. Do not confuse an academically weak answer with an extraction problem.
- Return ONLY the JSON
"""


def build_eval_prompt_with_image(question: str, marks: float, student_answer: str, answer_hint: str = "") -> str:
    hint_section = f"\nFACULTY MARKING HINTS:\n{answer_hint}\n" if answer_hint else ""
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

NOTE: The question includes a diagram/image/table shown above. Use it to evaluate accurately.

TOTAL MARKS: {marks}
{hint_section}
STUDENT'S ANSWER:
{student_answer}

Be a fair and slightly lenient examiner — award full marks for correct core concepts even if wording, examples, or minor details differ. Only deduct marks for clearly incorrect or missing content, not for incomplete phrasing or missing minor specifics.

Use a deterministic, subject-agnostic rubric:
- First identify the answer content type: theory, definition, numerical solution, derivation, proof, formula, equation, table, diagram, graph, code, algorithm, case study, legal/accounting/design/research answer, or mixed content.
- Award marks only for evidence present in the student's answer and any provided question/hint image.
- Diagrams, graphs, tables, charts, chemical/pharmacy structures, biological/anatomical diagrams, circuits, UML/ER diagrams, flowcharts, architecture diagrams, maps, sketches, and geometric constructions are valid answer content. If such content is described in STUDENT'S ANSWER, do not say the diagram is missing.
- Apply the same scoring standard every time for the same evidence.

For numerical, procedural, or step-by-step problems (e.g. scheduling algorithms, page replacement, Banker's algorithm, Gantt charts, calculations):
- Compare the student's answer step-by-step against the correct method — do not just check if the final number matches.
- Mentally divide the available marks among setup/known data, method or formula, correct intermediate steps, final result, and required diagram/presentation. Award the marks earned in each completed component.
- Award full credit for every correct step up to the first actual error. If later work follows consistently from one earlier arithmetic or transcription error, apply one proportional deduction for that error instead of repeatedly penalizing every dependent step.
- A wrong or missing final answer must not erase credit for a correct setup, valid method, correct formulas, or correct intermediate results.
- Accept any academically valid alternative method or standard convention. Do not label a method incorrect without verifying the assumptions under which it is valid.
- For a partially correct or incomplete answer, assign marks in proportion to the amount, importance, and quality of correct work demonstrated. Reserve 0 only for no relevant correct work or a fundamentally irrelevant approach.
- Clearly state in "missing_points" exactly which step went wrong, rather than marking the whole answer as incorrect.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point the student missed>"],
  "confidence": <float between 0.0 and 1.0>,
  "review_issue": "NONE | HANDWRITING_UNCLEAR | ANSWER_INCOMPLETE | EXTRACTION_ISSUE | WRONG_QUESTION_MAPPING"
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- If STUDENT'S ANSWER is blank, says not attempted, or contains no meaningful academic content, score must be 0.
- If STUDENT'S ANSWER appears to answer a different question than QUESTION, score must be 0 and confidence must be <= 0.40.
- EXCEPTION: if the answer contains BOTH content matching this question AND content from a different question (e.g. a diagram from a previous answer followed by the actual solution), evaluate ONLY the content that matches this question and ignore the rest. Do not score 0 just because unrelated content appears at the start of the extracted answer.
- missing_points should be [] if answer is complete
- review_issue must be NONE for every readable, fully extracted answer, regardless of score or minor omissions. Do not confuse an academically weak answer with an extraction problem.
- Return ONLY the JSON
"""


def build_batch_eval_prompt(items: list[dict]) -> str:
    blocks = []
    for item in items:
        block = f"""
─────────────────────────────
QUESTION ID: {item['question_no']}
QUESTION TEXT: {item['question']}
TOTAL MARKS: {item['marks']}
"""
        if item.get("answer_key"):
            block += f"MODEL ANSWER / ANSWER KEY:\n{item['answer_key']}\n"
        elif item.get("answer_hint"):
            block += f"FACULTY MARKING HINTS / RUBRIC:\n{item['answer_hint']}\n"

        block += f"STUDENT'S ANSWER:\n{item['student_answer']}\n"
        blocks.append(block)

    all_blocks_text = "\n".join(blocks)
    question_ids_str = ", ".join(item["question_no"] for item in items)

    return f"""
You are a fair and experienced university examiner evaluating MULTIPLE student answers in one pass.

Below are several independent questions with marks, optional hints, and student answers. Evaluate EACH separately and fairly.

Be a fair and slightly lenient examiner for every question — award full marks for correct core concepts even if wording or minor details differ. Only deduct marks for clearly incorrect or missing content, not for incomplete phrasing or missing minor specifics.

Use a deterministic, subject-agnostic rubric for each question:
- First identify the answer content type: theory, definition, numerical solution, derivation, proof, formula, equation, table, diagram, graph, code, algorithm, case study, legal/accounting/design/research answer, or mixed content.
- Award marks only for evidence present in the student's answer. Do not infer missing work.
- Diagrams, graphs, tables, charts, chemical/pharmacy structures, biological/anatomical diagrams, circuits, UML/ER diagrams, flowcharts, architecture diagrams, maps, sketches, and geometric constructions are valid answer content. If such content is described in STUDENT'S ANSWER, do not say the diagram is missing.
- Apply the same scoring standard every time for the same evidence.

For numerical, procedural, or step-by-step problems (e.g. scheduling algorithms, page replacement, Banker's algorithm, Gantt charts, calculations):
- Compare the student's answer step-by-step against the correct method — do not just check if the final number matches.
- Mentally divide the available marks among setup/known data, method or formula, correct intermediate steps, final result, and required diagram/presentation. Award the marks earned in each completed component.
- Award full credit for every correct step up to the first actual error. If later work follows consistently from one earlier arithmetic or transcription error, apply one proportional deduction for that error instead of repeatedly penalizing every dependent step.
- A wrong or missing final answer must not erase credit for a correct setup, valid method, correct formulas, or correct intermediate results.
- Accept any academically valid alternative method or standard convention. Do not label a method incorrect without verifying the assumptions under which it is valid.
- For a partially correct or incomplete answer, assign marks in proportion to the amount, importance, and quality of correct work demonstrated. Reserve 0 only for no relevant correct work or a fundamentally irrelevant approach.
- Clearly state in "missing_points" exactly which step went wrong, rather than marking the whole answer as incorrect.

{all_blocks_text}
─────────────────────────────

Return ONLY a single valid JSON object (no markdown, no extra text) with one key per QUESTION ID:
{{
  "{items[0]['question_no']}": {{
    "score": <whole number>,
    "feedback": "...",
    "missing_points": [],
    "confidence": 0.9,
    "review_issue": "NONE"
  }}
}}

The QUESTION IDs to evaluate: {question_ids_str}

Rules:
- score must be a WHOLE NUMBER between 0 and that question's TOTAL MARKS
- If a STUDENT'S ANSWER is blank, says not attempted, or contains no meaningful academic content, that question's score must be 0.
- If a STUDENT'S ANSWER appears to answer a different question than its QUESTION TEXT, that question's score must be 0 and confidence must be <= 0.40.
- EXCEPTION: if an answer contains BOTH content matching its question AND content from a different question (e.g. a diagram from a previous answer followed by the actual solution), evaluate ONLY the content matching that question and ignore the rest. Do not score 0 just because unrelated content appears at the start of the extracted answer.
- missing_points should be [] if answer is complete
- review_issue must be one of NONE, HANDWRITING_UNCLEAR, ANSWER_INCOMPLETE, EXTRACTION_ISSUE, or WRONG_QUESTION_MAPPING. It must be NONE for readable, fully extracted answers; low marks or minor missing academic points are not review issues.
- Every QUESTION ID must appear exactly once as a key in the response
- Return ONLY the JSON
"""

# ── Confidence thresholds ─────────────────────────────────────────────────────

REVIEW_CONFIDENCE = 0.50
REVIEW_MAPPING_CONFIDENCE = 0.50


def determine_review(confidence: float) -> tuple[bool, str | None]:
    """Reserve review for genuinely unreliable evaluations.

    A confidence value in the normal 0.50-0.89 range must not, by itself,
    turn a readable answer into faculty work. Concrete extraction/completeness
    issues are handled separately below.
    """
    if confidence < REVIEW_CONFIDENCE:
        return True, "Evaluation is too uncertain for automatic grading"
    return False, None


def _explicit_review_issue(result_data: dict) -> tuple[bool, str | None]:
    """Accept only concrete, model-reported review conditions."""
    issue = str(result_data.get("review_issue", "NONE") or "NONE").strip().upper()
    reasons = {
        "HANDWRITING_UNCLEAR": "Handwriting is genuinely unclear",
        "ANSWER_INCOMPLETE": "Extracted answer appears incomplete or cut off",
        "EXTRACTION_ISSUE": "Answer extraction has missing or corrupted content",
        "WRONG_QUESTION_MAPPING": "Extracted answer may belong to another question",
    }
    return (True, reasons[issue]) if issue in reasons else (False, None)


def _apply_mapping_confidence_penalty(
    review_required: bool, review_reason: str | None, mapping_confidence: float
) -> tuple[bool, str | None]:
    if mapping_confidence < REVIEW_MAPPING_CONFIDENCE and not review_required:
        return True, f"Low answer-mapping confidence ({mapping_confidence:.0%}) — verify answer belongs to this question"
    elif mapping_confidence < REVIEW_MAPPING_CONFIDENCE and review_required:
        return review_required, (review_reason or "") + f" | Low mapping confidence ({mapping_confidence:.0%})"
    return review_required, review_reason


def _build_result_from_json(
    question: ExtractedQuestion,
    result_data: dict,
    mapping_confidence: float,
    answer_pages: list[int],
) -> QuestionResult:
    score = _clamp_score(result_data.get("score", 0), question.marks)
    confidence = _clamp_confidence(result_data.get("confidence", 0.5))
    if mapping_confidence < REVIEW_MAPPING_CONFIDENCE:
        confidence = min(confidence, mapping_confidence)
    review_required, review_reason = determine_review(confidence)
    explicit_review, explicit_reason = _explicit_review_issue(result_data)
    if explicit_review:
        review_required = True
        review_reason = explicit_reason
    review_required, review_reason = _apply_mapping_confidence_penalty(
        review_required, review_reason, mapping_confidence
    )

    logger.info(
        f"{question.question_no} (id={question.question_id}): "
        f"score={score}/{question.marks} confidence={confidence:.2f} review={review_required}"
    )

    return QuestionResult(
        question_id=question.question_id,          # ERP uniqueid
        question_no=question.question_no,
        question_text=question.question if question.question.strip() else "",
        score=score,
        out_of=question.marks,
        feedback=result_data.get("feedback", ""),
        missing_points=result_data.get("missing_points", []),
        confidence=round(confidence, 2),
        mapping_confidence=round(mapping_confidence, 2),
        answer_pages=answer_pages or [],
        review_required=review_required,
        review_reason=review_reason,
    )


def _ocr_issue_result(
    question: ExtractedQuestion,
    student_answer: str,
    mapping_confidence: float,
    answer_pages: list[int],
) -> QuestionResult:
    reason = OCR_ISSUES[student_answer]
    logger.info(f"{question.question_no}: OCR flag = {student_answer}")
    if student_answer == "NOT_ATTEMPTED":
        return QuestionResult(
            question_id=question.question_id,      # ERP uniqueid
            question_no=question.question_no,
            question_text=question.question if question.question.strip() else "",
            score=0,
            out_of=question.marks,
            feedback="Student did not attempt this question.",
            missing_points=[],
            confidence=1.0,
            mapping_confidence=round(mapping_confidence, 2),
            answer_pages=answer_pages or [],
            review_required=False,
            review_reason=None,
        )
    return QuestionResult(
        question_id=question.question_id,          # ERP uniqueid
        question_no=question.question_no,
        question_text=question.question if question.question.strip() else "",
        score=0,
        out_of=question.marks,
        feedback=f"Could not evaluate: {reason}",
        missing_points=[],
        confidence=0.0,
        mapping_confidence=round(mapping_confidence, 2),
        answer_pages=answer_pages or [],
        review_required=True,
        review_reason=reason,
    )


# ── Single-question evaluation (image questions only) ─────────────────────────

def evaluate_single_question(
    question: ExtractedQuestion,
    student_answer: str,
    answer_key: str | None = None,
    mapping_confidence: float = 1.0,
    answer_pages: list[int] | None = None,
) -> QuestionResult:

    logger.info(
        f"Evaluating {question.question_no} (id={question.question_id}) single-call | "
        f"marks={question.marks} | has_image={bool(question.question_image_url)}"
    )

    student_answer = _normalise_student_answer(student_answer)

    if student_answer in OCR_ISSUES:
        return _ocr_issue_result(question, student_answer, mapping_confidence, answer_pages or [])

    if not has_meaningful_answer_content(student_answer):
        return _ocr_issue_result(question, "NOT_ATTEMPTED", mapping_confidence, answer_pages or [])

    question_image_data = None
    if question.question_image_url:
        question_image_data = _download_image(question.question_image_url)
        if not question_image_data:
            logger.warning(f"{question.question_no}: Image download failed — evaluating without it.")

    hint_image_data = None
    if question.answer_hint_image_url and not answer_key:
        hint_image_data = _download_image(question.answer_hint_image_url)

    contents = []

    if question_image_data:
        img_bytes, img_mime = question_image_data
        contents.append(Part.from_bytes(data=img_bytes, mime_type=img_mime))
        if hint_image_data:
            hint_bytes, hint_mime = hint_image_data
            contents.append(Part.from_bytes(data=hint_bytes, mime_type=hint_mime))
        prompt = build_eval_prompt_with_image(
            question=question.question,
            marks=question.marks,
            student_answer=student_answer,
            answer_hint=question.answer_hint or "",
        )
        logger.info(f"{question.question_no}: prompt=WITH_IMAGE")

    elif answer_key:
        prompt = build_eval_prompt_with_key(
            question=question.question,
            marks=question.marks,
            answer_key=answer_key,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITH_ANSWER_KEY")

    elif question.answer_hint:
        if hint_image_data:
            hint_bytes, hint_mime = hint_image_data
            contents.append(Part.from_bytes(data=hint_bytes, mime_type=hint_mime))
        prompt = build_eval_prompt_with_hint(
            question=question.question,
            marks=question.marks,
            answer_hint=question.answer_hint,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITH_HINT")

    else:
        prompt = build_eval_prompt_without_key(
            question=question.question,
            marks=question.marks,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITHOUT_KEY")

    contents.append(Part.from_text(text=prompt))

    try:
        client = get_openrouter_client()
        response = generate_with_retry(client, MODEL, contents)
    except Exception as e:
        logger.error(f"{question.question_no}: OpenRouter call failed — {str(e)}")
        raise

    try:
        result_data = parse_json_object(response.text)
    except json.JSONDecodeError:
        logger.error(f"{question.question_no}: JSON parse failed. Raw: {response.text[:200]}")
        raise

    return _build_result_from_json(question, result_data, mapping_confidence, answer_pages or [])


# ── Batch evaluation (text-only questions, 1 OpenRouter call) ────────────────

def evaluate_questions_batch(
    questions: list[ExtractedQuestion],
    student_answers: dict[str, dict],
    answer_keys: dict[str, str] | None = None,
) -> list[QuestionResult]:
    """
    Evaluate text-only questions one at a time.

    This intentionally avoids a multi-question scoring prompt because answer-sheet
    marking is high stakes and batched responses can cross-wire question IDs.
    """
    answer_keys = answer_keys or {}
    results = []

    for q in questions:
        answer_data = student_answers.get(
            q.question_no,
            {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}
        )
        results.append(
            evaluate_single_question(
                question=q,
                student_answer=answer_data.get("answer", "NOT_ATTEMPTED"),
                answer_key=answer_keys.get(q.question_no),
                mapping_confidence=_safe_float(answer_data.get("mapping_confidence"), 1.0),
                answer_pages=answer_data.get("pages", []),
            )
        )

    logger.info(f"Text evaluation complete. {len(results)} question(s) scored individually.")
    return results


# ── Top-level entry point ─────────────────────────────────────────────────────

def evaluate_all_questions(
    questions: list[ExtractedQuestion],
    student_answers: dict[str, dict],
    answer_keys: dict[str, str] | None = None,
) -> list[QuestionResult]:
    """
    Text-only questions -> individual OpenRouter calls to avoid cross-question bleed.
    Image questions     -> 1 OpenRouter call each (image must be attached per-call).
    """
    logger.info(f"Starting evaluation of {len(questions)} questions.")

    image_questions = [q for q in questions if q.question_image_url]
    text_questions = [q for q in questions if not q.question_image_url]

    results: list[QuestionResult] = []

    if text_questions:
        results.extend(
            evaluate_questions_batch(
                questions=text_questions,
                student_answers=student_answers,
                answer_keys=answer_keys,
            )
        )

    for q in image_questions:
        answer_data = student_answers.get(
            q.question_no,
            {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}
        )
        result = evaluate_single_question(
            question=q,
            student_answer=_normalise_student_answer(answer_data.get("answer", "NOT_ATTEMPTED")),
            answer_key=answer_keys.get(q.question_no) if answer_keys else None,
            mapping_confidence=_safe_float(answer_data.get("mapping_confidence"), 1.0),
            answer_pages=answer_data.get("pages", []),
        )
        results.append(result)

    logger.info(f"Evaluation complete. {len(results)} questions evaluated.")
    return results
