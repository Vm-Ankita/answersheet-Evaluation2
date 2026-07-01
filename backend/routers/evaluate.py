



import uuid
import os
import json
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from typing import Optional

from config.models import DEFAULT_MODEL, is_allowed_model, list_allowed_models
from utils.file_helper import validate_file_extension, save_upload, cleanup_file
from utils.openrouter_client import reset_openrouter_request_config, set_openrouter_request_config
from services.question_paper_service import extract_questions
from services.answer_sheet_service import extract_answers
from services.answer_key_service import extract_answer_key
from services.evaluation_service import evaluate_all_questions
from services.result_service import build_final_result
from services.exam_json_service import parse_exam_json, parse_section_rules
from schemas.response import EvaluationResponse, SectionRule

router = APIRouter()
UPLOAD_DIR = "uploads"
logger = logging.getLogger("evaluate")


def _is_real_file(f) -> bool:
    return f is not None and hasattr(f, "filename") and bool(f.filename and f.filename.strip())


def _is_real_str(s) -> bool:
    if s is None or not isinstance(s, str) or not s.strip():
        return False
    try:
        json.loads(s.strip())
        return True
    except (json.JSONDecodeError, ValueError):
        return False


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(
    request: Request,
    answer_sheet: UploadFile = File(..., description="Student answer sheet PDF or image (required)"),
    openrouter_api_key: str = Form(..., description="Institute OpenRouter API key for this request"),
    model: str = Form(DEFAULT_MODEL, description="Allowed OpenRouter model id selected by the client"),
    exam_json: Optional[str] = Form(None, description="ERP exam JSON string (use this OR question_paper file)"),
):
    """
    Evaluate a student's answer sheet.

    Provide questions via ONE of:
    - question_paper → upload PDF/image as multipart file field
    - exam_json      → paste ERP JSON string

    Always required:
    - answer_sheet → student's handwritten PDF/image

    Optional:
    - answer_key → model answer key PDF/image (multipart file field)
    """

    form = await request.form()

    real_answer_sheet = form.get("answer_sheet")
    real_question_paper = form.get("question_paper")
    real_answer_key = form.get("answer_key")
    real_exam_json = form.get("exam_json")
    real_openrouter_api_key = form.get("openrouter_api_key")
    real_model = str(form.get("model") or DEFAULT_MODEL).strip()

    qp_provided = _is_real_file(real_question_paper)
    ak_provided = _is_real_file(real_answer_key)
    ej_provided = _is_real_str(real_exam_json)

    logger.info(f"Request received | qp={qp_provided} ej={ej_provided} ak={ak_provided}")

    if not _is_real_file(real_answer_sheet):
        raise HTTPException(status_code=400, detail="'answer_sheet' file is required.")

    if not isinstance(real_openrouter_api_key, str) or not real_openrouter_api_key.strip():
        raise HTTPException(status_code=400, detail="'openrouter_api_key' is required.")

    if not is_allowed_model("answer_sheet_evaluation", real_model):
        raise HTTPException(status_code=400, detail=f"Model '{real_model}' is not allowed for answer sheet evaluation.")

    if not qp_provided and not ej_provided:
        raise HTTPException(status_code=400, detail="Provide either 'question_paper' (file) or 'exam_json' (JSON string).")

    if qp_provided and ej_provided:
        raise HTTPException(status_code=400, detail="Provide either 'question_paper' OR 'exam_json', not both.")

    session_id = str(uuid.uuid4())[:8]
    saved_files = []
    openrouter_tokens = set_openrouter_request_config(real_openrouter_api_key.strip(), real_model)
    logger.info(f"Session: {session_id}")
    logger.info(f"Using OpenRouter model: {real_model}")

    try:
        # ── Save answer sheet ─────────────────────────────────────────────────
        if not validate_file_extension(real_answer_sheet.filename):
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {real_answer_sheet.filename}")

        as_ext = os.path.splitext(real_answer_sheet.filename)[1]
        as_path = save_upload(
            await real_answer_sheet.read(),
            f"{session_id}_answer{as_ext}",
            os.path.join(UPLOAD_DIR, "answers"),
        )
        saved_files.append(as_path)
        logger.info(f"Answer sheet saved: {as_path}")

        # ── Save answer key (optional) ────────────────────────────────────────
        ak_path = None
        if ak_provided:
            if not validate_file_extension(real_answer_key.filename):
                raise HTTPException(status_code=400, detail=f"Unsupported file: {real_answer_key.filename}")
            ak_ext = os.path.splitext(real_answer_key.filename)[1]
            ak_path = save_upload(
                await real_answer_key.read(),
                f"{session_id}_key{ak_ext}",
                os.path.join(UPLOAD_DIR, "keys"),
            )
            saved_files.append(ak_path)
            logger.info(f"Answer key saved: {ak_path}")

        # ── Parse questions ───────────────────────────────────────────────────
        section_rules = None

        if ej_provided:
            try:
                exam_data = json.loads(real_exam_json)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid exam_json: {e}")
                raise HTTPException(status_code=400, detail=f"Invalid exam_json: {str(e)}")

            questions = parse_exam_json(exam_data)
            section_rules_raw = parse_section_rules(exam_data)
            logger.info(f"Parsed {len(questions)} questions from exam_json. Sections: {[r['section'] for r in section_rules_raw]}")

            section_rules = [
                SectionRule(
                    section=r["section"],
                    name=r["name"],
                    total_questions=r["total_questions"],
                    attempt_any=r["attempt_any"],
                )
                for r in section_rules_raw
            ]

        else:
            if not validate_file_extension(real_question_paper.filename):
                raise HTTPException(status_code=400, detail=f"Unsupported file: {real_question_paper.filename}")
            qp_ext = os.path.splitext(real_question_paper.filename)[1]
            qp_path = save_upload(
                await real_question_paper.read(),
                f"{session_id}_question{qp_ext}",
                os.path.join(UPLOAD_DIR, "questions"),
            )
            saved_files.append(qp_path)
            questions = extract_questions(qp_path)
            logger.info(f"Extracted {len(questions)} questions from question paper file.")

        if not questions:
            raise HTTPException(status_code=422, detail="No questions found.")

        # ── Extract answers ───────────────────────────────────────────────────
        question_dicts = [{"question_no": q.question_no, "question": q.question} for q in questions]
        student_answers = extract_answers(as_path, question_dicts)

        # ── Extract answer key if uploaded ────────────────────────────────────
        answer_keys_dict = None
        if ak_path:
            question_nos = [q.question_no for q in questions]
            answer_keys_dict = extract_answer_key(ak_path, question_nos)
            logger.info(f"Answer key extracted for {len(answer_keys_dict)} questions.")

        # ── Evaluate ──────────────────────────────────────────────────────────
        question_results = evaluate_all_questions(
            questions=questions,
            student_answers=student_answers,
            answer_keys=answer_keys_dict,
        )

        final_result = build_final_result(
            question_results=question_results,
            section_rules=section_rules,
        )

        logger.info(f"Session {session_id} complete. Score: {final_result.total_score}/{final_result.total_marks} ({final_result.percentage}%)")
        return final_result

    except HTTPException:
        raise

    except Exception as e:
        logger.exception(f"Session {session_id} failed with unexpected error: {e}")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")

    finally:
        reset_openrouter_request_config(openrouter_tokens)
        for fp in saved_files:
            cleanup_file(fp)
        logger.info(f"Session {session_id} cleanup done.")


@router.get("/evaluate/models")
def get_evaluation_models():
    """Models the client may show in its answer-sheet-evaluation dropdown."""
    return {
        "default_model": DEFAULT_MODEL,
        "models": list_allowed_models("answer_sheet_evaluation"),
    }


@router.post("/evaluate/parse-questions")
async def parse_questions_only(
    exam_json: str = Form(..., description="ERP exam JSON string"),
):
    """Utility: preview questions parsed from exam_json before running full evaluation."""
    try:
        exam_data = json.loads(exam_json)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")

    questions = parse_exam_json(exam_data)
    section_rules = parse_section_rules(exam_data)

    return {
        "total_questions_found": len(questions),
        "section_rules": section_rules,
        "questions": [
            {
                "question_no": q.question_no,
                "question": q.question[:200] + ("..." if len(q.question) > 200 else ""),
                "marks": q.marks,
                "has_answer_hint": bool(q.answer_hint),
                "has_question_image": bool(q.question_image_url),
                "has_hint_image": bool(q.answer_hint_image_url),
            }
            for q in questions
        ],
    }
