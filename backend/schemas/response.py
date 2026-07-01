from pydantic import BaseModel
from typing import List, Optional


# ── Response Schemas ──────────────────────────────────────────────────────────

class QuestionResult(BaseModel):
    question_id: Optional[str] = None
    question_no: str
    question_text: Optional[str] = None
    score: float
    out_of: float
    feedback: str
    missing_points: List[str] = []
    confidence: float
    mapping_confidence: Optional[float] = None
    answer_pages: Optional[List[int]] = None
    review_required: bool
    review_reason: Optional[str] = None


class ReviewQuestion(BaseModel):
    question_id: Optional[str] = None
    question_no: str
    reason: str


class SectionRule(BaseModel):
    section: str
    name: str
    total_questions: int
    attempt_any: int


class EvaluationResponse(BaseModel):
    total_score: float
    total_marks: float
    percentage: float
    question_wise_results: List[QuestionResult]
    faculty_review_required: bool
    review_questions: List[ReviewQuestion]
    section_rules: Optional[List[SectionRule]] = None


# ── Internal Schemas ──────────────────────────────────────────────────────────

class ExtractedQuestion(BaseModel):
    question_id: Optional[str] = None
    question_no: str
    question: str
    marks: float
    answer_hint: Optional[str] = None
    question_image_url: Optional[str] = None
    answer_hint_image_url: Optional[str] = None


class ExtractedQuestions(BaseModel):
    questions: List[ExtractedQuestion]
