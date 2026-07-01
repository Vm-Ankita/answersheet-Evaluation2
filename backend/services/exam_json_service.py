from html.parser import HTMLParser
from schemas.response import ExtractedQuestion


# ── HTML → plain text ─────────────────────────────────────────────────────────

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self._parts = []

    def handle_data(self, data):
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(p.strip() for p in self._parts if p.strip())


def _strip_html(html: str) -> str:
    if not html:
        return ""
    s = _HTMLStripper()
    s.feed(html)
    return s.get_text()


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _question_component_count(item: dict) -> int:
    return sum(
        1
        for comp in item.get("components", [])
        if isinstance(comp, dict) and comp.get("type") == "question"
    )


def _get_attempt_any(item: dict) -> int:
    compulsory = _safe_int(item.get("compulsory_question"), 0)
    if compulsory > 0:
        return compulsory
    return _safe_int(item.get("mandatory_question"), 0)


# ── Hint extractors ───────────────────────────────────────────────────────────

def _get_answer_hint(question_data: dict) -> str:
    q = question_data.get("question", {})
    return q.get("expText", "").strip()


def _get_answer_hint_image_url(question_data: dict) -> str:
    q = question_data.get("question", {})
    return q.get("expImage", "").strip()


# ── Main parser ───────────────────────────────────────────────────────────────

def parse_exam_json(data: list[dict]) -> list[ExtractedQuestion]:
    questions: list[ExtractedQuestion] = []
    top_level_counter = 0

    for item in data:
        item_type = item.get("type", "")

        if item_type == "instruction":
            continue

        if item_type == "section":
            top_level_counter += 1
            section_label = f"Q{top_level_counter}"

            for comp in item.get("components", []):
                if comp.get("type") != "question":
                    continue

                seq = (
                    comp.get("question_sequence", "").strip()
                    or comp.get("questionSequence", "").strip()
                )
                q_no = f"{section_label}-{seq}" if seq else section_label

                # uniqueid from ERP JSON (fallback to uid)
                question_id = str(comp.get("questionid", "") or "").strip() or None

                qdata = comp.get("questionData", {})
                q_info = qdata.get("question", {}) if isinstance(qdata, dict) else {}

                plain_text = _strip_html(q_info.get("qText", "")).strip()
                q_image_url = q_info.get("qImage", "").strip() or None

                marks = float(comp.get("marks", 0) or 0)
                answer_hint = _get_answer_hint(qdata) if isinstance(qdata, dict) else ""
                answer_hint_image_url = _get_answer_hint_image_url(qdata) if isinstance(qdata, dict) else ""

                questions.append(
                    ExtractedQuestion(
                        question_id=question_id,
                        question_no=q_no,
                        question=plain_text,
                        marks=marks,
                        answer_hint=answer_hint or None,
                        question_image_url=q_image_url,
                        answer_hint_image_url=answer_hint_image_url or None,
                    )
                )

        elif item_type == "question":
            top_level_counter += 1
            seq = item.get("question_sequence", "").strip()
            if seq:
                q_no = f"Q{seq}"
            else:
                q_no = f"Q{top_level_counter}"

            question_id = str(item.get("questionid", "") or "").strip() or None

            qdata = item.get("questionData", {})
            q_info = qdata.get("question", {}) if isinstance(qdata, dict) else {}

            plain_text = _strip_html(q_info.get("qText", "")).strip()
            q_image_url = q_info.get("qImage", "").strip() or None

            marks = float(item.get("marks", 0) or 0)
            answer_hint = _get_answer_hint(qdata) if isinstance(qdata, dict) else ""
            answer_hint_image_url = _get_answer_hint_image_url(qdata) if isinstance(qdata, dict) else ""

            questions.append(
                ExtractedQuestion(
                    question_id=question_id,
                    question_no=q_no,
                    question=plain_text,
                    marks=marks,
                    answer_hint=answer_hint or None,
                    question_image_url=q_image_url,
                    answer_hint_image_url=answer_hint_image_url or None,
                )
            )

    return questions


# ── Section metadata extractor ────────────────────────────────────────────────

def parse_section_rules(data: list[dict]) -> list[dict]:
    rules = []
    top_level_counter = 0
    for item in data:
        if item.get("type") == "section":
            top_level_counter += 1
            component_count = _question_component_count(item)
            total_questions = _safe_int(item.get("total_question"), 0)
            rules.append({
                "section": f"Q{top_level_counter}",
                "name": item.get("name", item.get("section", "")),
                "total_questions": component_count or total_questions,
                "attempt_any": _get_attempt_any(item),
            })
        elif item.get("type") == "question":
            top_level_counter += 1
    return rules
