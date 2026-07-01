from schemas.response import QuestionResult, ReviewQuestion, EvaluationResponse, SectionRule

NOT_ATTEMPTED_FEEDBACK = "Student did not attempt this question."
NOT_ATTEMPTED_MARKERS = (
    "student did not attempt",
    "not attempted",
    "no meaningful answer",
    "no answer content",
    "question skipped",
)


def _was_attempted(result: QuestionResult) -> bool:
    feedback = result.feedback.strip().lower()
    review_reason = (result.review_reason or "").strip().lower()

    if feedback == NOT_ATTEMPTED_FEEDBACK.lower():
        return False

    combined = f"{feedback} {review_reason}"
    if any(marker in combined for marker in NOT_ATTEMPTED_MARKERS):
        return False

    if result.answer_pages:
        return True

    if result.score > 0:
        return True

    return True


def _section_groups(
    question_results: list[QuestionResult],
    section_rules: list[SectionRule],
) -> tuple[list[tuple[SectionRule, list[QuestionResult]]], set[int]]:
    groups = []
    assigned_indexes: set[int] = set()
    cursor = 0

    for rule in section_rules:
        prefix_matches = [
            (idx, result)
            for idx, result in enumerate(question_results)
            if idx not in assigned_indexes
            and result.question_no.startswith(rule.section + "-")
        ]

        if prefix_matches:
            indexes = [idx for idx, _ in prefix_matches]
            section_results = [result for _, result in prefix_matches]
        else:
            total_questions = rule.total_questions if rule.total_questions > 0 else 0
            indexes = []
            section_results = []

            while cursor < len(question_results) and len(section_results) < total_questions:
                if cursor not in assigned_indexes:
                    indexes.append(cursor)
                    section_results.append(question_results[cursor])
                cursor += 1

        assigned_indexes.update(indexes)
        groups.append((rule, section_results))

    return groups, assigned_indexes


def build_final_result(
    question_results: list[QuestionResult],
    section_rules: list[SectionRule] | None = None,
) -> EvaluationResponse:
    """
    Aggregate results. Respects 'attempt any N' section rules for total_marks.
    """

    if section_rules:
        total_score = 0.0
        total_marks = 0.0

        grouped_sections, assigned_indexes = _section_groups(question_results, section_rules)
        for rule, section_results in grouped_sections:
            if not section_results:
                continue

            attempt_any = rule.attempt_any if rule.attempt_any > 0 else len(section_results)

            attempted = [
                r for r in section_results
                if _was_attempted(r)
            ]

            counted = sorted(attempted, key=lambda r: r.score, reverse=True)[:attempt_any]
            denominator = sorted(section_results, key=lambda r: r.out_of, reverse=True)[:attempt_any]

            for r in counted:
                total_score += r.score

            for r in denominator:
                total_marks += r.out_of

        standalone_results = [
            r for idx, r in enumerate(question_results)
            if idx not in assigned_indexes
        ]
        total_score += sum(r.score for r in standalone_results)
        total_marks += sum(r.out_of for r in standalone_results)

    else:
        total_score = sum(r.score for r in question_results)
        total_marks = sum(r.out_of for r in question_results)

    percentage = round((total_score / total_marks * 100), 2) if total_marks > 0 else 0.0

    review_questions = [
        ReviewQuestion(
            question_id=r.question_id,     # ERP uniqueid
            question_no=r.question_no,
            reason=r.review_reason or "Review required",
        )
        for r in question_results
        if r.review_required
    ]

    return EvaluationResponse(
        total_score=round(total_score),
        total_marks=total_marks,
        percentage=percentage,
        question_wise_results=question_results,
        faculty_review_required=len(review_questions) > 0,
        review_questions=review_questions,
        section_rules=section_rules or [],
    )
