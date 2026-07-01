import unittest
import sys
import types

try:
    import dotenv  # noqa: F401
except ImportError:  # Keep these pure unit tests runnable without optional app setup.
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from services.evaluation_service import (
    _build_result_from_json,
    _ocr_issue_result,
    determine_review,
)
from schemas.response import ExtractedQuestion


class ReviewLogicTests(unittest.TestCase):
    def setUp(self):
        self.question = ExtractedQuestion(
            question_no="Q1", question="Explain the concept.", marks=5
        )

    def result(self, confidence=0.75, mapping_confidence=0.8, review_issue="NONE"):
        return _build_result_from_json(
            self.question,
            {
                "score": 4,
                "feedback": "Readable and relevant.",
                "missing_points": [],
                "confidence": confidence,
                "review_issue": review_issue,
            },
            mapping_confidence,
            [1],
        )

    def test_normal_model_uncertainty_does_not_force_review(self):
        self.assertEqual(determine_review(0.75), (False, None))
        self.assertFalse(self.result().review_required)

    def test_only_very_low_evaluation_confidence_forces_review(self):
        self.assertTrue(self.result(confidence=0.49).review_required)

    def test_only_genuinely_low_mapping_confidence_forces_review(self):
        self.assertFalse(self.result(mapping_confidence=0.60).review_required)
        self.assertTrue(self.result(mapping_confidence=0.49).review_required)

    def test_explicit_extraction_issue_forces_review(self):
        result = self.result(confidence=0.95, review_issue="HANDWRITING_UNCLEAR")
        self.assertTrue(result.review_required)
        self.assertEqual(result.review_reason, "Handwriting is genuinely unclear")

    def test_unknown_review_issue_is_ignored(self):
        self.assertFalse(self.result(review_issue="LOW_SCORE").review_required)

    def test_not_attempted_is_zero_marks_without_review(self):
        result = _ocr_issue_result(
            self.question,
            "NOT_ATTEMPTED",
            mapping_confidence=0.10,
            answer_pages=[],
        )
        self.assertEqual(result.score, 0)
        self.assertEqual(result.feedback, "Student did not attempt this question.")
        self.assertFalse(result.review_required)
        self.assertIsNone(result.review_reason)


if __name__ == "__main__":
    unittest.main()
