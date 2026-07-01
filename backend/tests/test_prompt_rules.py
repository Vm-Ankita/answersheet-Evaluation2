import sys
import types
import unittest

try:
    import dotenv  # noqa: F401
except ImportError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_stub

from services.answer_sheet_service import build_answer_extraction_prompt
from services.evaluation_service import (
    build_batch_eval_prompt,
    build_eval_prompt_with_hint,
    build_eval_prompt_with_image,
    build_eval_prompt_with_key,
    build_eval_prompt_without_key,
)


class PromptRuleTests(unittest.TestCase):
    def test_extraction_uses_previous_label_for_unlabelled_continuations(self):
        prompt = build_answer_extraction_prompt(
            [{"question_no": "Q3-B", "question": "Solve the problem"}],
            total_pages=6,
        )
        self.assertIn("LABEL-FIRST MAPPING", prompt)
        self.assertIn("CONTINUATION of the most recently labeled question", prompt)
        self.assertIn('page 6 starts with "Q3-B"', prompt)
        self.assertIn('"pages" array should start from the page where the student WROTE', prompt)

    def test_every_evaluation_prompt_has_mixed_content_exception(self):
        prompts = [
            build_eval_prompt_with_key("Q", 5, "K", "A"),
            build_eval_prompt_without_key("Q", 5, "A"),
            build_eval_prompt_with_hint("Q", 5, "H", "A"),
            build_eval_prompt_with_image("Q", 5, "A"),
            build_batch_eval_prompt([{
                "question_no": "Q1",
                "question": "Q",
                "marks": 5,
                "student_answer": "A",
            }]),
        ]
        for prompt in prompts:
            self.assertIn("contains BOTH content matching", prompt)
            self.assertIn("evaluate ONLY the content", prompt)
            self.assertIn("Do not score 0 just because unrelated content", prompt)

    def test_every_evaluation_prompt_awards_quality_based_step_credit(self):
        prompts = [
            build_eval_prompt_with_key("Q", 10, "K", "A"),
            build_eval_prompt_without_key("Q", 10, "A"),
            build_eval_prompt_with_hint("Q", 10, "H", "A"),
            build_eval_prompt_with_image("Q", 10, "A"),
            build_batch_eval_prompt([{
                "question_no": "Q1",
                "question": "Q",
                "marks": 10,
                "student_answer": "A",
            }]),
        ]
        for prompt in prompts:
            self.assertIn("Award full credit for every correct step", prompt)
            self.assertIn("instead of repeatedly penalizing every dependent step", prompt)
            self.assertIn("must not erase credit", prompt)
            self.assertIn("in proportion to the amount, importance, and quality", prompt)
            self.assertNotIn("at least 40-60%", prompt)


if __name__ == "__main__":
    unittest.main()
