"""
Quick test script for the AI Answer Sheet Evaluator.
Run this after starting the server: uvicorn main:app --reload

Usage:
    python test_api.py
    python test_api.py --url http://...  # Custom server URL
    OPENROUTER_API_KEY=sk-or-... python test_api.py --qp questions.pdf --as answers.pdf
"""

import argparse
import json
import os
import sys
import requests


BASE_URL = "http://localhost:8000"


def create_sample_files():
    """Create minimal sample text files for testing (not real PDFs)."""
    # In real usage, you'd pass actual PDF/image files
    # For testing, we use text files saved as .txt (won't work with multimodal OCR)
    # This is just to verify the API endpoint structure

    print("⚠️  Note: For real testing, use actual PDF or image files.")
    print("     Sample files below are for endpoint structure testing only.\n")

    return None, None, None


def test_health(base_url: str):
    print("Testing health endpoint...")
    r = requests.get(f"{base_url}/health")
    if r.status_code == 200:
        print("✅ Server is running\n")
        return True
    else:
        print(f"❌ Server health check failed: {r.status_code}")
        return False


def test_evaluate(base_url: str, qp_path: str, as_path: str, api_key: str, model: str, ak_path: str = None):
    print("Testing /api/evaluate endpoint...")

    with open(qp_path, "rb") as qp, open(as_path, "rb") as ans:
        files = {
            "question_paper": (os.path.basename(qp_path), qp, "application/pdf"),
            "answer_sheet": (os.path.basename(as_path), ans, "application/pdf"),
        }
        data = {
            "openrouter_api_key": api_key,
            "model": model,
        }

        if ak_path:
            with open(ak_path, "rb") as ak:
                files["answer_key"] = (os.path.basename(ak_path), ak, "application/pdf")
                r = requests.post(f"{base_url}/api/evaluate", files=files, data=data)
        else:
            r = requests.post(f"{base_url}/api/evaluate", files=files, data=data)

    if r.status_code == 200:
        result = r.json()
        print("✅ Evaluation successful!\n")
        print(f"Total Score   : {result['total_score']} / {result['total_marks']}")
        print(f"Percentage    : {result['percentage']}%")
        print(f"Faculty Review: {'Yes' if result['faculty_review_required'] else 'No'}")
        print()
        print("Question-wise Results:")
        print("-" * 60)
        for q in result["question_wise_results"]:
            status = "🔴 Review" if q["review_required"] else "✅ OK"
            print(f"  {q['question_no']:6} | {q['score']:5}/{q['out_of']:5} | conf: {q['confidence']:.2f} | {status}")
            print(f"         Feedback: {q['feedback']}")
            if q["missing_points"]:
                print(f"         Missing : {', '.join(q['missing_points'])}")
            print()

        if result["review_questions"]:
            print("Review Required For:")
            for rq in result["review_questions"]:
                print(f"  - {rq['question_no']}: {rq['reason']}")

        print("\nFull JSON response saved to: result.json")
        with open("result.json", "w") as f:
            json.dump(result, f, indent=2)

    else:
        print(f"❌ Evaluation failed: {r.status_code}")
        print(r.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the AI Answer Evaluator API")
    parser.add_argument("--url", default=BASE_URL, help="Server base URL")
    parser.add_argument("--qp", required=True, help="Path to question paper PDF/image")
    parser.add_argument("--as", dest="ans", required=True, help="Path to student answer sheet PDF/image")
    parser.add_argument("--ak", default=None, help="Path to answer key PDF/image (optional)")
    parser.add_argument("--openrouter-api-key", default=os.getenv("OPENROUTER_API_KEY"), help="OpenRouter key for this request")
    parser.add_argument("--model", default="google/gemini-2.5-flash", help="Allowed OpenRouter model id")
    args = parser.parse_args()

    if not args.openrouter_api_key:
        print("❌ Provide --openrouter-api-key or set OPENROUTER_API_KEY in your shell.")
        sys.exit(1)

    if not test_health(args.url):
        sys.exit(1)

    test_evaluate(args.url, args.qp, args.ans, args.openrouter_api_key, args.model, args.ak)
