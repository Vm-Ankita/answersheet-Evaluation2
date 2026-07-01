from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import evaluate

app = FastAPI(
    title="AI Answer Sheet Evaluator",
    description="""
## AI-Powered Answer Sheet Evaluation Module

Automatically evaluate handwritten student answer sheets using OpenRouter AI models.

### How it works
1. Upload a **Question Paper** (PDF or Image)
2. Upload the **Student's Answer Sheet** (PDF or Image)
3. Optionally upload an **Answer Key** (PDF or Image)
4. Get back **question-wise marks, feedback, missing points, and faculty review flags**

### Supported Formats
- PDF
- PNG, JPG, JPEG, WEBP

### Confidence Levels
| Confidence | Status |
|-----------|--------|
| ≥ 85% | Auto-approved |
| 60–85% | Review Suggested |
| < 60% | Faculty Review Required |
    """,
    version="1.0.0",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(evaluate.router, prefix="/api", tags=["Evaluation"])


@app.get("/", tags=["Health"])
def root():
    return {
        "status": "running",
        "message": "AI Answer Sheet Evaluator is live.",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}
