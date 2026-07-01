DEFAULT_MODEL = "google/gemini-2.5-flash"

# Pricing shown in comments = ₹ per million tokens (input / output)
# Converted at ~₹95/USD. Source: OpenRouter listings, current as of Jun 2026 — re-check before relying on it long-term
ALLOWED_MODELS_BY_FEATURE = {
    "answer_sheet_evaluation": {
        # Economy tier - cheapest vision-capable option
        "google/gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",   # ₹9.50 / ₹38 per million tokens

        # Standard tier - your current default, good balance
        "google/gemini-2.5-flash": "Gemini 2.5 Flash",             # ₹28.50 / ₹237.50 per million tokens

        # Mid-premium - alternate provider, useful for failover/comparison
        "openai/gpt-4.1": "GPT-4.1",                                # ₹190 / ₹760 per million tokens (approx, verify on OpenRouter)

        # Premium tier - strongest reasoning, most expensive
        "anthropic/claude-sonnet-4": "Claude Sonnet 4",             # ₹285 / ₹1,425 per million tokens
        "google/gemini-2.5-pro": "Gemini 2.5 Pro",                  # ₹118.75 / ₹950 per million tokens
    }
}


def is_allowed_model(feature: str, model: str) -> bool:
    return model in ALLOWED_MODELS_BY_FEATURE.get(feature, {})


def list_allowed_models(feature: str) -> list[dict[str, str]]:
    return [
        {"id": model_id, "label": label}
        for model_id, label in ALLOWED_MODELS_BY_FEATURE.get(feature, {}).items()
    ]