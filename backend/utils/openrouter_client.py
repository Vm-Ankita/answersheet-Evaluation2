import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from contextvars import ContextVar
from dataclasses import dataclass

from config.models import DEFAULT_MODEL
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("openrouter_client")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = DEFAULT_MODEL

_request_api_key: ContextVar[str | None] = ContextVar("openrouter_api_key", default=None)
_request_model: ContextVar[str | None] = ContextVar("openrouter_model", default=None)


@dataclass
class OpenRouterResponse:
    text: str
    raw: dict


class Part:
    def __init__(self, part_type: str, text: str | None = None, data: bytes | None = None, mime_type: str | None = None):
        self.part_type = part_type
        self.text = text
        self.data = data
        self.mime_type = mime_type

    @classmethod
    def from_text(cls, text: str):
        return cls(part_type="text", text=text)

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: str):
        return cls(part_type="bytes", data=data, mime_type=mime_type)


class OpenRouterClient:
    def __init__(self, api_key: str):
        self.api_key = _normalise_api_key(api_key)
        self.site_url = os.getenv("OPENROUTER_SITE_URL")
        self.app_name = os.getenv("OPENROUTER_APP_NAME", "AI Answer Sheet Evaluator")

    def generate_content(self, model: str, contents, max_tokens: int = 4096) -> OpenRouterResponse:
        content_parts = [_to_openrouter_part(part) for part in contents]
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_object"
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-OpenRouter-Title": self.app_name,
        }
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url

        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenRouter HTTP {e.code}: {error_body}") from e

        message = data.get("choices", [{}])[0].get("message", {})
        text = message.get("content", "")
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if part.get("type") == "text")
        return OpenRouterResponse(text=text, raw=data)


def _to_openrouter_part(part) -> dict:
    if isinstance(part, str):
        return {"type": "text", "text": part}

    if getattr(part, "part_type", None) == "text":
        return {"type": "text", "text": part.text or ""}

    if getattr(part, "part_type", None) == "bytes":
        mime_type = part.mime_type or "application/octet-stream"
        encoded = base64.b64encode(part.data or b"").decode("utf-8")
        data_url = f"data:{mime_type};base64,{encoded}"

        if mime_type == "application/pdf":
            return {
                "type": "file",
                "file": {
                    "filename": "document.pdf",
                    "file_data": data_url,
                },
            }

        if mime_type.startswith("image/"):
            return {
                "type": "image_url",
                "image_url": {
                    "url": data_url,
                },
            }

        return {
            "type": "file",
            "file": {
                "filename": "attachment",
                "file_data": data_url,
            },
        }

    raise TypeError(f"Unsupported content part: {type(part)!r}")


def _normalise_api_key(api_key: str) -> str:
    key = " ".join(str(api_key or "").strip().split())
    if key.lower().startswith("bearer "):
        key = key.split(" ", 1)[1].strip()
    return key


def get_openrouter_client() -> OpenRouterClient:
    api_key = _normalise_api_key(_request_api_key.get() or "")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY must be supplied with this request.")
    logger.info("OpenRouter request client initialised.")
    return OpenRouterClient(api_key=api_key)


def set_openrouter_request_config(api_key: str, model: str):
    return (
        _request_api_key.set(_normalise_api_key(api_key)),
        _request_model.set(model),
    )


def reset_openrouter_request_config(tokens):
    api_key_token, model_token = tokens
    _request_api_key.reset(api_key_token)
    _request_model.reset(model_token)


def generate_with_retry(
    client,
    model: str,
    contents,
    max_retries: int = 3,
    delay: int = 8,
    max_tokens: int = 4096,
):
    effective_model = _request_model.get() or model
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"OpenRouter call - attempt {attempt}/{max_retries} (model={effective_model})")
            response = client.generate_content(
                model=effective_model,
                contents=contents,
                max_tokens=max_tokens,
            )
            logger.info(f"OpenRouter call succeeded on attempt {attempt}.")
            return response

        except Exception as e:
            error_str = str(e)
            is_retryable = (
                "408" in error_str
                or "429" in error_str
                or "500" in error_str
                or "502" in error_str
                or "503" in error_str
                or "timeout" in error_str.lower()
                or "temporarily unavailable" in error_str.lower()
                or "overloaded" in error_str.lower()
            )

            logger.error(
                f"OpenRouter call failed on attempt {attempt}/{max_retries}. "
                f"Retryable: {is_retryable}. Error: {error_str}"
            )

            if is_retryable and attempt < max_retries:
                wait = delay * attempt
                logger.warning(f"Retrying in {wait}s...")
                time.sleep(wait)
                continue

            logger.critical(
                f"OpenRouter API permanently failed after {attempt} attempt(s). "
                f"Cause: {error_str}"
            )
            raise RuntimeError(
                f"OpenRouter API failed after {attempt} attempt(s). Cause: {error_str}"
            ) from e

    raise RuntimeError(f"OpenRouter API unavailable after {max_retries} retries.")
