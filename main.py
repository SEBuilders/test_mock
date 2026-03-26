# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "fastapi>=0.111.0",
#   "pydantic>=2.7.0",
#   "uvicorn>=0.29.0",
# ]
# ///
#
# ── uv quick-start ────────────────────────────────────────────────────────────
#   Test all 5 modes   →  uv run main.py
#   Start API server   →  uv run uvicorn main:app --reload
#   No pip / venv step needed — uv resolves & caches deps automatically.
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal, Optional
import json
import logging
import os
import random

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Output Validation Pipeline", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ■■ MOCK LLM — do not modify ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
# Intentionally misbehaves depending on the mode you pass in:
#   "good"          all 5 fields present, scores 1.0-5.0
#   "bad_range"     scores outside the valid range (e.g. 6.4, 7.9)
#   "missing"       omits 2 of the 5 required fields
#   "wrong_type"    returns scores as strings instead of floats
#   "null_category" one category is null — LLM could not assess it

CATEGORIES = ["clarity", "engagement", "structure", "delivery", "responsiveness"]


def call_llm(transcript: str, mode: str = "good") -> str:
    if mode == "good":
        scores = {c: round(random.uniform(1.0, 5.0), 1) for c in CATEGORIES}
        return json.dumps({
            "scores": scores,
            "confidence": "high",
            "timestamp_evidence": {"clarity": "0:02:14"},
        })
    elif mode == "bad_range":
        scores = {c: round(random.uniform(5.5, 9.0), 1) for c in CATEGORIES}
        return json.dumps({"scores": scores, "confidence": "medium"})
    elif mode == "missing":
        partial = {c: round(random.uniform(1.0, 5.0), 1) for c in CATEGORIES[:3]}
        return json.dumps({"scores": partial, "confidence": "low"})
    elif mode == "wrong_type":
        scores = {c: random.choice(["excellent", "good", "fair"]) for c in CATEGORIES}
        return json.dumps({"scores": scores})
    elif mode == "null_category":
        scores = {c: round(random.uniform(1.0, 5.0), 1) for c in CATEGORIES}
        scores["responsiveness"] = None
        return json.dumps({
            "scores": scores,
            "null_reason": {"responsiveness": "Insufficient evidence"},
        })


# ■■ YOUR TASK ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
#
# Implement the three functions below.
# The mock LLM and the API endpoint are already wired up — do not modify them.


def build_prompt(transcript: str) -> str:
    """
    Return the system prompt sent to the LLM.

    Instructs the model to return structured JSON with:
      - A score (float, 1.0–5.0) for each of the 5 categories
      - A confidence level: "high" | "medium" | "low"
      - Optional timestamp evidence for each scored category
      - What to do when a category cannot be assessed
    """
    return f"""You are an expert communication coach. Analyse the transcript below and
return ONLY a valid JSON object — no markdown fences, no prose, no extra keys.

Required JSON schema
--------------------
{{
  "scores": {{
    "clarity":        <float 1.0–5.0  |  null if unassessable>,
    "engagement":     <float 1.0–5.0  |  null if unassessable>,
    "structure":      <float 1.0–5.0  |  null if unassessable>,
    "delivery":       <float 1.0–5.0  |  null if unassessable>,
    "responsiveness": <float 1.0–5.0  |  null if unassessable>
  }},
  "confidence": "<high | medium | low>",
  "timestamp_evidence": {{
    "<category>": "<HH:MM:SS>"
  }},
  "null_reason": {{
    "<category>": "<one-line reason>"
  }}
}}

Hard rules
----------
1. ALL five keys in "scores" MUST be present — never omit a category.
2. Each score MUST be a JSON number (float) in [1.0, 5.0] rounded to 1 decimal
   place, OR exactly JSON null — never a string like "good" or "excellent".
3. If a category cannot be assessed, set its score to null and explain why in
   "null_reason".
4. "confidence" MUST be exactly one of: "high", "medium", "low".
5. Do NOT add any keys beyond those listed in the schema.

Transcript
----------
{transcript}"""


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic validation models
# ─────────────────────────────────────────────────────────────────────────────

class CategoryScore(BaseModel):
    """
    Validates a single category result from the LLM.

    Handles every failure mode:
      • Valid float in [1.0, 5.0]          → accepted
      • Float outside range (bad_range)     → ValidationError
      • String score like "excellent"       → ValidationError
      • null score WITH a reason string     → accepted
      • null score WITHOUT a reason         → ValidationError
    """

    score: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    null_reason: Optional[str] = None

    @field_validator("score", mode="before")
    @classmethod
    def validate_score_type_and_range(cls, v: object) -> Optional[float]:
        if v is None:
            return None

        # Reject non-numeric strings ("excellent", "good", "fair", …)
        if isinstance(v, str):
            raise ValueError(
                f"Score must be a number, received string {v!r}. "
                "The LLM must not return scores as strings."
            )

        if not isinstance(v, (int, float)):
            raise ValueError(
                f"Score must be a float, got {type(v).__name__}: {v!r}"
            )

        v = float(v)
        if not (1.0 <= v <= 5.0):
            raise ValueError(
                f"Score {v} is outside the valid range [1.0, 5.0]."
            )
        return v

    @model_validator(mode="after")
    def null_score_requires_reason(self) -> "CategoryScore":
        """A null score must always be accompanied by a null_reason."""
        if self.score is None and not self.null_reason:
            raise ValueError(
                "Category score is null but no null_reason was provided."
            )
        return self


class LLMOutput(BaseModel):
    """
    Full validation model for the LLM's JSON payload.

    Accepts the raw nested structure the mock LLM returns and rejects
    every intentional failure mode via model + field validators:
      • bad_range     — out-of-range floats caught by CategoryScore field validator
      • missing       — absent categories caught by model_validator (before)
      • wrong_type    — string scores caught by CategoryScore field validator
      • null_category — null + reason → accepted; null without reason → rejected
    """

    clarity: CategoryScore
    engagement: CategoryScore
    structure: CategoryScore
    delivery: CategoryScore
    responsiveness: CategoryScore
    confidence: Literal["high", "medium", "low"] = "low"  # default when LLM omits it
    timestamp_evidence: Optional[dict] = None

    @model_validator(mode="before")
    @classmethod
    def unpack_llm_payload(cls, data: object) -> dict:
        """
        Flatten the nested LLM payload:
          { "scores": {...}, "confidence": "...", "null_reason": {...} }
        into the structure Pydantic expects for per-category fields.
        Also checks that all 5 categories are present before field validation.
        """
        if not isinstance(data, dict):
            raise ValueError("LLM response must be a JSON object.")

        scores = data.get("scores")
        if not isinstance(scores, dict):
            raise ValueError("'scores' key is missing or is not an object.")

        missing = [c for c in CATEGORIES if c not in scores]
        if missing:
            raise ValueError(
                f"LLM response is missing required categories: {missing}"
            )

        null_reasons: dict = data.get("null_reason") or {}

        transformed: dict = {
            "confidence": data.get("confidence") or "low",  # default when LLM omits field
            "timestamp_evidence": data.get("timestamp_evidence"),
        }
        for cat in CATEGORIES:
            transformed[cat] = {
                "score": scores[cat],
                "null_reason": null_reasons.get(cat),
            }

        return transformed

    def to_response_dict(self) -> dict:
        """Serialise to a clean, API-ready response dict."""
        return {
            "scores": {cat: getattr(self, cat).score for cat in CATEGORIES},
            "confidence": self.confidence,
            "timestamp_evidence": self.timestamp_evidence or {},
            "null_reasons": {
                cat: getattr(self, cat).null_reason
                for cat in CATEGORIES
                if getattr(self, cat).null_reason
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main processing function
# ─────────────────────────────────────────────────────────────────────────────

_MAX_RETRIES = 3


def process_transcript(transcript: str, llm_mode: str = "good") -> dict | None:
    """
    Full pipeline:
      1. Call call_llm() to get a raw JSON string.
      2. Parse the JSON string.
      3. Validate the parsed payload with LLMOutput.
      4. Retry up to _MAX_RETRIES times on any failure, logging each error.
      5. Return a graceful fallback dict after exhausting all retries — never
         propagate an unhandled exception to the caller.
    """
    last_error: str = "unknown error"
    attempt_log: list[dict] = []          # collect real per-attempt details

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            raw: str = call_llm(transcript, mode=llm_mode)
            logger.info(
                "Attempt %d/%d | raw response: %s", attempt, _MAX_RETRIES, raw
            )

            # Step 1 — Parse JSON
            try:
                payload: dict = json.loads(raw)
            except json.JSONDecodeError as exc:
                last_error = f"JSON parse error: {exc}"
                attempt_log.append({"attempt": attempt, "status": "warn",
                                     "raw": raw, "error": last_error})
                logger.warning(
                    "Attempt %d/%d | %s", attempt, _MAX_RETRIES, last_error
                )
                continue

            # Step 2 — Pydantic validation
            try:
                output = LLMOutput(**payload)
            except Exception as exc:
                last_error = f"Validation error: {exc}"
                attempt_log.append({"attempt": attempt, "status": "warn",
                                     "raw": raw, "error": last_error})
                logger.warning(
                    "Attempt %d/%d | %s", attempt, _MAX_RETRIES, last_error
                )
                continue

            # Step 3 — Success
            logger.info(
                "Attempt %d/%d | validation passed ✓", attempt, _MAX_RETRIES
            )
            result = output.to_response_dict()
            result["attempt_log"] = [{"attempt": attempt, "status": "ok",
                                       "raw": raw, "error": None}]
            return result

        except Exception as exc:   # safety net — should never fire
            last_error = f"Unexpected error: {exc}"
            attempt_log.append({"attempt": attempt, "status": "err",
                                 "raw": "", "error": last_error})
            logger.error(
                "Attempt %d/%d | %s", attempt, _MAX_RETRIES, last_error
            )
            continue

    # All retries exhausted — return a graceful fallback instead of raising
    logger.error(
        "All %d attempts exhausted for mode=%r. Last error: %s",
        _MAX_RETRIES,
        llm_mode,
        last_error,
    )
    return {
        "status": "fallback",
        "fallback": True,
        "message": f"Analysis unavailable after {_MAX_RETRIES} attempts.",
        "last_error": last_error,
        "attempt_log": attempt_log,
        "scores": {cat: None for cat in CATEGORIES},
        "confidence": "low",
        "timestamp_evidence": {},
        "null_reasons": {},
    }


# ■■ API ENDPOINT — do not modify ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
@app.get("/")
def demo_ui():
    """Serve the interactive demo UI."""
    html_path = os.path.join(os.path.dirname(__file__), "demo.html")
    return FileResponse(html_path, media_type="text/html")


@app.post("/analyze")
def analyze(payload: dict):
    transcript = payload.get("transcript", "sample transcript")
    mode = payload.get("mode", "good")
    result = process_transcript(transcript, llm_mode=mode)
    if result is None:
        raise HTTPException(status_code=422, detail="Analysis unavailable")
    return result


# ■■ TEST ALL 5 MODES (run: uv run main.py) ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
if __name__ == "__main__":
    for mode in ["good", "bad_range", "missing", "wrong_type", "null_category"]:
        print(f"\n--- mode: {mode} ---")
        result = process_transcript("test transcript", llm_mode=mode)
        print(json.dumps(result, indent=2))
