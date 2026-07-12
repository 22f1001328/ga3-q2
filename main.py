import os
import base64
import re
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Multimodal QA API")

# --- CORS: allow the grader (Cloudflare Worker) to call from any origin ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini client (reads GEMINI_API_KEY / GOOGLE_API_KEY from env)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Tried in order. Current free-tier models first; fall to next on quota errors.
# Override the whole list with env var GEMINI_MODELS="a,b,c" if needed.
MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-2.5-flash,gemini-flash-latest,gemini-2.5-flash-lite,gemini-2.0-flash",
    ).split(",")
    if m.strip()
]

SYSTEM_PROMPT = (
    "You are a precise data-extraction assistant for scanned documents "
    "(charts, receipts, invoices, tables, pie charts). "
    "Read the image and answer the question. "
    "Rules:\n"
    "- Answer with ONLY the value, no explanation.\n"
    "- For numeric answers return only the number (e.g. 4089.35). "
    "No currency symbols, no units, no thousands separators/commas.\n"
    "- Do not add words like 'The total is'. Just the answer."
)


class QARequest(BaseModel):
    image_base64: str
    question: str


class QAResponse(BaseModel):
    answer: str


def _clean_b64(s: str) -> str:
    # Strip data-URL prefix if present, e.g. "data:image/png;base64,...."
    if "," in s and s.strip().startswith("data:"):
        s = s.split(",", 1)[1]
    return s.strip()


def _guess_mime(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/png"


def _is_retryable(err: Exception) -> bool:
    s = str(err).lower()
    return ("429" in s or "resource_exhausted" in s or "quota" in s
            or "503" in s or "unavailable" in s)


def _normalize(answer: str) -> str:
    answer = (answer or "").strip().strip("`").strip().strip('"').strip()
    # If the answer is essentially a number (maybe wrapped in currency
    # words/symbols/units), return only the number.
    stripped = re.sub(r"(?i)\b(rs|inr|usd|eur|gbp|total|is|the|amount)\b", "", answer)
    for sym in ("$", "\u20b9", "\u20ac", "\u00a3"):
        stripped = stripped.replace(sym, "")
    m = re.fullmatch(r"[\s:.-]*(-?\d[\d,]*\.?\d*)\s*%?[\s.]*", stripped)
    if m:
        return m.group(1).replace(",", "")
    return answer


def _ask_gemini(raw: bytes, mime: str, question: str) -> str:
    contents = [
        types.Part.from_bytes(data=raw, mime_type=mime),
        f"{SYSTEM_PROMPT}\n\nQuestion: {question}",
    ]
    last_err = None
    for model in MODELS:
        for attempt in range(2):  # one retry per model on transient errors
            try:
                resp = client.models.generate_content(model=model, contents=contents)
                return resp.text or ""
            except Exception as e:  # noqa: BLE001
                last_err = e
                if _is_retryable(e) and attempt == 0:
                    time.sleep(2)
                    continue
                break  # non-retryable, or retry used up -> try next model
    raise last_err if last_err else RuntimeError("No models available")


@app.get("/")
def health():
    return {"status": "ok", "models": MODELS}


@app.post("/answer-image", response_model=QAResponse)
def answer_image(req: QARequest):
    try:
        raw = base64.b64decode(_clean_b64(req.image_base64))
        mime = _guess_mime(raw)
        text = _ask_gemini(raw, mime, req.question)
        return QAResponse(answer=_normalize(text))
    except Exception:  # noqa: BLE001
        # Never return a raw 500 to the grader; return 200 with empty string.
        return QAResponse(answer="")