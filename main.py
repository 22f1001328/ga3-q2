import os
import base64
import re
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
MODEL = "gemini-2.0-flash"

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


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/answer-image", response_model=QAResponse)
def answer_image(req: QARequest):
    raw = base64.b64decode(_clean_b64(req.image_base64))
    mime = _guess_mime(raw)

    resp = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=raw, mime_type=mime),
            f"{SYSTEM_PROMPT}\n\nQuestion: {req.question}",
        ],
    )

    answer = (resp.text or "").strip()
    answer = answer.strip("`").strip()  # strip stray markdown/quotes

    # Normalize numeric answers: if the answer is essentially a number
    # (possibly wrapped in currency words/symbols/units), return only the number.
    stripped = re.sub(r"(?i)\b(rs|inr|usd|eur|gbp|total|is|the|amount)\b", "", answer)
    stripped = stripped.replace("$", "").replace("₹", "").replace("€", "").replace("£", "")
    m = re.fullmatch(r"[\s:.-]*(-?\d[\d,]*\.?\d*)\s*%?[\s.]*", stripped)
    if m:
        answer = m.group(1).replace(",", "")

    return QAResponse(answer=str(answer))
