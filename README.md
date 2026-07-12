# Multimodal QA API

FastAPI service that accepts a base64 image + question and returns an extracted answer using Google Gemini.

- **Endpoint:** `POST /answer-image`
- **Request:** `{"image_base64": "...", "question": "..."}`
- **Response:** `{"answer": "..."}`
- CORS enabled for all origins.

## Get a free Gemini API key
1. Go to https://aistudio.google.com/apikey
2. Create an API key (free tier is enough for this task).

## Run locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here
uvicorn main:app --reload --port 8000
# test:
curl -X POST http://localhost:8000/answer-image \
  -H "Content-Type: application/json" \
  -d '{"image_base64":"<b64>","question":"What is the total?"}'
```

## Deploy — pick ONE

### Option A: Render (easiest, free)
1. Push these files to a GitHub repo.
2. On https://render.com -> New -> Web Service -> connect the repo.
3. It auto-detects `render.yaml`. Add env var `GEMINI_API_KEY`.
4. Deploy. Your URL: `https://<name>.onrender.com`
5. Grader calls `https://<name>.onrender.com/answer-image`.

### Option B: Hugging Face Spaces (free, Docker)
1. Create a new Space -> SDK: **Docker**.
2. Upload `Dockerfile`, `main.py`, `requirements.txt`.
3. In Settings -> Variables and secrets, add secret `GEMINI_API_KEY`.
4. URL: `https://<user>-<space>.hf.space/answer-image`

### Option C: Fly.io
```bash
fly launch --no-deploy
fly secrets set GEMINI_API_KEY=your_key
fly deploy
```

### Option D: Cloudflare Tunnel (run locally, expose publicly)
```bash
export GEMINI_API_KEY=your_key
uvicorn main:app --host 0.0.0.0 --port 8000 &
cloudflared tunnel --url http://localhost:8000
# use the printed https://<random>.trycloudflare.com URL
```

## Submit
Submit your base URL (without `/answer-image`). The grader appends the path.
