import json
import os
import re
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

API_KEY_FILE = Path(__file__).parent / "api_key.txt"
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://safeai613.com/v1").rstrip("/")
UPSTREAM_URL = f"{BASE_URL}/responses"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini") 


def load_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and API_KEY_FILE.exists():
        key = API_KEY_FILE.read_text(encoding="utf-8-sig").strip()
    key = re.sub(r"^\s*\w+\s*=\s*", "", key)
    return key.strip().strip("\"' \t\r\n")


class ChatMessage(BaseModel):
    role: str      # "user" | "assistant" | "system"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


async def generate_reply(messages: list[ChatMessage]):
    """
    שולח את השיחה ל-OpenAI ומעביר את התשובה בזרימה (SSE) לדפדפן.
    OpenAI מחזיר שורות NDJSON; כאן מתרגמים אותן לאירועי SSE פשוטים
    בפורמט {"text": "..."} / {"error": "..."}.
    """
    api_key = load_api_key()
    if not api_key:
        yield 'data: {"error": "מפתח API חסר"}\n\n'
        yield "data: [DONE]\n\n"
        return

    payload = {
        "model": MODEL,
        "input": [m.model_dump() for m in messages],
        "stream": True,
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            async with client.stream(
                "POST",
                UPSTREAM_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    msg = f"שגיאה מהשרת ({resp.status_code})"
                    try:
                        err = json.loads(body)
                        err = err.get("error") or err.get("message") or err.get("detail") if isinstance(err, dict) else None
                        if isinstance(err, dict):
                            err = err.get("message")
                        if isinstance(err, str) and err:
                            msg = f"{msg}: {err[:300]}"
                    except json.JSONDecodeError:
                        if body.strip():
                            msg = f"{msg}: {body.strip()[:300]}"
                    if "blocked-by-llm" in msg or "SafeAI Filter" in msg:
                        # סינון הספק מתיר רק שאלות תכנות
                        msg = "שאלה זו לא קשורה לתכנות"
                    yield f"data: {json.dumps({'error': msg}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                streamed = False
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        evt = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    kind = evt.get("type", "")

                    if kind == "response.output_text.delta" and evt.get("delta"):
                        streamed = True
                        # עטיפה ב-JSON כדי לשמור נאמנה שורות חדשות ורווחים
                        yield f"data: {json.dumps({'text': evt['delta']}, ensure_ascii=False)}\n\n"
                    elif kind in ("error", "response.failed"):
                        err = evt.get("error") or (evt.get("response") or {}).get("error") or {}
                        text = err.get("message") if isinstance(err, dict) else str(err)
                        yield f"data: {json.dumps({'error': text or 'שגיאה מהספק'}, ensure_ascii=False)}\n\n"
                        break
                    elif kind == "response.completed" and not streamed:
                        # ספק שלא שולח דלתאות: לוקחים את הטקסט המלא מהתשובה הסופית
                        for item in (evt.get("response") or {}).get("output", []):
                            for part in item.get("content") or []:
                                if part.get("type") == "output_text" and part.get("text"):
                                    yield f"data: {json.dumps({'text': part['text']}, ensure_ascii=False)}\n\n"

    except httpx.TimeoutException:
        yield 'data: {"error": "פסק זמן בתקשורת עם השרת"}\n\n'
    except httpx.HTTPError as e:
        yield f"data: {json.dumps({'error': f'שגיאת תקשורת: {e.__class__.__name__}'}, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"


HTML_FILE = Path(__file__).parent / "chat.html"
ASSETS_DIR = Path(__file__).parent / "assets"

app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


@app.get("/", response_class=FileResponse)
async def index():
    """מגיש את דף הצ'אט מאותה כתובת — בלי צורך בשרת סטטי נוסף."""
    return FileResponse(HTML_FILE, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": MODEL, "has_key": bool(load_api_key())}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.messages:
        return JSONResponse({"error": "אין הודעות"}, status_code=400)
    return StreamingResponse(
        generate_reply(req.messages),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
