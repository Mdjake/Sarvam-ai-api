"""Sarvam Chat API - FastAPI on Vercel, with upstream token auto-refresh.

Deploy: this file + requirements.txt at the project root. Vercel detects
FastAPI from requirements.txt, loads `app` from app.py, and routes every
path to it. No vercel.json needed. Fluid compute is on by default, so SSE
streaming works.

--------------------------------------------------------------------------
Environment variables
--------------------------------------------------------------------------
Required
  UPSTREAM_TOKEN    bootstrap bearer. Used until a refresh succeeds.
  WRAPPER_API_KEY   what callers send in x-api-key.

Optional
  UPSTREAM_BASE     upstream origin.
  CLIENT_VERSION    x-client-version the gateway accepts.

Auto-refresh (set these and the token renews itself)
  REFRESH_URL       endpoint that mints a new access token.
  REFRESH_STYLE     how to present the refresh credential:
                      "body"   -> {"refresh_token": ...} in a JSON body
                      "header" -> Authorization: Bearer <refresh token>
                      "cookie" -> Cookie: <REFRESH_COOKIE verbatim>
  REFRESH_TOKEN     the refresh token (for body / header styles)
  REFRESH_COOKIE    raw cookie string (for cookie style)
  TOKEN_FIELD       JSON field holding the new access token.
                    Default: tries access_token, token, accessToken,
                    id_token, jwt, data.access_token.

Refresh happens two ways: proactively 5 minutes before the JWT's `exp`, and
reactively if the upstream answers 401 (one retry, then give up).
"""

import base64
import json
import os
import random
import time
from typing import AsyncIterator, Optional, Tuple

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

app = FastAPI(title="Sarvam Chat API", version="1.1.0")

ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
DEFAULT_BASE = "https://chat.sarvamclaw.sarvam.ai"
DEFAULT_CLIENT_VERSION = "a3075106ecbe"
TOKEN_FIELDS = ("access_token", "token", "accessToken", "id_token", "jwt")
REFRESH_LEAD = 300  # refresh this many seconds before expiry
TIMEOUT = httpx.Timeout(120.0, connect=15.0)


# ------------------------------------------------------------- token manager
_cache = {"token": None, "exp": 0.0}


def jwt_exp(token: str) -> float:
    """Read `exp` out of a JWT without verifying it. 0 means unknown."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return float(json.loads(base64.urlsafe_b64decode(payload)).get("exp", 0))
    except Exception:
        return 0.0


def _pick_token(body) -> Optional[str]:
    """Find the access token in whatever shape the refresh endpoint returns."""
    if isinstance(body, str) and body.count(".") == 2:
        return body
    if not isinstance(body, dict):
        return None
    named = os.environ.get("TOKEN_FIELD")
    if named:
        value = body.get(named)
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return value.get("access_token") or value.get("token")
    for field in TOKEN_FIELDS:
        value = body.get(field)
        if isinstance(value, str) and value:
            return value
    nested = body.get("data")
    if isinstance(nested, dict):
        for field in TOKEN_FIELDS:
            value = nested.get(field)
            if isinstance(value, str) and value:
                return value
    return None


async def refresh_token() -> Optional[str]:
    """Ask the auth endpoint for a fresh access token. None if unconfigured."""
    url = os.environ.get("REFRESH_URL")
    if not url:
        return None
    style = (os.environ.get("REFRESH_STYLE") or "body").lower()
    headers = {"accept": "application/json", "origin": "https://indus.sarvam.ai",
               "referer": "https://indus.sarvam.ai/"}
    content = None
    secret = os.environ.get("REFRESH_TOKEN")

    if style == "cookie":
        cookie = os.environ.get("REFRESH_COOKIE")
        if not cookie:
            return None
        headers["cookie"] = cookie
    elif style == "header":
        if not secret:
            return None
        headers["authorization"] = "Bearer " + secret
    else:
        if not secret:
            return None
        headers["content-type"] = "application/json"
        content = json.dumps({"refresh_token": secret})

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(url, headers=headers, content=content)
        if resp.status_code >= 400:
            return None
        text = resp.text.strip()
        try:
            token = _pick_token(json.loads(text))
        except Exception:
            token = text if text.count(".") == 2 else None

    if token:
        _cache["token"] = token
        _cache["exp"] = jwt_exp(token)
    return token


async def current_token(force: bool = False) -> str:
    """A usable bearer: cached, then refreshed, then the bootstrap env var."""
    now = time.time()
    cached = _cache["token"]
    if cached and not force and (_cache["exp"] == 0 or _cache["exp"] - REFRESH_LEAD > now):
        return cached
    if force or not cached or (_cache["exp"] and _cache["exp"] - REFRESH_LEAD <= now):
        fresh = await refresh_token()
        if fresh:
            return fresh
    if cached:
        return cached
    bootstrap = os.environ.get("UPSTREAM_TOKEN")
    if not bootstrap:
        raise RuntimeError("No upstream token: set UPSTREAM_TOKEN or REFRESH_URL")
    _cache["token"] = bootstrap
    _cache["exp"] = jwt_exp(bootstrap)
    return bootstrap


# ------------------------------------------------------------------- helpers
def err(status, code, message, **extra):
    body = {"error": {"code": code, "message": message, "status": status}}
    body["error"].update(extra)
    return JSONResponse(status_code=status, content=body)


def require_key(request: Request):
    expected = os.environ.get("WRAPPER_API_KEY")
    if not expected:
        return err(500, "server_misconfigured", "WRAPPER_API_KEY is not set")
    if request.headers.get("x-api-key") != expected:
        return err(401, "unauthorized", "Missing or invalid x-api-key header")
    return None


def new_ulid():
    ms = int(time.time() * 1000)
    out = ""
    for _ in range(10):
        out = ULID_ALPHABET[ms % 32] + out
        ms //= 32
    return out + "".join(random.choice(ULID_ALPHABET) for _ in range(16))


def upstream_headers(token, stream=False):
    return {
        "authorization": "Bearer " + token,
        "origin": "https://indus.sarvam.ai",
        "referer": "https://indus.sarvam.ai/",
        "x-client-version": os.environ.get("CLIENT_VERSION", DEFAULT_CLIENT_VERSION),
        "x-client-platform": "web",
        "x-panja-surface": "cowork",
        "content-type": "application/json",
        "accept": "text/event-stream" if stream else "application/json",
    }


def base():
    return os.environ.get("UPSTREAM_BASE", DEFAULT_BASE).rstrip("/")


async def call(method, path, body=None, stream=False) -> Tuple[int, str]:
    """Upstream request. On 401 it refreshes the token once and retries."""
    payload = json.dumps(body) if body is not None else None
    for attempt in (0, 1):
        token = await current_token(force=attempt > 0)
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.request(
                method, base() + path,
                headers=upstream_headers(token, stream=stream),
                content=payload,
            )
            status, text = resp.status_code, resp.text
        if status == 401 and attempt == 0 and os.environ.get("REFRESH_URL"):
            continue
        return status, text
    return status, text


def map_upstream_failure(status, text):
    if status == 401:
        hint = "Set REFRESH_URL or update UPSTREAM_TOKEN." if not os.environ.get("REFRESH_URL") \
            else "Refresh was attempted and still rejected."
        return err(401, "upstream_token_expired", "The upstream token was rejected. " + hint)
    if status == 404:
        return err(404, "not_found", "Upstream resource not found")
    if status == 429:
        return err(429, "rate_limited", "Upstream rate limit hit")
    if status == 400:
        try:
            detail = json.loads(text)
        except Exception:
            detail = text[:400]
        return err(400, "upstream_validation", "Upstream rejected the request", detail=detail)
    return err(502, "upstream_error", "Upstream returned an unexpected status",
               upstream_status=status, detail=text[:400])


def normalise(raw):
    msgs = raw.get("messages") or []
    # Upstream ULIDs are not creation-ordered: sort by timestamp, always.
    msgs = sorted(msgs, key=lambda m: (m.get("metadata") or {}).get("createdAt") or "")
    out = []
    for m in msgs:
        parts = m.get("parts") or []
        out.append({
            "id": m.get("id"),
            "role": m.get("role"),
            "text": "".join(p.get("text", "") for p in parts if p.get("type") == "text"),
            "reasoning": "".join(p.get("text", "") for p in parts
                                 if p.get("type") == "reasoning") or None,
            "createdAt": (m.get("metadata") or {}).get("createdAt"),
        })
    return {
        "id": raw.get("id"),
        "title": raw.get("title"),
        "createdAt": raw.get("createdAt"),
        "lastActiveAt": raw.get("lastActiveAt"),
        "activeResponseId": raw.get("activeResponseId"),
        "pinned": raw.get("pinned", False),
        "hasMore": raw.get("hasMore", False),
        "nextBeforeCursor": raw.get("nextBeforeCursor"),
        "messages": out,
    }


def parse_sse(text):
    """Aggregate an upstream SSE transcript into a single reply."""
    reply, reasoning, message_id, finish = "", "", None, None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except Exception:
            continue
        t = ev.get("type")
        if t == "start":
            message_id = ev.get("messageId")
        elif t == "text-delta":
            reply += ev.get("delta", "")
        elif t == "reasoning-delta":
            reasoning += ev.get("delta", "")
        elif t == "finish":
            finish = ev.get("finishReason")
    return reply, reasoning, message_id, finish


# -------------------------------------------------------------------- routes
@app.get("/health")
async def health():
    """Liveness plus whether auto-refresh is armed. Never leaks the token."""
    now = time.time()
    exp = _cache["exp"]
    return {
        "status": "ok",
        "auto_refresh": bool(os.environ.get("REFRESH_URL")),
        "token_cached": bool(_cache["token"]),
        "token_expires_in": int(exp - now) if exp else None,
    }


@app.get("/api/conversations")
async def list_conversations(request: Request, limit: int = 20):
    bad = require_key(request)
    if bad:
        return bad
    status, text = await call("GET", "/v1/conversations?limit=%d" % max(1, min(limit, 100)))
    if status != 200:
        return map_upstream_failure(status, text)
    data = json.loads(text).get("data") or []
    return {"data": [{
        "id": c.get("id"), "title": c.get("title"),
        "createdAt": c.get("createdAt"), "lastActiveAt": c.get("lastActiveAt"),
        "pinned": c.get("pinned", False)} for c in data]}


@app.post("/api/conversations")
async def create_conversation(request: Request):
    bad = require_key(request)
    if bad:
        return bad
    try:
        body = await request.json()
    except Exception:
        body = {}
    payload = {"title": body["title"]} if body.get("title") else {}
    status, text = await call("POST", "/v1/conversations", payload)
    if status not in (200, 201):
        return map_upstream_failure(status, text)
    return JSONResponse(status_code=201, content=normalise(json.loads(text)))


@app.get("/api/conversations/{cid}")
async def get_conversation(cid: str, request: Request):
    bad = require_key(request)
    if bad:
        return bad
    status, text = await call("GET", "/v1/conversations/" + cid)
    if status != 200:
        return map_upstream_failure(status, text)
    return normalise(json.loads(text))


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str, request: Request):
    bad = require_key(request)
    if bad:
        return bad
    status, text = await call("DELETE", "/v1/conversations/" + cid)
    if status not in (200, 204):
        return map_upstream_failure(status, text)
    return {"deleted": True, "id": cid}


@app.post("/api/conversations/{cid}/messages")
async def send_message(cid: str, request: Request):
    """Send text and get the reply.

    {"stream": true} -> relays upstream SSE frames as they arrive
    default          -> waits for the turn to finish, returns one reply string
    """
    bad = require_key(request)
    if bad:
        return bad
    try:
        body = await request.json()
    except Exception:
        return err(400, "invalid_body", "Body must be JSON with a 'text' field")
    text_in = (body.get("text") or "").strip()
    if not text_in:
        return err(400, "invalid_body", "'text' is required and must be non-empty")

    payload = {"id": cid, "message": {
        "id": body.get("messageId") or new_ulid(),
        "role": "user",
        "parts": [{"type": "text", "text": text_in}]}}

    if body.get("stream"):
        return await _relay_stream(payload)

    status, text = await call("POST", "/v1/responses", payload, stream=True)
    if status != 200:
        return map_upstream_failure(status, text)
    reply, reasoning, upstream_msg_id, finish = parse_sse(text)
    return {
        "conversationId": cid,
        "messageId": payload["message"]["id"],
        "replyMessageId": upstream_msg_id,
        "reply": reply,
        "reasoning": reasoning or None,
        "finishReason": finish,
    }


async def _relay_stream(payload):
    """Pipe the upstream SSE body straight through, un-buffered."""
    async def frames() -> AsyncIterator[bytes]:
        token = await current_token()
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            async with client.stream("POST", base() + "/v1/responses",
                                     headers=upstream_headers(token, stream=True),
                                     content=json.dumps(payload)) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    yield json.dumps({"error": {"code": "upstream_error",
                                                "message": "Upstream rejected the stream",
                                                "status": resp.status_code,
                                                "detail": body[:300]}}).encode()
                    return
                async for chunk in resp.aiter_raw():
                    yield chunk

    return StreamingResponse(frames(), media_type="text/event-stream",
                             headers={"cache-control": "no-cache",
                                      "x-accel-buffering": "no"})


@app.get("/api/conversations/{cid}/events")
async def conversation_events(cid: str, request: Request):
    bad = require_key(request)
    if bad:
        return bad

    async def frames() -> AsyncIterator[bytes]:
        token = await current_token()
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            async with client.stream("GET", base() + "/v1/conversations/" + cid + "/events",
                                     headers=upstream_headers(token, stream=True)) as resp:
                if resp.status_code != 200:
                    yield json.dumps({"error": {"code": "upstream_error",
                                                "status": resp.status_code}}).encode()
                    return
                async for chunk in resp.aiter_raw():
                    yield chunk

    return StreamingResponse(frames(), media_type="text/event-stream",
                             headers={"cache-control": "no-cache"})


@app.exception_handler(StarletteHTTPException)
async def http_exception(request: Request, exc: StarletteHTTPException):
    code = "not_found" if exc.status_code == 404 else "http_error"
    return err(exc.status_code, code, str(exc.detail))


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    return err(500, "internal_error", str(exc)[:300])
