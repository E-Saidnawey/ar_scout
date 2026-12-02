"""
ingestion/_chartmetric_client.py

Shared Chartmetric HTTP helpers used by seed_artists.py and chartmetric_pull.py.

Public surface:
    get_chartmetric_token(session, call_counter) → str
    cm_get(path, params, session, cache_key, call_counter, token, ttl_seconds=None) → dict
    build_cache_key(prefix, path, params) → str
    cache_get(session, key) → dict | list | None
    cache_set(session, key, data, ttl_seconds=None) → None
    parse_cm_id(artist_id) → int | None

All functions are prefix-free so importing modules can alias them with their
preferred private prefix (e.g. ``from _chartmetric_client import cm_get as _cm_get``).
"""

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urlencode

import requests

from config import (
    CHARTMETRIC_API_BASE,
    CHARTMETRIC_RATE_LIMIT_SECS,
    CHARTMETRIC_REFRESH_KEY,
    CHARTMETRIC_TOKEN_URL,
    CM_MAX_RETRIES,
)
from db.models import ApiResponseCache
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

CM_ID_PREFIX = "cm:"   # artists.artist_id = "cm:<chartmetric id>"
TOKEN_CACHE_KEY = "chartmetric:access_token"
DRY_RUN_TOKEN = "dry-run"   # cm_get() with this token counts calls instead of making them
_CACHE_TTL_DAYS = 7
_CM_TOKEN_BUFFER_SECS = 300  # refresh token 5 min before expiry


def parse_cm_id(artist_id: str) -> Optional[int]:
    """'cm:123' → 123; None for anything that isn't a Chartmetric artist id."""
    if not artist_id.startswith(CM_ID_PREFIX):
        return None
    try:
        return int(artist_id[len(CM_ID_PREFIX):])
    except ValueError:
        return None


def cache_get(session: Session, key: str) -> Optional[dict | list]:
    """Return cached JSON if present and not expired, else None."""
    row = session.get(ApiResponseCache, key)
    if row is None:
        return None
    if datetime.now(timezone.utc) > datetime.fromisoformat(row.expires_at):
        session.delete(row)
        session.flush()
        return None
    return json.loads(row.response_json)


def cache_set(
    session: Session,
    key: str,
    data: dict | list,
    ttl_seconds: Optional[int] = None,
) -> None:
    """Write or overwrite a cache entry. Default TTL is 7 days."""
    now = datetime.now(timezone.utc)
    expires = (
        now + timedelta(seconds=ttl_seconds)
        if ttl_seconds is not None
        else now + timedelta(days=_CACHE_TTL_DAYS)
    )
    row = session.get(ApiResponseCache, key)
    if row is None:
        row = ApiResponseCache(cache_key=key)
        session.add(row)
    row.response_json = json.dumps(data)
    row.fetched_at = now.isoformat()
    row.expires_at = expires.isoformat()
    session.flush()


def get_chartmetric_token(session: Session, call_counter: dict[str]) -> str:
    """
    Exchange CHARTMETRIC_REFRESH_KEY for a short-lived bearer token.

    Token is cached in api_response_cache with TTL = expires_in − 5 min.
    One POST /api/token per pipeline run; subsequent calls return the cached token.
    """
    cached = cache_get(session, TOKEN_CACHE_KEY)
    if cached is not None:
        log.debug("chartmetric token: cache hit")
        return cached["token"]

    if not CHARTMETRIC_REFRESH_KEY:
        raise SystemExit(
            "CHARTMETRIC_REFRESH_KEY is not set. Copy .env.example to .env "
            "and add your Chartmetric refresh token."
        )

    resp = requests.post(
        CHARTMETRIC_TOKEN_URL,
        json={"refreshtoken": CHARTMETRIC_REFRESH_KEY},
        headers={"Content-Type": "application/json"},
        timeout=15,
    )
    resp.raise_for_status()
    call_counter['chartMetric'] += 1

    data = resp.json()
    token = data.get("token") or data.get("access_token")
    if not token:
        raise ValueError(f"Chartmetric token response missing 'token' field: {data}")

    expires_in = int(data.get("expires_in", 3600))
    ttl = max(expires_in - _CM_TOKEN_BUFFER_SECS, 60)
    cache_set(session, TOKEN_CACHE_KEY, {"token": token}, ttl_seconds=ttl)
    log.debug("chartmetric token: refreshed (expires_in=%ds, cached %ds)", expires_in, ttl)
    return token


def build_cache_key(prefix: str, path: str, params: dict) -> str:
    """
    Build the full cache key for one request.

    Format: "<prefix>|<path>?<sorted params>", e.g.
        chartmetric:artist:123:stat:tiktok|/artist/123/social-audience-stats?domain=tiktok&since=...

    The readable prefix comes first so keys are easy to eyeball; the path and
    EVERY param (sorted, so dict order never matters) follow, so two different
    requests can never share a key.
    """
    query = urlencode(sorted((str(k), str(v)) for k, v in (params or {}).items()))
    return f"{prefix}|{path}?{query}"


def cm_get(
    path: str,
    params: dict,
    session: Session,
    cache_key: str,
    call_counter: dict[str],
    token: str,
    ttl_seconds: Optional[int] = None,
) -> dict:
    """
    Cached GET against the Chartmetric API.

    `cache_key` is a human-readable prefix; the real key is
    build_cache_key(cache_key, path, params), so it always includes the path
    and all params. A cache hit returns immediately and costs no API call.
    `ttl_seconds` sets how long a fresh response is cached (default 7 days).

    With DRY_RUN_TOKEN, a cache miss is only counted and answered with {"obj": []}.

    Enforces 1 req/sec. Retries with exponential backoff on 429 (CM_MAX_RETRIES attempts).
    Returns the full parsed JSON response dict.
    Raises requests.HTTPError on non-recoverable errors.
    """
    full_key = build_cache_key(cache_key, path, params)
    cached = cache_get(session, full_key)
    if cached is not None:
        log.debug("cm cache hit  %s", full_key)
        return cached

    if token == DRY_RUN_TOKEN:
        call_counter['chartMetric'] += 1
        cache_set(session, full_key, {"obj": []})   # a repeat is free, as in a real run
        return {"obj": []}

    url = f"{CHARTMETRIC_API_BASE}{path}"
    headers = {"Authorization": f"Bearer {token}"}
    backoff = 2.0

    for attempt in range(CM_MAX_RETRIES):
        resp = requests.get(url, params=params, headers=headers, timeout=20)
        call_counter['chartMetric'] += 1

        if resp.status_code == 429:
            wait = backoff * (2 ** attempt)
            log.warning("cm 429 on %s — backing off %.1fs (attempt %d)", path, wait, attempt + 1)
            call_counter['chartMetric'] -= 1  # didn't consume a real response
            time.sleep(wait)
            continue

        resp.raise_for_status()
        time.sleep(CHARTMETRIC_RATE_LIMIT_SECS)

        data = resp.json()
        cache_set(session, full_key, data, ttl_seconds=ttl_seconds)
        log.debug("cm cache miss %s (call #%d)", full_key, call_counter['chartMetric'])
        return data

    raise RuntimeError(f"Chartmetric GET {path} failed after {CM_MAX_RETRIES} retries (persistent 429)")
