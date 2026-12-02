"""
ingestion/seed_artists.py

Discover and seed artists via Chartmetric's list/filter endpoint.

Primary discovery: seed_from_list_filter() — batch sweep with stage gate.
Manual adds:       seed_from_chartmetric_search() — single artist by name/ID.

Stage gate (check_stage_gate): monthly listeners inside
DISCOVERY_SPOTIFY_MONTHLY_LISTENERS and not on a major label. Genre never
removes an artist; it only feeds genre_match_score.

Usage:
  python -m ingestion.seed_artists                     # full discovery sweep
  python -m ingestion.seed_artists --test-mode         # cap at 5 artists
  python -m ingestion.seed_artists --add "Artist Name"  # add one artist by name or Chartmetric ID
"""

import argparse
import logging
import re
import sys
from datetime import date, datetime
from typing import Optional

import requests
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from config import (
    DATABASE_URL,
    DISCOVERY_FIRST_RELEASE_DATE,
    DISCOVERY_SPOTIFY_FOLLOWERS,
    DISCOVERY_SPOTIFY_MONTHLY_LISTENERS,
    DISCOVERY_SWEEP_LIMIT,
    DISCOVERY_SWEEP_MAX_OFFSET,
    INGESTION_TEST_MODE_LIMIT,
    MAX_INSERTS_PER_GENRE,
    TARGET_GENRE_IDS,
    TARGET_GENRES,
)
from db.models import Artist
from ingestion._chartmetric_client import (
    CM_ID_PREFIX,
    cm_get as _cm_get,
    get_chartmetric_token as _get_chartmetric_token,
)

log = logging.getLogger(__name__)

_MAJOR_LABEL_SUBSTRINGS = frozenset({
    "warner", "universal", "sony", "atlantic", "columbia",
    "republic", "interscope", "island", "capitol",
})
_GENRE_TAGS_CHECKED = 5   # only the artist's first (most relevant) tags count


def _is_major_label(record_label: Optional[str]) -> bool:
    if not record_label:
        return False
    return any(s in record_label.lower() for s in _MAJOR_LABEL_SUBSTRINGS)


def compute_genre_match_score(artist_tags: list[str]) -> float:
    """
    Share of the artist's first 5 genre tags that match a TARGET_GENRES entry,
    0.0–1.0. A tag matches if it equals a target or ends with " <target>"
    (e.g. "indie folk" matches "folk"). Comma-separated tags are split first.
    """
    tags = [t.strip().lower() for raw in artist_tags or [] for t in raw.split(",") if t.strip()]
    tags = tags[:_GENRE_TAGS_CHECKED]
    if not tags:
        return 0.0
    targets = [g.lower() for g in TARGET_GENRES]
    matches = sum(any(t == g or t.endswith(" " + g) for g in targets) for t in tags)
    return matches / len(tags)


def check_stage_gate(
    artist_data: dict,
    latest_listeners: int,
    cm_id: Optional[str] = None,
    session: Optional[Session] = None,
    api_calls: Optional[dict] = None,
    token: Optional[str] = None,
) -> str:
    """
    Apply the hard filters to a candidate artist.

    When cm_id, session, api_calls, and token are given, fetches the artist's
    detail (cached as chartmetric:artist:{cm_id}) for a fresh record_label.

    Returns:
        "active"     — passes, insert into the watchlist
        "too_small"  — below DISCOVERY_SPOTIFY_MONTHLY_LISTENERS[0]
        "graduated"  — above DISCOVERY_SPOTIFY_MONTHLY_LISTENERS[1]
        "signed"     — major label
    A listener count of 0 means "unknown" and is never rejected.
    """
    min_listeners, max_listeners = DISCOVERY_SPOTIFY_MONTHLY_LISTENERS
    if latest_listeners:
        if latest_listeners < min_listeners:
            return "too_small"
        if latest_listeners > max_listeners:
            return "graduated"

    detail = artist_data
    if cm_id and session is not None and api_calls is not None and token:
        try:
            data = _cm_get(f"/artist/{cm_id}", {}, session, f"chartmetric:artist:{cm_id}", api_calls, token)
            detail = data.get("obj") or detail
        except (requests.HTTPError, RuntimeError) as exc:
            log.debug("artist detail fetch failed for cm:%s: %s — using seed data", cm_id, exc)

    if _is_major_label(detail.get("record_label")):
        return "signed"
    return "active"


def _extract_artist_fields(obj: dict) -> dict:
    """Normalize a Chartmetric filter/detail response object into our DB fields."""
    cm_id = obj.get("cm_artist") or obj.get("id")
    name = obj.get("name")

    # cm_statistics comes in two shapes depending on the endpoint:
    #   /artist/list/filter → [{"code": "sp_monthly_listeners", "latest": 50562}, ...]
    #   /artist/{id}        → {"sp_monthly_listeners": 50562, ...}
    stats = {}
    raw_stats = obj.get("cm_statistics") or {}
    if isinstance(raw_stats, dict):
        stats = {k: v for k, v in raw_stats.items() if v is not None}
    else:
        for stat in raw_stats:
            if stat.get("code") and stat.get("latest") is not None:
                stats[stat["code"]] = stat["latest"]

    genres = []
    raw_genres = obj.get("genres") or []
    if isinstance(raw_genres, dict):
        # /artist/{id} → {"primary": {...}, "secondary": [...], "sub": [...]}; keep that order
        raw_genres = [raw_genres.get("primary") or {}] + (raw_genres.get("secondary") or []) + (raw_genres.get("sub") or [])
    if isinstance(raw_genres, list):
        for g in raw_genres:
            if isinstance(g, dict):
                gname = g.get("name") or g.get("genre_name") or ""
                if gname:
                    genres.append(gname)
            elif isinstance(g, str):
                genres.append(g)
    elif isinstance(raw_genres, str) and raw_genres:
        genres = [raw_genres]

    listeners = (
        obj.get("sp_monthly_listeners") or stats.get("sp_monthly_listeners")
        or 0
    )

    return {
        "artist_id":            f"{CM_ID_PREFIX}{cm_id}",
        "chartmetric_id":       str(cm_id),
        "name":                 name,
        "genre_tags":           genres,
        "sp_monthly_listeners": int(listeners) if listeners else 0,
        "has_socials":          any(
            float(obj.get(key) or stats.get(key) or 0) > 0
            for key in ("tiktok_followers", "tiktok_track_posts", "ins_engagement_rate")
        ),
    }


def _insert_artist(session: Session, fields: dict, seed_source: str) -> None:
    gms = fields.get("genre_match_score")
    if gms is None:
        gms = compute_genre_match_score(fields["genre_tags"])
    
    row = Artist(
        artist_id=fields["artist_id"],
        name=fields["name"],
        chartmetric_id=fields["chartmetric_id"],
        genre_match_score=gms,
        record_label=fields.get("record_label"),
        ig_handle=fields.get("ig_handle"),
        tiktok_handle=fields.get("tiktok_handle"),
        signed_flag=False,
        status="active",
        seed_source=seed_source,
    )
    row.genre_tags_list = fields["genre_tags"]
    session.add(row)
    session.flush()


# ── Primary discovery ──────────────────────────────────────────────────────────

def seed_from_list_filter(
    session: Session,
    token: str,
    api_calls: dict,
    test_mode: bool = False,
) -> dict:
    """
    Sweep GET /api/artist/list/filter and seed qualifying artists.

    Paginates with offset until empty response or DISCOVERY_SWEEP_MAX_OFFSET.
    Skips chartmetric_id already in DB (idempotent). Applies check_stage_gate()
    to every candidate before insert.

    Returns:
        {seeded, skipped_existing, skipped_gate, api_calls_made}
    """
    seeded = 0
    skipped_existing = 0
    skipped_gate = 0
    failed = 0
    calls_start = api_calls.get("chartMetric", 0)
    first_release_days_ago = (date.today() - datetime.strptime(DISCOVERY_FIRST_RELEASE_DATE, "%m/%d/%Y").date()).days

    for genre_id in TARGET_GENRE_IDS:
        genre_seeded = 0
        offset = 0

        params: dict = {
            "sortColumn":    "weekly_diff.sp_monthly_listeners",
            "sortOrderDesc": "true",
            "limit": DISCOVERY_SWEEP_LIMIT,
            "sp_ml": DISCOVERY_SPOTIFY_MONTHLY_LISTENERS,
            "sp_f": DISCOVERY_SPOTIFY_FOLLOWERS,
            "firstReleaseDaysAgo": first_release_days_ago,
            "tagId": str(genre_id),
        }

        while offset <= DISCOVERY_SWEEP_MAX_OFFSET:
            if test_mode and seeded >= INGESTION_TEST_MODE_LIMIT:
                break
            if genre_seeded >= MAX_INSERTS_PER_GENRE:
                break

            params["offset"] = offset
            cache_key = f"chartmetric:artist:list_filter:genre:{genre_id}:offset:{offset}"

            try:
                data = _cm_get(
                    "/artist/list/filter",
                    params,
                    session,
                    cache_key,
                    api_calls,
                    token,
                )
            except (requests.HTTPError, RuntimeError) as exc:
                log.warning("list/filter failed genre=%s offset=%d: %s", genre_id, offset, exc)
                break

            obj = data.get("obj") or []
            if isinstance(obj, dict):
                obj = obj.get("data") or obj.get("artists") or obj.get("obj") or []
            if not obj:
                log.debug("list/filter: empty response genre=%s offset=%d — stopping", genre_id, offset)
                break

            for raw in obj:
                if test_mode and seeded >= INGESTION_TEST_MODE_LIMIT:
                    break
                if genre_seeded >= MAX_INSERTS_PER_GENRE:
                    break

                fields = _extract_artist_fields(raw)
                if fields["chartmetric_id"] in ("", "None"):
                    continue
                if not fields["has_socials"]:
                    skipped_gate += 1
                    continue

                fields["genre_match_score"] = compute_genre_match_score(fields["genre_tags"])

                existing = session.execute(
                    select(Artist).where(Artist.chartmetric_id == fields["chartmetric_id"])
                ).scalar_one_or_none()
                if existing is not None:
                    skipped_existing += 1
                    continue

                gate = check_stage_gate(
                    raw,
                    fields["sp_monthly_listeners"],
                    cm_id=fields["chartmetric_id"],
                    session=session,
                    api_calls=api_calls,
                    token=token,
                )
                if gate != "active":
                    log.debug(
                        "stage gate %r for %r (listeners=%d)",
                        gate, fields["name"], fields["sp_monthly_listeners"],
                    )
                    skipped_gate += 1
                    continue

                _insert_artist(session, fields, seed_source="list_filter")
                try:
                    session.commit()
                    seeded += 1
                    genre_seeded += 1
                    log.debug("seeded %r (%s)", fields["name"], fields["artist_id"])
                except Exception as exc:
                    session.rollback()
                    failed += 1
                    log.warning(
                        "commit failed for %r (%s): %s",
                        fields["name"], fields["artist_id"], exc,
                    )

            if len(obj) < DISCOVERY_SWEEP_LIMIT:
                break
            offset += DISCOVERY_SWEEP_LIMIT

    calls_made = api_calls.get("chartMetric", 0) - calls_start
    log.info(
        "seed_from_list_filter: seeded=%d skipped_existing=%d skipped_gate=%d failed=%d api_calls=%d",
        seeded, skipped_existing, skipped_gate, failed, calls_made,
    )
    return {
        "seeded":           seeded,
        "skipped_existing": skipped_existing,
        "skipped_gate":     skipped_gate,
        "failed":           failed,
        "api_calls_made":   calls_made,
    }


def run_discovery_sweep(session: Session, test_mode: bool = False) -> dict:
    """Thin wrapper: get token → seed_from_list_filter → return summary."""
    api_calls: dict = {"chartMetric": 0}
    token = _get_chartmetric_token(session, api_calls)
    return seed_from_list_filter(session, token, api_calls, test_mode=test_mode)


# ── Manual single-artist add ───────────────────────────────────────────────────

def seed_from_chartmetric_search(query: str, session: Session) -> Optional[dict]:
    """
    Add a single artist by name or Chartmetric ID.

    Searches Chartmetric, applies stage gate, inserts with seed_source='manual'.
    Returns {artist_id, name, chartmetric_id, status, already_existed} or None
    if the artist cannot be resolved.
    """
    api_calls: dict = {"chartMetric": 0}
    token = _get_chartmetric_token(session, api_calls)

    raw_query = str(query).strip()
    cm_id: Optional[int] = None

    # If numeric, treat as direct Chartmetric ID
    if raw_query.isdigit():
        cm_id = int(raw_query)
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", raw_query.lower()).strip("-")
        cache_key = f"chartmetric:artist:search:{slug}"
        try:
            data = _cm_get(
                "/search",
                {"q": raw_query, "type": "artists"},
                session,
                cache_key,
                api_calls,
                token,
            )
        except (requests.HTTPError, RuntimeError) as exc:
            log.warning("search failed for %r: %s", raw_query, exc)
            return None
        results = (data.get("obj") or {}).get("artists") or []
        if not results:
            log.info("seed_from_chartmetric_search: no results for %r", raw_query)
            return None
        cm_id = int(results[0]["id"])

    artist_id = f"{CM_ID_PREFIX}{cm_id}"

    existing = session.get(Artist, artist_id)
    if existing is not None:
        log.info("seed_from_chartmetric_search: %r already in DB", existing.name)
        return {
            "artist_id":      existing.artist_id,
            "name":           existing.name,
            "chartmetric_id": existing.chartmetric_id,
            "status":         existing.status,
            "already_existed": True,
        }

    # Fetch full artist detail
    cache_key = f"chartmetric:artist:{cm_id}"
    try:
        data = _cm_get(
            f"/artist/{cm_id}",
            {},
            session,
            cache_key,
            api_calls,
            token,
        )
    except (requests.HTTPError, RuntimeError) as exc:
        log.warning("artist detail failed for cm:%d: %s", cm_id, exc)
        return None

    detail = data.get("obj") or {}
    if not detail:
        return None

    fields = _extract_artist_fields({**detail, "id": cm_id})
    listeners = fields["sp_monthly_listeners"]

    gate = check_stage_gate(detail, listeners)
    # A hand-picked artist below the listener floor is still watched ("active").
    status = gate if gate in ("signed", "graduated") else "active"
    signed = status == "signed"

    _insert_artist(session, fields, seed_source="manual")
    if status != "active":
        artist = session.get(Artist, artist_id)
        if artist:
            artist.status = status
            artist.signed_flag = signed
    session.commit()

    log.info(
        "seed_from_chartmetric_search: added %r (cm:%d) status=%s",
        fields["name"], cm_id, status,
    )
    return {
        "artist_id":      artist_id,
        "name":           fields["name"],
        "chartmetric_id": str(cm_id),
        "status":         status,
        "already_existed": False,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Seed artist DB via Chartmetric list/filter discovery sweep."
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help=f"Cap at {INGESTION_TEST_MODE_LIMIT} artists (minimizes API calls during dev).",
    )
    parser.add_argument(
        "--add", metavar="NAME_OR_ID",
        help="Add one artist by name (or Chartmetric ID) instead of running the sweep.",
    )
    args = parser.parse_args()

    engine = create_engine(DATABASE_URL)
    if args.add:
        with Session(engine) as session:
            added = seed_from_chartmetric_search(args.add, session)
        print(f"\nNo Chartmetric artist found for {args.add!r}." if added is None else
              f"\n{added['name']} ({added['artist_id']}): status={added['status']}"
              f"{' (already in DB)' if added['already_existed'] else ''}")
        sys.exit(0)

    with Session(engine) as session:
        result = run_discovery_sweep(session, test_mode=args.test_mode)

    print(
        f"\nDone. seeded={result['seeded']} "
        f"skipped_existing={result['skipped_existing']} "
        f"skipped_gate={result['skipped_gate']} "
        f"api_calls={result['api_calls_made']}"
    )
