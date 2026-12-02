"""
ingestion/chartmetric_pull.py

Weekly Chartmetric data for all active artists.

A weekly_metrics row holds the values of the last available day of that
Monday–Sunday week (UTC). Only completed weeks are written. There is one code
path: backfill_artist_history(). The weekly pull is a backfill of the last
WEEKLY_PULL_WEEKS completed weeks, and a dry run is a backfill whose API calls
are only counted and whose changes are rolled back.

Chartmetric endpoints used:
  POST /api/token                                   → bearer token (shared cache)
  GET  /api/artist/{id}/stat/spotify                → sp_monthly_listeners, sp_followers, sp_popularity
  GET  /api/artist/{id}/social-audience-stats       → tiktok + instagram stats (42-day windows)
  GET  /api/artist/{id}/spotify/current/playlists   → editorial placements still live
  GET  /api/artist/{id}/spotify/past/playlists      → editorial placements already removed
  GET  /api/artist/{id}/albums                      → release_flag

Usage:
  python -m ingestion.chartmetric_pull                            # weekly pull, all active artists
  python -m ingestion.chartmetric_pull --test-mode               # 5 artists, smoke test
  python -m ingestion.chartmetric_pull --backfill-since 2025-01-06
  python -m ingestion.chartmetric_pull --backfill-since 2025-01-06 --update-existing --dry-run
      # prints the estimated API cost, makes zero API calls
"""

import argparse
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import requests
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from config import (
    DATABASE_URL,
    DISCOVERY_SPOTIFY_MONTHLY_LISTENERS,
    EDITORIAL_FLAG_MODE,
    EDITORIAL_FLAG_WEEKS_AFTER,
    EDITORIAL_MIN_FOLLOWERS,
    EDITORIAL_WATCH_PLAYLISTS,
    HISTORICAL_CACHE_TTL_DAYS,
    INGESTION_TEST_MODE_LIMIT,
    RELEASE_FLAG_WEEKS_AFTER,
    RELEASE_PRIMARY_ARTIST_ONLY,
    STALE_WEEKS,
    WEEKLY_PULL_WEEKS,
)
from db.models import ApiResponseCache, Artist, WeeklyMetrics
from ingestion._chartmetric_client import (
    DRY_RUN_TOKEN,
    TOKEN_CACHE_KEY,
    build_cache_key as _build_cache_key,
    cache_get as _cache_get,
    cm_get as _cm_get,
    get_chartmetric_token as _get_chartmetric_token,
    parse_cm_id as _parse_cm_id,
)

log = logging.getLogger(__name__)

_HISTORICAL_AFTER_DAYS = 14   # a window ending earlier than this is "settled" history
_PAGE_LIMIT = 100             # rows per page for playlist / album endpoints
_MAX_PAGES = 50               # safety stop if an endpoint ignores `offset`

# weekly_metrics column → field in the Chartmetric response
_SP_FIELDS = {"sp_monthly_listeners": "listeners", "sp_followers": "followers", "sp_popularity": "popularity"}
_SOCIAL_FIELDS = {
    "tiktok": {
        "tt_followers": "followers",
        "tt_avg_views_per_post": "avg_views_per_post",
        "tt_avg_likes_per_post": "avg_likes_per_post",
    },
    "instagram": {
        "ig_followers": "followers",
        "ig_engagement_rate": "engagement_rate",
        "ig_avg_views_per_post": "avg_views_per_post",
        "ig_avg_likes_per_post": "avg_likes_per_post",
    },
}
_SP_COLS = tuple(_SP_FIELDS)
_SOCIAL_COLS = tuple(col for fields in _SOCIAL_FIELDS.values() for col in fields)


def _today() -> date:
    """Today in UTC, the scheduler's and Chartmetric's timezone."""
    return datetime.now(timezone.utc).date()


def _monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _parse_day(raw) -> Optional[date]:
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        return None


# ── Paged playlist / album requests ─────────────────────────────────────────────

def _paged_request(cm_id: int, kind: str, offset: int) -> tuple[str, dict, str]:
    """
    Return (path, params, cache_prefix) for one page of a paged endpoint.

    kind: "current" / "past" (Spotify editorial playlists) or "albums".
    These endpoints have no date filter, so the cache prefix includes today's
    date: re-runs on the same day are free and the
    next day gets fresh data.
    """
    today = _today().isoformat()
    if kind == "albums":
        return (
            f"/artist/{cm_id}/albums",
            {"limit": _PAGE_LIMIT, "offset": offset},
            f"chartmetric:artist:{cm_id}:albums:asof:{today}",
        )
    return (
        f"/artist/{cm_id}/spotify/{kind}/playlists",
        {"editorial": True, "limit": _PAGE_LIMIT, "offset": offset},
        f"chartmetric:artist:{cm_id}:playlists:spotify:{kind}:asof:{today}",
    )


def _page_items(data: dict) -> list:
    items = data.get("obj") or []
    if isinstance(items, dict):
        items = items.get("playlists") or items.get("albums") or list(items.values())
    return [i for i in items if isinstance(i, dict)]


def _fetch_paged(
    cm_id: int, kind: str, session: Session, api_calls: dict, token: str
) -> list:
    """
    Fetch every page of a paged endpoint (limit=100, offset=0,100,...) and
    return all rows. Stops when a page has fewer than 100 rows. Raises on API
    errors so the caller can decide what a failure means.
    """
    rows: list = []
    offset = 0
    prev_first = None
    for _ in range(_MAX_PAGES):
        path, params, prefix = _paged_request(cm_id, kind, offset)
        page = _page_items(_cm_get(path, params, session, prefix, api_calls, token))
        if page and page[0] == prev_first:
            log.warning("cm:%d %s: offset ignored by API (same page twice) — stopping", cm_id, kind)
            break
        rows.extend(page)
        if len(page) < _PAGE_LIMIT:
            break
        prev_first = page[0] if page else None
        offset += _PAGE_LIMIT
    return rows


# ── Editorial + release flag rules ─────────────────────────────────────────────

def _editorial_weeks(entries: list, until: date) -> dict:
    """
    Turn playlist entries into the set of weeks that get editorial_flag=True.

    An entry counts if its playlist has >= EDITORIAL_MIN_FOLLOWERS followers OR
    its name contains one of EDITORIAL_WATCH_PLAYLISTS. For a counted entry:
      - EDITORIAL_FLAG_MODE="on_playlist": flag from the week it was added
        through the week it was removed + EDITORIAL_FLAG_WEEKS_AFTER (or
        through `until` if it has no removed_at, i.e. it's still on).
      - EDITORIAL_FLAG_MODE="added_week": flag only the week it was added.
    Weeks are Mondays; nothing after `until`'s week is flagged.

    Pop Rising is checked on EVERY entry, before the size/watch-list filter.

    Returns {"weeks": set[date], "pop_rising": bool, "first_date": earliest added_at or None}.
    """
    until_week = _monday(until)
    weeks: set = set()
    pop_rising = False
    first_date = None
    for entry in entries:
        pl = entry.get("playlist") if isinstance(entry.get("playlist"), dict) else entry
        name = str(pl.get("name") or "").lower()
        if "pop rising" in name:
            pop_rising = True
        added = _parse_day(pl.get("added_at"))
        if added and (first_date is None or added < first_date):
            first_date = added
        if pl.get("editorial") is False:
            continue
        followers = pl.get("followers") or 0
        watched = any(w in name for w in EDITORIAL_WATCH_PLAYLISTS)
        if followers < EDITORIAL_MIN_FOLLOWERS and not watched:
            continue
        if added is None:
            continue
        start = _monday(added)
        if EDITORIAL_FLAG_MODE == "added_week":
            end = start
        else:
            removed = _parse_day(pl.get("removed_at"))
            end = (_monday(removed) + timedelta(weeks=EDITORIAL_FLAG_WEEKS_AFTER)
                   if removed else until_week)
        end = min(end, until_week)
        w = start
        while w <= end:
            weeks.add(w)
            w += timedelta(weeks=1)
    return {"weeks": weeks, "pop_rising": pop_rising, "first_date": first_date}


def _release_weeks(items: list, cm_id: int) -> set:
    """
    Turn /albums rows into the set of weeks that get release_flag=True.

    Skips rows with no release_date. If RELEASE_PRIMARY_ARTIST_ONLY, skips rows
    whose first listed artist isn't this artist (features on other people's
    releases). Flags the release week plus RELEASE_FLAG_WEEKS_AFTER weeks.
    """
    weeks: set = set()
    for album in items:
        rd = _parse_day(album.get("release_date"))
        if rd is None:
            continue
        if RELEASE_PRIMARY_ARTIST_ONLY:
            artists = album.get("artists") or []
            first = artists[0] if artists and isinstance(artists[0], dict) else {}
            if str(first.get("cm_artist")) != str(cm_id):
                continue
        start = _monday(rd)
        for i in range(RELEASE_FLAG_WEEKS_AFTER + 1):
            weeks.add(start + timedelta(weeks=i))
    return weeks


# ── Weekly series ──────────────────────────────────────────────────────────────

def _entries_by_week(series_list: list, value_key: str) -> dict:
    """
    Map each ISO-week Monday to the latest non-interpolated value in that week.
    series_list: list of dicts with 'timestp', optional 'is_interpolated', and value_key.
    Returns {date: numeric_value}.
    """
    week_map: dict = {}  # week_monday -> (entry_date, value)
    for entry in series_list:
        if entry.get("is_interpolated"):
            continue
        val = entry.get(value_key)
        if val is None:
            continue
        entry_date = _parse_day(entry.get("timestp"))
        if entry_date is None:
            continue
        week_monday = _monday(entry_date)
        if week_monday not in week_map or entry_date > week_map[week_monday][0]:
            week_map[week_monday] = (entry_date, val)
    return {w: v for w, (_, v) in week_map.items()}


def _add_weekly(result: dict, column: str, entries: list, value_key: str) -> None:
    """Add one column to {week_monday: {column: value}}."""
    for week, value in _entries_by_week(entries, value_key).items():
        result.setdefault(week, {})[column] = float(value) if column == "ig_engagement_rate" else int(value)


def _fetch_spotify_series(
    cm_id: int, session: Session, api_calls: dict, token: str, since: str, until: str
) -> dict:
    """Return {week_monday: {sp_monthly_listeners, sp_followers, sp_popularity}} for the window."""
    try:
        data = _cm_get(
            f"/artist/{cm_id}/stat/spotify",
            {"since": since, "until": until},
            session, f"chartmetric:artist:{cm_id}:stat:spotify:{since}", api_calls, token,
        )
    except (requests.HTTPError, RuntimeError) as exc:
        log.warning("cm:%d spotify series failed: %s", cm_id, exc)
        return {}

    obj = data.get("obj") or {}
    result: dict = {}
    for column, field in _SP_FIELDS.items():
        _add_weekly(result, column, obj.get(field) or [], "value")
    return result


def _social_windows(
    cm_id: int, domain: str, since: str, until: str, days: int = 42,
) -> list[tuple[str, dict, str, Optional[int]]]:
    """
    Split since..until into 42-day windows and return one request per window:
    (path, params, cache_prefix, ttl_seconds).

    A window that ended more than
    14 days ago is settled history, so it's cached for HISTORICAL_CACHE_TTL_DAYS
    (an empty answer included — re-runs of the same gap cost nothing). Newer
    windows use the normal 7-day TTL.
    """
    out = []
    historical_before = _today() - timedelta(days=_HISTORICAL_AFTER_DAYS)
    start = date.fromisoformat(since)
    end = date.fromisoformat(until)
    while start <= end:
        stop = min(start + timedelta(days=days - 1), end)
        ttl = HISTORICAL_CACHE_TTL_DAYS * 86400 if stop < historical_before else None
        out.append((
            f"/artist/{cm_id}/social-audience-stats",
            {"domain": domain, "audienceType": "followers", "statsType": "stat",
             "since": start.isoformat(), "until": stop.isoformat()},
            f"chartmetric:artist:{cm_id}:stat:{domain}:{start}:{stop}",
            ttl,
        ))
        start = stop + timedelta(days=1)
    return out


def _days(start: str, stop: str) -> list[date]:
    first = date.fromisoformat(start)
    return [first + timedelta(days=i) for i in range((date.fromisoformat(stop) - first).days + 1)]


def _covering_cached_window(
    session: Session, path: str, params: dict, prefix: str
) -> Optional[dict]:
    """
    If cached windows for this artist + platform together contain every day we
    want, return their combined rows (no API call); otherwise None.

    Why: gaps change between runs, so their 42-day windows start and end on
    different days than the ones already cached. Extra days are harmless:
    the backfill only fills empty values.
    """
    base = prefix.rsplit(":", 2)[0] + ":"   # chartmetric:artist:{id}:stat:{domain}:
    missing = set(_days(params["since"], params["until"]))
    rows: list = []
    keys = session.execute(
        select(ApiResponseCache.cache_key).where(ApiResponseCache.cache_key.like(base + "%"))
    ).scalars().all()
    for key in sorted(keys):
        start, _, stop = key[len(base):].split("|", 1)[0].partition(":")
        if key != _build_cache_key(
            f"{base}{start}:{stop}", path, {**params, "since": start, "until": stop}
        ):
            continue  # old key format or a different request
        covered = missing.intersection(_days(start, stop))
        data = _cache_get(session, key) if covered else None
        if data is not None:
            missing -= covered
            rows.extend(data.get("obj") or [])
    return None if missing else {"obj": rows}


def _social_chunks(
    cm_id: int, domain: str, since: str, until: str,
    session: Session, api_calls: dict, token: str, days: int = 42,
) -> list:
    """
    Fetch daily social stats for one platform ("tiktok" or "instagram"),
    asking Chartmetric for one 42-day window at a time.

    Why: the social-audience-stats endpoint returns at most 50 daily rows per
    call. Asking for a long range in one call silently drops the older days.
    Windows of 42 days always fit under that cap.

    A window is free if cached windows already cover its days
    (_covering_cached_window). Windows that ended more than 14 days ago are
    cached for HISTORICAL_CACHE_TTL_DAYS, so asking for old history again is free.

    Returns all the daily rows from every window combined into one list.
    """
    rows: list = []
    for path, params, prefix, ttl in _social_windows(cm_id, domain, since, until, days):
        data = _covering_cached_window(session, path, params, prefix)
        cached = data is not None
        if not cached:
            data = _cm_get(path, params, session, prefix, api_calls, token, ttl_seconds=ttl)
        chunk = data.get("obj") or []
        if not cached and len(chunk) >= 50:
            log.warning(
                "cm:%d %s window %s..%s returned %d rows — may be cut off, lower `days`",
                cm_id, domain, params["since"], params["until"], len(chunk),
            )
        rows.extend(chunk)
    return rows


def _fetch_social_series(
    cm_id: int, session: Session, api_calls: dict, token: str, since: str, until: str
) -> dict:
    """Return {week_monday: {tt_*, ig_*}} for the weeks inside since..until."""
    result: dict = {}
    for domain, fields in _SOCIAL_FIELDS.items():
        try:
            rows = _social_chunks(cm_id, domain, since, until, session, api_calls, token)
        except (requests.HTTPError, RuntimeError) as exc:
            log.warning("cm:%d %s series failed: %s", cm_id, domain, exc)
            continue
        # cached windows can hold extra days; a partly covered week must not count
        rows = [r for r in rows if since <= str(r.get("timestp"))[:10] <= until]
        for column, field in fields.items():
            _add_weekly(result, column, rows, field)
    return result


def _fetch_editorial_series(
    cm_id: int, until: date, session: Session, api_calls: dict, token: str
) -> Optional[dict]:
    """
    Every current and past editorial placement: _editorial_weeks() plus
    "count", the number of editorial playlists the artist is on right now.
    Returns None if either request failed, so existing values are left alone.
    """
    entries: dict = {}
    for kind in ("past", "current"):
        try:
            entries[kind] = _fetch_paged(cm_id, kind, session, api_calls, token)
        except (requests.HTTPError, RuntimeError) as exc:
            log.error("cm:%d %s playlists FAILED — editorial flags not updated: %s", cm_id, kind, exc)
            return None
    return {**_editorial_weeks(entries["past"] + entries["current"], until), "count": len(entries["current"])}


def _fetch_release_series(
    cm_id: int, session: Session, api_calls: dict, token: str
) -> Optional[set]:
    """
    Weeks that get release_flag=True, from every page of /albums. Returns None
    if the request failed, so existing flags are left alone.
    """
    try:
        items = _fetch_paged(cm_id, "albums", session, api_calls, token)
    except (requests.HTTPError, RuntimeError) as exc:
        log.error("cm:%d albums FAILED — release flags not updated: %s", cm_id, exc)
        return None
    return _release_weeks(items, cm_id)


# ── Backfill ───────────────────────────────────────────────────────────────────

def _missing_ranges(
    expected_weeks: list[date], rows_by_week: dict, cols: tuple, check_columns: bool
) -> list[tuple[date, date]]:
    """
    Find the stretches of consecutive weeks we still need data for.

    A week is "missing" if it has no row at all, or (when check_columns is True)
    its row exists but every column in `cols` is empty, or it has Instagram
    followers without likes (rows saved before likes were stored).

    Example: if weeks Jan 6–Mar 31 and Jun 2–Nov 24 are missing, returns
    [(Jan 6, Mar 31), (Jun 2, Nov 24)]. Uses only the database — no API calls.
    """
    ranges: list[tuple[date, date]] = []
    run_start: Optional[date] = None
    prev: Optional[date] = None
    for w in expected_weeks:
        row = rows_by_week.get(w)
        missing = row is None or (
            check_columns and (
                all(getattr(row, c) is None for c in cols)
                or (cols == _SOCIAL_COLS and row.ig_followers is not None
                    and row.ig_avg_likes_per_post is None)
            )
        )
        if missing and run_start is None:
            run_start = w
        if not missing and run_start is not None:
            ranges.append((run_start, prev))
            run_start = None
        prev = w
    if run_start is not None:
        ranges.append((run_start, prev))
    return ranges


def _expected_weeks(since: date, until: date) -> list[date]:
    """Every Monday from since's week up to until."""
    weeks: list[date] = []
    w = _monday(since)
    while w <= until:
        weeks.append(w)
        w += timedelta(weeks=1)
    return weeks


def _load_rows(session: Session, artist_id: str, week_start: date, until: date) -> dict:
    """{week_date: WeeklyMetrics} for one artist in the window (database only)."""
    return {
        r.week_date: r
        for r in session.execute(
            select(WeeklyMetrics).where(
                WeeklyMetrics.artist_id == artist_id,
                WeeklyMetrics.week_date >= week_start,
                WeeklyMetrics.week_date <= until,
            )
        ).scalars()
    }


def backfill_artist_history(
    artist_ids: list[str],
    since: date,
    until: Optional[date] = None,
    session: Optional[Session] = None,
    test_mode: bool = False,
    update_existing: bool = False,
    dry_run: bool = False,
) -> dict:
    """
    Fill in weekly_metrics for every completed week from `since` to `until`.

    Only asks Chartmetric for date ranges we don't already have:
      - Default: weeks that have no row at all.
      - update_existing=True: ALSO weeks whose row exists but whose Spotify or
        social columns are all empty. Empty columns get filled in (a column that
        already has a value is never overwritten), and the editorial/release
        flags are recalculated for every week in the window.

    Also updates the artist's editorial_playlist_count and editorial_first_date,
    and marks Pop Rising artists as signed. If a playlist or album request
    fails, the existing values are left as they are.

    dry_run=True makes no API calls: uncached requests are counted and answered
    with an empty response, and everything is rolled back at the end. Playlist
    and album lists of 100+ rows need more pages than it can know about.

    Returns {rows_inserted, rows_updated, rows_skipped, api_calls_made, duration_seconds}.
    """
    # The last Sunday that is both complete and not after `until`
    last_day = _monday(_today()) - timedelta(days=1)
    if until is not None:
        last_day = min(last_day, until)
    until = _monday(last_day + timedelta(days=1)) - timedelta(days=1)

    if test_mode:
        artist_ids = artist_ids[:INGESTION_TEST_MODE_LIMIT]
        log.info("backfill_artist_history: test_mode — %d artists", len(artist_ids))

    own_session = session is None
    if own_session:
        session = Session(create_engine(DATABASE_URL))
    save = session.flush if dry_run else session.commit

    api_calls: dict = {"chartMetric": 0}
    start_time = datetime.now(timezone.utc)
    rows_inserted = rows_updated = rows_skipped = 0
    expected_weeks = _expected_weeks(since, until)

    try:
        if dry_run:
            token = DRY_RUN_TOKEN
            api_calls["chartMetric"] += _cache_get(session, TOKEN_CACHE_KEY) is None
        else:
            token = _get_chartmetric_token(session, api_calls)

        for artist_id in artist_ids:
            cm_id = _parse_cm_id(artist_id)
            if cm_id is None:
                log.debug("skip non-chartmetric artist: %s", artist_id)
                continue
            calls_before = api_calls["chartMetric"]

            # ── 1. Work out which date ranges are missing (database only) ───────
            rows_by_week = _load_rows(session, artist_id, _monday(since), until)
            sp_gaps = _missing_ranges(expected_weeks, rows_by_week, _SP_COLS, update_existing)
            social_gaps = _missing_ranges(expected_weeks, rows_by_week, _SOCIAL_COLS, update_existing)

            if not sp_gaps and not social_gaps and not update_existing:
                log.debug("no missing weeks for %s — skip", artist_id)
                rows_skipped += len(rows_by_week)
                continue

            # ── 2. Ask Chartmetric only for the missing ranges ──────────────────
            sp_series: dict = {}
            if sp_gaps:
                # The Spotify endpoint has no row cap, so one call starting at
                # the earliest gap covers every Spotify gap for this artist.
                sp_series = _fetch_spotify_series(
                    cm_id, session, api_calls, token,
                    sp_gaps[0][0].isoformat(), until.isoformat(),
                )

            social_series: dict = {}
            for gap_start, gap_end in social_gaps:
                social_series.update(_fetch_social_series(
                    cm_id, session, api_calls, token,
                    gap_start.isoformat(), (gap_end + timedelta(days=6)).isoformat(),
                ))

            # These endpoints have no date filter: their pages return the
            # artist's whole history, so there is nothing to narrow.
            ed = _fetch_editorial_series(cm_id, until, session, api_calls, token)
            release_weeks = _fetch_release_series(cm_id, session, api_calls, token)

            # ── 3. Artist fields ────────────────────────────────────────────────
            artist = session.get(Artist, artist_id)
            if ed is not None:
                if ed["pop_rising"]:
                    artist.signed_flag = True
                    artist.status = "signed"
                    log.warning("Pop Rising detected for %s (%s) — marking signed, skipping",
                                artist.name, artist_id)
                    save()
                    continue
                artist.editorial_playlist_count = ed["count"]
                first = ed["first_date"]
                if first and (artist.editorial_first_date is None or first < artist.editorial_first_date):
                    artist.editorial_first_date = first

            # ── 4. Weeks: insert new ones, fill empty columns in existing ones ──
            artist_inserted = artist_updated = 0
            for week_date in expected_weeks:
                values = {**sp_series.get(week_date, {}), **social_series.get(week_date, {})}
                flags = {}   # a failed request leaves the existing flag alone
                if ed is not None:
                    flags["editorial_flag"] = week_date in ed["weeks"]
                if release_weeks is not None:
                    flags["release_flag"] = week_date in release_weeks
                row = rows_by_week.get(week_date)

                if row is None:
                    if values:   # otherwise Chartmetric has nothing for this week
                        session.add(WeeklyMetrics(artist_id=artist_id, week_date=week_date, **values, **flags))
                        artist_inserted += 1
                elif update_existing:
                    new = {c: v for c, v in values.items() if getattr(row, c) is None}
                    new |= {c: v for c, v in flags.items() if getattr(row, c) != v}
                    for column, value in new.items():
                        setattr(row, column, value)
                    artist_updated += bool(new)
                else:
                    rows_skipped += 1

            save()
            rows_inserted += artist_inserted
            rows_updated += artist_updated
            log.info(
                "%s: %d API calls, %d spotify gaps, %d social gaps, %d inserted, %d updated",
                artist.name, api_calls["chartMetric"] - calls_before,
                len(sp_gaps), len(social_gaps), artist_inserted, artist_updated,
            )

    except Exception:
        session.rollback()
        raise
    finally:
        if dry_run:
            session.rollback()
        if own_session:
            session.close()

    return {
        "rows_inserted":    rows_inserted,
        "rows_updated":     rows_updated,
        "rows_skipped":     rows_skipped,
        "api_calls_made":   api_calls["chartMetric"],
        "duration_seconds": round((datetime.now(timezone.utc) - start_time).total_seconds(), 2),
    }


# ── Weekly pull ────────────────────────────────────────────────────────────────

def recheck_watchlist(session: Session) -> dict:
    """
    Weekly stage gate: take active, unpinned artists off the watchlist when they
    no longer fit. Uses only the database (no API calls).

      graduated — latest monthly listeners above DISCOVERY_SPOTIFY_MONTHLY_LISTENERS[1]
      stale     — listeners no higher than STALE_WEEKS weeks ago, and no release since

    Returns {"graduated": n, "stale": n}.
    """
    max_listeners = DISCOVERY_SPOTIFY_MONTHLY_LISTENERS[1]
    counts = {"graduated": 0, "stale": 0}

    artists = session.execute(
        select(Artist).where(Artist.status == "active", Artist.pinned.is_(False))
    ).scalars().all()

    for artist in artists:
        # Newest first: rows[0] is this week, rows[STALE_WEEKS] is STALE_WEEKS weeks earlier
        rows = session.execute(
            select(WeeklyMetrics)
            .where(
                WeeklyMetrics.artist_id == artist.artist_id,
                WeeklyMetrics.sp_monthly_listeners.is_not(None),
            )
            .order_by(WeeklyMetrics.week_date.desc())
            .limit(STALE_WEEKS + 1)
        ).scalars().all()
        if not rows:
            continue

        latest = rows[0].sp_monthly_listeners
        if latest > max_listeners:
            new_status = "graduated"
        elif (
            len(rows) > STALE_WEEKS
            and latest <= rows[STALE_WEEKS].sp_monthly_listeners
            and not any(r.release_flag for r in rows[:STALE_WEEKS])
        ):
            new_status = "stale"
        else:
            continue

        artist.status = new_status
        counts[new_status] += 1
        log.info("watchlist: %s (%s) -> %s (listeners=%d)", artist.name, artist.artist_id, new_status, latest)

    session.commit()
    return counts


def _active_ids(session: Session) -> list[str]:
    return list(session.scalars(select(Artist.artist_id).where(Artist.status == "active")))


def run_ingestion_pipeline(
    session: Optional[Session] = None,
    test_mode: bool = False
) -> dict:
    """
    Weekly: backfill the last WEEKLY_PULL_WEEKS completed weeks for all active
    artists, then recheck_watchlist() to drop artists who graduated or went stale.

    Returns {artists_updated, errors, duration_seconds, api_calls_made, watchlist};
    artists_updated counts the rows written.
    """
    own_session = session is None
    if own_session:
        session = Session(create_engine(DATABASE_URL))
    try:
        result = backfill_artist_history(
            _active_ids(session),
            since=_monday(_today()) - timedelta(weeks=WEEKLY_PULL_WEEKS),
            session=session,
            test_mode=test_mode,
            update_existing=True,
        )
        watchlist = recheck_watchlist(session)
    finally:
        if own_session:
            session.close()

    return {
        "artists_updated":  result["rows_inserted"] + result["rows_updated"],
        "errors":           0,
        "duration_seconds": result["duration_seconds"],
        "api_calls_made":   result["api_calls_made"],
        "watchlist":        watchlist,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Run weekly Chartmetric ingestion for all active artists."
    )
    parser.add_argument("--test-mode", action="store_true",
                        help="Limit to 5 artists (minimizes API calls).")
    parser.add_argument(
        "--backfill-since",
        type=lambda s: date.fromisoformat(s),
        metavar="YYYY-MM-DD",
        help="Backfill history for all active artists since this date.",
    )
    parser.add_argument(
        "--update-existing", action="store_true",
        help="With --backfill-since: also fill empty columns in existing rows "
             "and recalculate editorial/release flags.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="With --backfill-since: print the estimated API cost and exit. "
             "Makes zero API calls.",
    )
    args = parser.parse_args()

    if args.dry_run and not args.backfill_since:
        parser.error("--dry-run needs --backfill-since")

    if args.backfill_since:
        with Session(create_engine(DATABASE_URL)) as db:
            active_ids = _active_ids(db)
        result = backfill_artist_history(
            active_ids,
            since=args.backfill_since,
            test_mode=args.test_mode,
            update_existing=args.update_existing,
            dry_run=args.dry_run,
        )
        print(
            f"\n{'Dry run (nothing saved, calls are an estimate)' if args.dry_run else 'Backfill done'}. {result['rows_inserted']} rows inserted, "
            f"{result['rows_updated']} updated, "
            f"{result['rows_skipped']} skipped, "
            f"{result['api_calls_made']} API calls, "
            f"{result['duration_seconds']}s elapsed."
        )
    else:
        result = run_ingestion_pipeline(test_mode=args.test_mode)
        print(
            f"\nDone. {result['artists_updated']} rows written, "
            f"{result['errors']} errors, "
            f"{result['api_calls_made']} API calls, "
            f"{result['duration_seconds']}s elapsed. "
            f"Removed from watchlist: {result['watchlist']['graduated']} graduated, "
            f"{result['watchlist']['stale']} stale."
        )
