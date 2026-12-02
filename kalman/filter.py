"""
Kalman filters for one artist's social growth and Spotify listeners (log space).

Social:   one [level, growth] filter per signal in SOCIAL_SIGNALS. Their growth
          estimates are averaged, each weighted by how certain it is → G.
          Signals without a reading for SOCIAL_STALE_WEEKS are left out.
Listener: [L, V, beta]. Each week's listener growth is V + beta × G (G from
          SOCIAL_LAG_WEEKS ago); V then fades to LISTENER_PHI × V. So beta = the extra % listeners that
          week per 1% social growth (experimental). Launch jumps move the level L without
          being mistaken for growth.

Both step through every Monday; a missing reading means predict only.

Usage:
  python -m kalman.filter --backfill   # replay full history (after changing settings or old data)
  python -m kalman.filter --update     # weekly: only weeks not done yet
  python -m kalman.filter --tune       # print the settings in config.py (takes several minutes)
"""

import argparse
import json
import logging
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Iterator, Optional

import numpy as np
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import KalmanFilter
from scipy.optimize import minimize
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session

from config import (
    DATABASE_URL,
    FLAG_R_MULTIPLIER,
    JUMP_PROB,
    JUMP_SD,
    LISTENER_P0,
    LISTENER_PHI,
    LISTENER_Q,
    LISTENER_Q_BETA,
    LISTENER_R,
    SOCIAL_LAG_WEEKS,
    SOCIAL_NOISE,
    SOCIAL_P0,
    SOCIAL_SIGNALS,
    SOCIAL_STALE_WEEKS,
    TEST_SHARE,
    TRAIN_SHARE,
    TUNE_SKIP_WEEKS,
)
from db.models import Artist, KalmanState, WeeklyMetrics

log = logging.getLogger(__name__)

_WEEK = timedelta(weeks=1)
_F_SOCIAL = np.array([[1.0, 1.0], [0.0, 1.0]])


@dataclass(frozen=True)
class KalmanParams:
    """Filter settings; defaults come from config.py."""
    social_noise: dict = field(default_factory=lambda: SOCIAL_NOISE)   # group → (q, R)
    q: float = LISTENER_Q
    r: float = LISTENER_R
    phi: float = LISTENER_PHI
    q_beta: float = LISTENER_Q_BETA
    flag_r_multiplier: float = FLAG_R_MULTIPLIER
    lag: int = SOCIAL_LAG_WEEKS


# ── Filter steps ──────────────────────────────────────────────────────────────

def _new_filter(x: list, P: np.ndarray, Q: np.ndarray) -> KalmanFilter:
    """A filter that observes only the first element of its state."""
    kf = KalmanFilter(dim_x=len(x), dim_z=1)
    kf.x = np.array(x, dtype=float).reshape(-1, 1)
    kf.P = np.array(P, dtype=float)
    kf.Q = Q
    kf.H = np.eye(1, len(x))
    return kf


def _social_filter(x: list, P: np.ndarray, noise: tuple) -> KalmanFilter:
    q, r = noise
    kf = _new_filter(x, P, Q_discrete_white_noise(2, 1.0, q))
    kf.F, kf.R = _F_SOCIAL, np.array([[r]])
    return kf


class DampedGrowth:
    """Listener model [L, V, beta]: growth V fades to phi × V each week."""

    @staticmethod
    def filter(x: list, P: np.ndarray, params: KalmanParams) -> KalmanFilter:
        Q = np.zeros((3, 3))
        Q[:2, :2] = Q_discrete_white_noise(2, 1.0, params.q)
        Q[2, 2] = params.q_beta
        return _new_filter(x, P, Q)

    @classmethod
    def start(cls, level: float, params: KalmanParams) -> KalmanFilter:
        return cls.filter([level, 0.0, 0.0], np.diag(LISTENER_P0), params)

    @staticmethod
    def transition(u: float, params: KalmanParams) -> np.ndarray:
        """F for one week; u is the lagged social growth."""
        return np.array([[1, 1,          u],
                         [0, params.phi, 0],
                         [0, 0,          1]])


def _log_density(y: float, variance: float) -> float:
    """Log of the normal density with mean 0."""
    return -0.5 * (np.log(2 * np.pi * variance) + y * y / variance)


def _step(kf: KalmanFilter, value: Optional[float]) -> Optional[float]:
    """Predict, then update if there is a reading. Returns its log-likelihood or None."""
    kf.predict()
    if not value:   # missing, or 0 (no logarithm)
        return None
    kf.update(np.log(value))
    return _log_density(kf.y.item(), kf.S.item())


def _step_listeners(kf: KalmanFilter, row, u: float, params: KalmanParams,
                    model=DampedGrowth) -> Optional[tuple]:
    """One listener week; u is the lagged social growth. Returns (y, z, log-likelihood) or None."""
    kf.predict(F=model.transition(u, params))
    listeners = getattr(row, "sp_monthly_listeners", None)
    if not listeners:
        return None
    R = params.r * (params.flag_r_multiplier if row.release_flag or row.editorial_flag else 1.0)
    level = np.log(listeners)
    y, s = level - kf.x[0, 0], kf.P[0, 0] + R
    normal = np.log(1 - JUMP_PROB) + _log_density(y, s)
    jump = np.log(JUMP_PROB) + _log_density(y, s + JUMP_SD ** 2)
    if jump > normal:   # restart at the new level with no trend; keep beta
        beta, beta_var = kf.x[-1, 0], kf.P[-1, -1]
        fresh = model.start(level, params)
        kf.x, kf.P = fresh.x, fresh.P
        kf.x[-1, 0], kf.P[-1, -1] = beta, beta_var
    else:
        kf.update(level, R=R)
    return y, y / np.sqrt(s), np.logaddexp(normal, jump)


class ArtistFilter:
    """Both filters for one artist. Call step() once per Monday, in order."""

    def __init__(self, params: KalmanParams = KalmanParams(), state: Optional[str] = None):
        saved = json.loads(state) if state else {"social": {}, "weeks_missing": {}, "listener": None, "G": []}
        self.params = params
        self.G = saved["G"]   # social growth of the last `lag` + 1 weeks
        self.social = {
            name: _social_filter(x, P, params.social_noise[SOCIAL_SIGNALS[name]])
            for name, (x, P) in saved["social"].items()
        }
        self.weeks_missing = saved["weeks_missing"]   # per signal: weeks since its last reading
        self.listener = DampedGrowth.filter(*saved["listener"], params) if saved["listener"] else None

    def state(self) -> str:
        """Both filters as JSON, to resume from later."""
        def dump(kf):
            return [kf.x.ravel().tolist(), kf.P.tolist()]
        return json.dumps({
            "social": {name: dump(kf) for name, kf in self.social.items()},
            "weeks_missing": self.weeks_missing,
            "listener": dump(self.listener) if self.listener else None,
            "G": self.G,
        })

    def step_social(self, row) -> tuple[Optional[float], float]:
        """Advance the social filters. Returns (G or None, log-likelihood)."""
        loglik = 0.0
        for name, group in SOCIAL_SIGNALS.items():
            value = getattr(row, name, None)
            self.weeks_missing[name] = 0 if value else self.weeks_missing.get(name, 0) + 1
            if name in self.social:
                loglik += _step(self.social[name], value) or 0.0
            elif value:
                self.social[name] = _social_filter(
                    [np.log(value), 0.0], np.diag(SOCIAL_P0), self.params.social_noise[group])
        fresh = [kf for name, kf in self.social.items()
                 if self.weeks_missing[name] < SOCIAL_STALE_WEEKS]
        if not fresh:
            return None, loglik
        growth = [kf.x[1, 0] for kf in fresh]
        weights = [1.0 / kf.P[1, 1] for kf in fresh]
        return float(np.average(growth, weights=weights)), loglik

    def step(self, row) -> dict:
        """Advance one week (row = its WeeklyMetrics, or None). Returns the week's estimates."""
        G, social_loglik = self.step_social(row)
        self.G = (self.G + [G])[-(self.params.lag + 1):]
        u = (self.G[0] if len(self.G) > self.params.lag else None) or 0.0

        out = {"G_hat": None if G is None else G * 100, "social_loglik": social_loglik}
        result, listeners = None, getattr(row, "sp_monthly_listeners", None)
        if self.listener:
            result = _step_listeners(self.listener, row, u, self.params)
        elif listeners:
            self.listener = DampedGrowth.start(np.log(listeners), self.params)
        if self.listener:
            (L, V, beta), sd = self.listener.x.ravel(), np.sqrt(np.diag(self.listener.P))
            out |= {"L_hat": np.exp(L), "V_hat": V * 100, "V_sd": sd[1] * 100}
            if self.social:   # otherwise beta is unknown
                out |= {"beta": beta, "beta_sd": sd[2]}
        if result:
            out |= dict(zip(("residual", "z", "loglik"), result))
        return out


# ── History ───────────────────────────────────────────────────────────────────

def load_weeks(session: Session, artist_id: str) -> dict:
    """{Monday: WeeklyMetrics} for one artist."""
    rows = session.scalars(select(WeeklyMetrics).where(WeeklyMetrics.artist_id == artist_id))
    return {r.week_date: r for r in rows}


def every_monday(weeks: dict, after: Optional[date] = None) -> Iterator[tuple]:
    """(Monday, row or None) from the first week (or the one after `after`) to the last."""
    if not weeks:
        return
    week = after + _WEEK if after else min(weeks)
    while week <= max(weeks):
        yield week, weeks.get(week)
        week += _WEEK


def _save_weeks(session: Session, artist_id: str, last: Optional[KalmanState] = None) -> int:
    """Run every week after `last` (or the full history) and add KalmanState rows."""
    artist_filter = ArtistFilter(state=last.filter_state if last else None)
    count = 0
    for week, row in every_monday(load_weeks(session, artist_id), last.week_date if last else None):
        estimates = artist_filter.step(row)
        del estimates["social_loglik"]   # only used by tuning and the playground
        session.add(KalmanState(artist_id=artist_id, week_date=week,
                                filter_state=artist_filter.state(), **estimates))
        count += 1
    return count


def _active_ids(session: Session) -> list[str]:
    return list(session.scalars(select(Artist.artist_id).where(Artist.status == "active")))


def run_kalman_backfill(session: Session, artist_ids: Optional[list[str]] = None) -> int:
    """Replay the full history, replacing saved states. Returns weeks written."""
    ids = _active_ids(session) if artist_ids is None else artist_ids
    session.execute(delete(KalmanState).where(KalmanState.artist_id.in_(ids)))
    written = sum(_save_weeks(session, artist_id) for artist_id in ids)
    session.commit()
    return written


def run_kalman_update(session: Session) -> dict:
    """
    Weekly: continue each active artist from their last saved week, so a re-run
    does nothing. If older weeks change (an ingestion backfill), use
    run_kalman_backfill() instead. Returns {updated: artists, errors: list[str]}.
    """
    updated, errors = 0, []
    for artist_id in _active_ids(session):
        last = session.scalars(
            select(KalmanState).where(KalmanState.artist_id == artist_id)
            .order_by(KalmanState.week_date.desc()).limit(1)
        ).first()
        try:
            with session.begin_nested():
                updated += bool(_save_weeks(session, artist_id, last))
        except Exception as exc:
            log.exception("Kalman update failed — %s", artist_id)
            errors.append(f"{artist_id}: {exc}")
    session.commit()
    return {"updated": updated, "errors": errors}


# ── Tuning (also used by kalman/benchmark.py) ─────────────────────────────────

@dataclass(frozen=True)
class History:
    """One artist's weekly rows (None = missing), split in time order at `train` and `validation`."""
    rows: list
    first: int        # first week with listeners
    train: int        # end of the train slice
    validation: int   # end of the validation slice; the rest, up to `end`, is the test slice
    end: int


def load_histories(session: Session) -> list[History]:
    """Every active artist with listener data."""
    histories = []
    for artist_id in _active_ids(session):
        rows = [row for _, row in every_monday(load_weeks(session, artist_id))]
        known = [i for i, row in enumerate(rows) if row and row.sp_monthly_listeners]
        if known:
            first, weeks = known[0], known[-1] - known[0] + 1
            histories.append(History(
                rows, first, first + round(TRAIN_SHARE * weeks),
                first + round((1 - TEST_SHARE) * weeks), known[-1] + 1))
    return histories


def social_growth(histories: list, noise: dict) -> list[list]:
    """Each artist's weekly social growth G."""
    growth = []
    for h in histories:
        artist_filter = ArtistFilter(KalmanParams(social_noise=noise))
        growth.append([artist_filter.step_social(row)[0] for row in h.rows])
    return growth


def listener_predictions(h: History, G: list, params: KalmanParams, stop: int,
                         model=DampedGrowth) -> Iterator[tuple]:
    """One-step predictions before week `stop`, after the settling weeks: (week index, y, z, loglik)."""
    kf = model.start(np.log(h.rows[h.first].sp_monthly_listeners), params)
    for i in range(h.first + 1, stop):
        u = (G[i - params.lag] if i >= params.lag else None) or 0.0
        result = _step_listeners(kf, h.rows[i], u, params, model)
        if result and i - h.first >= TUNE_SKIP_WEEKS:
            yield i, *result


def _social_loglik(histories: list, group: str, noise: tuple, train_only: bool) -> float:
    """Total log-likelihood of every signal in `group`, skipping each filter's first weeks."""
    total = 0.0
    for h in histories:
        rows = h.rows[:h.train] if train_only else h.rows
        for name in (n for n, g in SOCIAL_SIGNALS.items() if g == group):
            kf, age = None, 0
            for row in rows:
                value = getattr(row, name, None)
                if kf is None:
                    if value:
                        kf = _social_filter([np.log(value), 0.0], np.diag(SOCIAL_P0), noise)
                    continue
                age += 1
                loglik = _step(kf, value)
                if loglik is not None and age >= TUNE_SKIP_WEEKS:
                    total += loglik
    return total


def tune_social(histories: list, train_only: bool) -> dict:
    """Best (q, R) per signal group by log-likelihood."""
    noise = {}
    for group, start in SOCIAL_NOISE.items():
        result = minimize(
            lambda p: -_social_loglik(histories, group, tuple(np.exp(p)), train_only),
            np.log(start), method="Nelder-Mead", bounds=np.log([(1e-9, 0.1), (1e-7, 1.0)]),
            options={"xatol": 0.02, "fatol": 0.05})
        noise[group] = tuple(map(float, np.exp(result.x)))
    return noise


def train_loglik(histories: list, growth: list, params: KalmanParams, model=DampedGrowth) -> float:
    """Total listener log-likelihood on the train slices."""
    return sum(ll for h, G in zip(histories, growth)
               for *_, ll in listener_predictions(h, G, params, h.train, model))


def tune_listeners(histories: list, growth: list, model=DampedGrowth,
                   phi_bounds: Optional[tuple] = (0.5, 1.0)) -> KalmanParams:
    """
    Best listener settings on the train slices. The jump rule makes the surface
    bumpy, so the search starts from several points. phi_bounds=None keeps phi = 1.
    """
    bounds = [*np.log([(1e-9, 0.3), (1e-7, 1.0), (1e-9, 1.0), (1.0, 100.0)]), *([phi_bounds] if phi_bounds else [])]

    def to_params(x) -> KalmanParams:
        q, r, q_beta, flag = map(float, np.exp(x[:4]))
        return KalmanParams(q=q, r=r, q_beta=q_beta, flag_r_multiplier=flag,
                            phi=float(x[4]) if phi_bounds else 1.0)

    results = [
        minimize(lambda x: -train_loglik(histories, growth, to_params(x), model),
                 [*np.log([q, r, 1e-5, 2.5]), *([0.8] if phi_bounds else [])],
                 method="Nelder-Mead", bounds=bounds,
                 options={"xatol": 0.01, "fatol": 0.05, "maxiter": 700})
        for q, r in ((2.9e-3, 7.3e-4), (5e-4, 2e-3), (1e-2, 3e-4), (1e-3, 1e-4), (3e-3, 3e-3))
    ]
    return to_params(min(results, key=lambda r: r.fun).x)


def tune_kalman(session: Session) -> KalmanParams:
    """
    Print the settings in config.py and a q × R grid. Listener settings use the
    train slices only, with social noise from the same slices. SOCIAL_NOISE
    itself uses all weeks: the train slices hold too little social data.
    """
    histories = load_histories(session)
    growth = social_growth(histories, tune_social(histories, train_only=True))
    best = tune_listeners(histories, growth)
    without = train_loglik(histories, [[None] * len(G) for G in growth], best)
    print(f"Listeners (train slices): q={best.q:.4g} R={best.r:.4g} phi={best.phi:.4g} "
          f"q_beta={best.q_beta:.4g} flag×{best.flag_r_multiplier:.4g}  "
          f"loglik={train_loglik(histories, growth, best):.1f} ({without:.1f} without social signals)")

    factors = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
    print("\nTrain log-likelihood (rows q, columns R)")
    print(" " * 10 + "".join(f"{best.r * f:>10.2g}" for f in factors))
    for fq in factors:
        row = [train_loglik(histories, growth, replace(best, q=best.q * fq, r=best.r * fr))
               for fr in factors]
        print(f"{best.q * fq:>10.2g}" + "".join(f"{ll:>10.1f}" for ll in row))

    noise = tune_social(histories, train_only=False)
    print("\nSOCIAL_NOISE (all weeks):", {g: tuple(float(f"{v:.4g}") for v in n) for g, n in noise.items()})
    return replace(best, social_noise=noise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kalman filters: backfill, weekly update, tuning.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backfill", action="store_true", help="Replay full history for active artists.")
    mode.add_argument("--update", action="store_true", help="Process only weeks not done yet.")
    mode.add_argument("--tune", action="store_true", help="Print the best noise settings.")
    args = parser.parse_args()

    with Session(create_engine(DATABASE_URL)) as db:
        if args.backfill:
            print(f"{run_kalman_backfill(db)} weeks written")
        elif args.update:
            print(run_kalman_update(db))
        else:
            print(tune_kalman(db))
