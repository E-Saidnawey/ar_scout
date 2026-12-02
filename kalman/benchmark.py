"""
Compare listener models on one-week-ahead predictions, split in time per artist.

Every model is tuned on the train slices. The model is chosen on validation:
among Kalman versions whose median miss is at or below "repeat last week", the
fewest false SUSPICIOUS flags; if none qualifies, the lowest median miss (gaps
under 0.1 points go to the fewest false flags). The test slice is only scored
with --final, and only for the chosen model and the baselines.

Usage:
  python -m kalman.benchmark           # train + validation (takes several minutes)
  python -m kalman.benchmark --final   # adds the test slice
"""

import argparse

import numpy as np
from filterpy.common import Q_discrete_white_noise
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from config import ANOMALY_RESIDUAL_ZSCORE_THRESHOLD, DATABASE_URL, LISTENER_P0, TUNE_SKIP_WEEKS
from kalman.filter import (
    DampedGrowth,
    _new_filter,
    listener_predictions,
    load_histories,
    social_growth,
    tune_listeners,
    tune_social,
)

_START_VAR_A = 0.05 ** 2


class Acceleration(DampedGrowth):
    """Listener model [L, V, A, beta]: growth V changes by A each week."""

    @staticmethod
    def filter(x, P, params):
        Q = np.zeros((4, 4))
        Q[:3, :3] = Q_discrete_white_noise(3, 1.0, params.q)
        Q[3, 3] = params.q_beta
        return _new_filter(x, P, Q)

    @classmethod
    def start(cls, level, params):
        var_l, var_v, var_beta = LISTENER_P0
        return cls.filter([level, 0.0, 0.0, 0.0], np.diag([var_l, var_v, _START_VAR_A, var_beta]), params)

    @staticmethod
    def transition(u, params):
        return np.array([[1, 1, 0.5, u],
                         [0, 1, 1,   0],
                         [0, 0, 1,   0],
                         [0, 0, 0,   1]])


# Kalman versions: name → (model, range of phi or None for phi = 1)
MODELS = {
    "Kalman [L, V, A]": (Acceleration, None),
    "Kalman constant [L, V]": (DampedGrowth, None),
    "Kalman damped [L, V]": (DampedGrowth, (0.5, 1.0)),
}
REPEAT, TREND = "Repeat last week", "Last week + last change"


def _listeners(h, i):
    return getattr(h.rows[i], "sp_monthly_listeners", None)


def _comparable(h, i) -> bool:
    """Settled, with readings this week and in the two weeks before."""
    return i - h.first >= TUNE_SKIP_WEEKS and all(_listeners(h, i - k) for k in range(3))


def _bounds(h, part: str) -> tuple[int, int]:
    return {"train": (h.first, h.train), "validation": (h.train, h.validation),
            "test": (h.validation, h.end)}[part]


def baseline(histories, part: str, name: str) -> dict:
    miss = []
    for h in histories:
        for i in range(*_bounds(h, part)):
            if _comparable(h, i):
                now, last, before = (np.log(_listeners(h, i - k)) for k in range(3))
                miss.append(abs(now - last if name == REPEAT else now - 2 * last + before))
    return {"miss": np.median(miss), "weeks": len(miss)}


def evaluate(histories, growth, part: str, params, model) -> dict:
    miss, z_all, loglik, false_flags = [], [], 0.0, 0
    for h, G in zip(histories, growth):
        start, stop = _bounds(h, part)
        for i, y, z, ll in listener_predictions(h, G, params, stop, model):
            if i < start:
                continue
            z_all.append(z)
            loglik += ll
            if _comparable(h, i):
                miss.append(abs(y))
            last = _listeners(h, i - 1)
            false_flags += bool(z <= -ANOMALY_RESIDUAL_ZSCORE_THRESHOLD and last and _listeners(h, i) > last)
    return {"miss": np.median(miss), "weeks": len(miss), "loglik": loglik, "loglik_weeks": len(z_all),
            "wide": np.mean(np.abs(z_all) > ANOMALY_RESIDUAL_ZSCORE_THRESHOLD), "false_flags": false_flags}


def choose(validation: dict) -> str:
    """Apply the selection rule in the module docstring."""
    kalman = {name: validation[name] for name in MODELS}
    ok = {n: r for n, r in kalman.items() if r["miss"] <= validation[REPEAT]["miss"]}
    if not ok:
        lowest = min(r["miss"] for r in kalman.values())
        ok = {n: r for n, r in kalman.items() if r["miss"] <= lowest + 0.001}
    return min(ok, key=lambda n: (ok[n]["false_flags"], ok[n]["miss"]))


def show(part: str, results: dict) -> None:
    print(f"\n{part.upper():26}{'miss':>7}{'loglik':>9}{'|z|>2':>7}{'false SUSPICIOUS':>18}{'weeks (miss/loglik)':>22}")
    for name, r in results.items():
        kalman = f"{r['loglik']:9.1f}{r['wide']:7.1%}{r['false_flags']:18d}" if "loglik" in r else " " * 34
        print(f"{name:26}{r['miss']:7.2%}{kalman}{r['weeks']:>14}{'/' + str(r['loglik_weeks']) if 'loglik' in r else ''}")


def run_benchmark(session: Session, final: bool) -> tuple[dict, str]:
    """Returns ({slice: {model: metrics}}, chosen model)."""
    histories = load_histories(session)
    growth = social_growth(histories, tune_social(histories, train_only=True))
    fitted = {name: tune_listeners(histories, growth, *spec) for name, spec in MODELS.items()}

    def score(part, names):
        return {n: baseline(histories, part, n) for n in (REPEAT, TREND)} | {
            n: evaluate(histories, growth, part, fitted[n], MODELS[n][0]) for n in names}

    results = {part: score(part, MODELS) for part in ("train", "validation")}
    winner = choose(results["validation"])
    if final:
        results["test"] = score("test", [winner])
    return results, winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark listener models.")
    parser.add_argument("--final", action="store_true", help="Also score the test slice.")
    args = parser.parse_args()
    with Session(create_engine(DATABASE_URL)) as db:
        results, winner = run_benchmark(db, args.final)
    for part, rows in results.items():
        show(part, rows)
    print(f"\nChosen on validation: {winner}")
