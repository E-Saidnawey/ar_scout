"""Charts used by the report."""

from datetime import timedelta

import numpy as np
from matplotlib.figure import Figure


def draw_artist(fig: Figure, history: list[dict], title: str) -> None:
    """
    Four panels: listeners vs L, V ± sd, social G, β ± sd.

    Each history item has "week", "row" (WeeklyMetrics or None) and the filter's
    estimates (L_hat, V_hat, V_sd, G_hat, beta, beta_sd; missing = unknown).
    """
    def column(key):
        return np.array([h.get(key) for h in history], dtype=float)   # None → nan

    weeks = [h["week"] for h in history]
    ax = fig.subplots(4, 1, sharex=True)
    fig.suptitle(title)

    for h in history:
        row = h["row"]
        if row and (row.release_flag or row.editorial_flag):
            color, alpha = ("green", 0.15) if row.release_flag else ("orange", 0.10)
            for a in ax:
                a.axvspan(h["week"], h["week"] + timedelta(days=7), color=color, alpha=alpha, lw=0)

    observed = [h["row"].sp_monthly_listeners if h["row"] else None for h in history]
    ax[0].plot(weeks, np.array(observed, dtype=float), ".", color="gray", label="observed listeners")
    ax[0].plot(weeks, column("L_hat"), color="black", label="L (filter's estimate)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("monthly listeners")
    ax[0].legend(loc="best")

    for a, key, sd, color, name in (
        (ax[1], "V_hat", "V_sd", "tab:blue", "V: listener growth\n%/week (±1 sd)"),
        (ax[2], "G_hat", None, "tab:purple", "G: social growth\n%/week"),
        (ax[3], "beta", "beta_sd", "tab:red", "β: conversion, experimental\n(±1 sd)"),
    ):
        a.plot(weeks, column(key), color=color)
        if sd:
            a.fill_between(weeks, column(key) - column(sd), column(key) + column(sd),
                           color=color, alpha=0.2, lw=0)
        a.axhline(0, color="gray", lw=0.8)
        a.set_ylabel(name)
    ax[3].set_xlabel("green = release week, orange = editorial playlist week")
    fig.tight_layout()


def draw_betas(fig: Figure, betas: list[tuple]) -> None:
    """β ± sd per artist; betas = [(name, beta, sd)] from top to bottom."""
    ax = fig.subplots()
    y = np.arange(len(betas))[::-1]
    ax.errorbar([b for _, b, _ in betas], y, xerr=[sd for *_, sd in betas],
                fmt="o", color="tab:red", ecolor="lightgray", capsize=2)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks(y, [name for name, *_ in betas])
    ax.set_xlabel("β ± 1 sd: extra % listeners per 1% social growth")
    fig.tight_layout()
