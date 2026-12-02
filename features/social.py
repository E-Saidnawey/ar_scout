"""Social engagement feature used in the scout score."""

from typing import Optional

import numpy as np


def compute_engagement_consistency(engagement_rates: list[float]) -> Optional[float]:
    """
    Engagement Consistency Score (ECS): mean(rate) × (1 − cv(rate)), rate = ig_engagement_rate / 100.

    Uses IG engagement rate rather than post count, which is unavailable at scale.
    Rewards consistent engagement over high-but-erratic engagement.
    The caller passes the last ECS_WINDOW_WEEKS weeks.
    Returns float 0–1, or None if fewer than 3 data points.
    """
    if len(engagement_rates) < 3:
        return None

    arr = np.array(engagement_rates, dtype=float) / 100.0  # Chartmetric reports percent (4.6 = 4.6%)
    mean_rate = float(np.mean(arr))
    if mean_rate == 0:
        return 0.0

    cv = float(np.std(arr) / mean_rate)
    return float(np.clip(mean_rate * (1.0 - cv), 0.0, 1.0))
