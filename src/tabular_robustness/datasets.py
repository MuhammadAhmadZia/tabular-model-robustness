"""A synthetic bot-detection dataset with a known weakness, for tests and the README example.

Bots in this data send requests faster, have shorter sessions, fewer mouse events, newer accounts and
more failed logins. Request rate, session length and mouse events are cheap for a bot to fake; account
age is not. A model that leans on the cheap signals is easy to evade.
"""

from __future__ import annotations

import numpy as np

FEATURES = ["requests_per_min", "session_seconds", "mouse_events", "pages_per_session", "account_age_days", "failed_logins", "distinct_ips_24h"]


def bot_traffic(n: int = 6000, bot_share: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    bot = rng.random(n) < bot_share
    X = np.empty((n, len(FEATURES)))
    X[:, 0] = np.where(bot, rng.gamma(6, 6, n), rng.gamma(2, 2, n))            # requests per minute
    X[:, 1] = np.where(bot, rng.gamma(2, 30, n), rng.gamma(3, 120, n))         # session seconds
    X[:, 2] = np.where(bot, rng.poisson(3, n), rng.poisson(40, n))             # mouse events
    X[:, 3] = np.where(bot, rng.poisson(25, n), rng.poisson(6, n))             # pages per session
    X[:, 4] = np.where(bot, rng.gamma(1.5, 10, n), rng.gamma(2, 300, n))       # account age (days)
    X[:, 5] = np.where(bot, rng.poisson(1.5, n), rng.poisson(0.2, n))          # failed logins
    X[:, 6] = np.where(bot, rng.poisson(4, n) + 1, rng.poisson(0.3, n) + 1)    # distinct IPs in 24 h
    # Some overlap, as in real traffic.
    flip = rng.random(n) < 0.03
    return X, (bot ^ flip).astype(int)


BOT_CONSTRAINTS = {
    "budget": 10,
    "features": {
        "requests_per_min": {"min": 0, "direction": "decrease", "cost": 0.05},
        "session_seconds": {"min": 0, "direction": "increase", "cost": 0.002},
        "mouse_events": {"min": 0, "direction": "increase", "integer": True, "cost": 0.05},
        "pages_per_session": {"min": 1, "direction": "decrease", "integer": True, "cost": 0.1},
        "distinct_ips_24h": {"min": 1, "direction": "decrease", "integer": True, "cost": 3},
        "account_age_days": {"mutable": False},
        "failed_logins": {"mutable": False},
    },
}
