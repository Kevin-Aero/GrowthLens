import numpy as np
import pandas as pd
from scipy.stats import norm, chisquare

STAGES = ["Install", "Registration", "KYC started", "KYC completed", "Bank linked", "First investment"]


def generate(n=25000, seed=42):
    """Generate deterministic synthetic wealth-tech acquisition and activity data."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    r = np.random.default_rng(seed)
    u = pd.DataFrame({
        "user_id": np.arange(n),
        "signup": pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 365, n), unit="D"),
        "channel": r.choice(["Organic", "Referral", "Paid", "Social", "Search", "Partner"], n),
        "group": r.choice(["Control", "Target"], n),
    })
    reached = np.zeros(n, dtype=int)
    for i, p in enumerate([.74, .70, .58, .69, .63], 1):
        prob = p + (.08 * (u.group == "Target") if i == 3 else 0)
        reached += (reached == i - 1) & (r.random(n) < prob)
    u["stage"] = reached
    u["converted"] = reached == 5
    events = []
    for i, stage in enumerate(STAGES):
        a = u.loc[u.stage >= i, ["user_id", "signup"]].copy()
        a["event"] = stage
        a["date"] = a.pop("signup") + pd.Timedelta(days=i)
        events.append(a)
    for day in [1, 7, 30]:
        a = u.loc[r.random(n) < {1: .65, 7: .43, 30: .28}[day], ["user_id", "signup"]].copy()
        a["event"] = "Active"
        a["date"] = a.pop("signup") + pd.Timedelta(days=day)
        events.append(a)
    return u, pd.concat(events, ignore_index=True)


def funnel(u):
    counts = pd.Series([(u.stage >= i).sum() for i in range(len(STAGES))], index=STAGES)
    return pd.DataFrame({
        "users": counts,
        "conversion": counts / counts.iloc[0] if counts.iloc[0] else 0,
        "dropoff": 1 - counts / counts.shift(1).replace(0, np.nan),
    })


def retention(u, e):
    a = u[["user_id", "signup"]].copy()
    a["cohort"] = a.signup.dt.to_period("M").astype(str)
    b = e[e.event == "Active"].merge(a, on="user_id")
    b["day"] = (b.date - b.signup).dt.days
    cohorts = sorted(a.cohort.unique())
    return b.groupby(["cohort", "day"]).user_id.nunique().unstack().reindex(
        index=cohorts, columns=[1, 7, 30]
    ).fillna(0).div(a.groupby("cohort").size(), axis=0)


def experiment(u):
    g = u.groupby("group").converted.agg(["sum", "count"]).reindex(["Control", "Target"])
    x, y = g["sum"]
    n, m = g["count"]
    if min(n, m) <= 0 or g.isna().any().any():
        raise ValueError("Both experiment groups required")
    c, t = x / n, y / m
    pooled = (x + y) / (n + m)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    delta = t - c
    ci = 1.96 * np.sqrt(c * (1 - c) / n + t * (1 - t) / m)
    return {
        "control": float(c), "target": float(t), "difference": float(delta),
        "relative_uplift": float(delta / c) if c else None,
        "p_value": float(2 * norm.sf(abs(delta / se))) if se else 1.0,
        "ci_low": float(delta - ci), "ci_high": float(delta + ci),
        "srm_p": float(chisquare([n, m]).pvalue),
        "adequate_counts": bool(min(x, y, n - x, m - y) >= 5),
    }


def insights(f, r, a):
    stage = f.dropoff.idxmax()
    drop = f.dropoff.max()
    return (
        f"Largest relative funnel loss: {stage} ({drop:.1%}). "
        f"Mean monthly D30 retention: {r[30].mean():.1%}. "
        f"Experiment difference: {a['difference']:.2%}; p={a['p_value']:.4g}. "
        "Investigate the bottleneck and validate a targeted intervention before rollout."
    )
