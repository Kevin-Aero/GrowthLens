import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, chisquare

STAGES = ["Install", "Registration", "KYC started", "KYC completed", "Bank linked", "First investment"]
CHANNELS = ["Organic", "Referral", "Paid", "Social", "Search", "Partner"]


def generate(n=25000, seed=42):
    """Generate reproducible synthetic acquisition, funnel and correlated engagement data.

    A latent engagement propensity influences D1, D7 and D30 activity. This creates
    a known behavioural signal for evaluating churn models without using real data.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    r = np.random.default_rng(seed)
    signup = pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 365, n), unit="D")
    channel = r.choice(CHANNELS, n, p=[.26, .15, .20, .14, .15, .10])
    group = r.choice(["Control", "Target"], n)
    channel_effect = pd.Series(channel).map({
        "Organic": .25, "Referral": .48, "Paid": -.32,
        "Social": -.12, "Search": .12, "Partner": .34,
    }).to_numpy()
    latent_engagement = r.normal(0, 1, n) + channel_effect

    # Funnel probabilities are intentionally stage-conditional.
    reached = np.zeros(n, dtype=int)
    for i, base_probability in enumerate([.74, .70, .58, .69, .63], 1):
        treatment_effect = .08 * (group == "Target") if i == 3 else 0
        probability = np.clip(base_probability + treatment_effect, .02, .98)
        reached += (reached == i - 1) & (r.random(n) < probability)

    users = pd.DataFrame({
        "user_id": np.arange(n),
        "signup": signup,
        "channel": channel,
        "group": group,
        "stage": reached,
        "converted": (reached == 5).astype(int),
    })

    # Retention milestones share a customer-level propensity, plus persistence.
    active_d1 = r.random(n) < expit(-.55 + 1.05 * latent_engagement)
    active_d7 = r.random(n) < expit(-1.00 + 1.25 * latent_engagement + .85 * active_d1)
    active_d30 = r.random(n) < expit(-1.45 + 1.45 * latent_engagement + .75 * active_d7)

    events = []
    for i, stage_name in enumerate(STAGES):
        frame = users.loc[users.stage >= i, ["user_id", "signup"]].copy()
        frame["event"] = stage_name
        frame["date"] = frame.pop("signup") + pd.Timedelta(days=i)
        events.append(frame)
    for day, mask in [(1, active_d1), (7, active_d7), (30, active_d30)]:
        frame = users.loc[mask, ["user_id", "signup"]].copy()
        frame["event"] = "Active"
        frame["date"] = frame.pop("signup") + pd.Timedelta(days=day)
        events.append(frame)
    return users, pd.concat(events, ignore_index=True)


def funnel(users):
    if users.empty or "stage" not in users:
        raise ValueError("Users data must contain at least one stage record")
    counts = pd.Series(
        [(users.stage >= i).sum() for i in range(len(STAGES))], index=STAGES, dtype="int64"
    )
    previous = counts.shift(1)
    dropoff = 1 - counts.div(previous.where(previous > 0))
    return pd.DataFrame({
        "users": counts,
        "conversion": counts / counts.iloc[0] if counts.iloc[0] else 0,
        "dropoff": dropoff,
    })


def retention(users, events):
    required = {"user_id", "signup"}
    if not required.issubset(users.columns) or not {"user_id", "event", "date"}.issubset(events.columns):
        raise ValueError("Users or events data is missing required columns")
    if users.empty:
        return pd.DataFrame(columns=[1, 7, 30])
    signup = users[["user_id", "signup"]].copy()
    signup["cohort"] = pd.to_datetime(signup.signup).dt.to_period("M").astype(str)
    active = events.loc[events.event == "Active"].merge(signup, on="user_id", suffixes=("", "_user"))
    active["day"] = (pd.to_datetime(active.date) - pd.to_datetime(active.signup)).dt.days
    cohorts = sorted(signup.cohort.unique())
    return active.groupby(["cohort", "day"]).user_id.nunique().unstack().reindex(
        index=cohorts, columns=[1, 7, 30]
    ).fillna(0).div(signup.groupby("cohort").size(), axis=0)


def experiment(users, allocation_ratio=0.5):
    """Two-proportion z-test plus SRM check for the configured target allocation."""
    if not 0 < allocation_ratio < 1:
        raise ValueError("allocation_ratio must be between zero and one")
    required = {"group", "converted"}
    if not required.issubset(users.columns):
        raise ValueError("Users data requires group and converted columns")
    grouped = users.groupby("group").converted.agg(["sum", "count"]).reindex(["Control", "Target"])
    if grouped.isna().any().any() or (grouped["count"] <= 0).any():
        raise ValueError("Both experiment groups required")
    x, y = grouped["sum"].astype(float)
    n, m = grouped["count"].astype(float)
    if not (0 <= x <= n and 0 <= y <= m):
        raise ValueError("Conversion values must be binary")
    control, target = x / n, y / m
    pooled = (x + y) / (n + m)
    standard_error = np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    difference = target - control
    p_value = float(2 * norm.sf(abs(difference / standard_error))) if standard_error else 1.0
    ci_se = np.sqrt(control * (1 - control) / n + target * (1 - target) / m)
    ci_margin = 1.96 * ci_se
    total = n + m
    srm_p = float(chisquare([n, m], f_exp=[total * (1-allocation_ratio), total * allocation_ratio]).pvalue)
    min_cell = min(x, y, n - x, m - y)
    return {
        "control": float(control), "target": float(target), "difference": float(difference),
        "relative_uplift": float(difference / control) if control else None,
        "p_value": p_value,
        "ci_low": float(difference - ci_margin), "ci_high": float(difference + ci_margin),
        "srm_p": srm_p, "allocation_ratio": float(allocation_ratio),
        "adequate_counts": bool(min_cell >= 5),
        "control_n": int(n), "target_n": int(m),
    }


def insights(funnel_data, retention_data, experiment_data):
    valid_dropoffs = funnel_data.dropoff.dropna()
    stage = valid_dropoffs.idxmax() if not valid_dropoffs.empty else "No comparable stage"
    drop = valid_dropoffs.max() if not valid_dropoffs.empty else 0
    d30 = retention_data[30].mean() if 30 in retention_data and not retention_data.empty else 0
    return (
        f"Largest relative funnel loss: {stage} ({drop:.1%}). "
        f"Mean monthly D30 retention: {d30:.1%}. "
        f"Experiment difference: {experiment_data['difference']:.2%}; "
        f"p={experiment_data['p_value']:.4g}. "
        "Treat this synthetic result as a hypothesis, not proof of production impact."
    )
