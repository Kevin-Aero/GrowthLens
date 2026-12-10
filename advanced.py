import numpy as np
import pandas as pd
from scipy.stats import norm
from engine import experiment, funnel


def sample_size(baseline, lift, alpha=.05, power=.8):
    target = baseline + lift
    if not (0 < baseline < 1 and 0 < target < 1 and lift != 0 and 0 < alpha < 1 and 0 < power < 1):
        raise ValueError("Invalid power inputs")
    p = (baseline + target) / 2
    value = (
        norm.ppf(1 - alpha / 2) * np.sqrt(2 * p * (1 - p))
        + norm.ppf(power) * np.sqrt(baseline * (1 - baseline) + target * (1 - target))
    ) ** 2 / lift ** 2
    return int(np.ceil(value))


def campaigns(u):
    rows = []
    for stage in [3, 4, 5]:
        result = experiment(u.assign(converted=u.stage >= stage))
        result["outcome"] = ["KYC completion", "Bank linking", "Investment"][stage - 3]
        result["adjusted_p"] = min(1, result["p_value"] * 3)
        result["decision"] = (
            "Review" if result["srm_p"] < .01 or not result["adequate_counts"]
            else "Positive signal" if result["adjusted_p"] < .05 and result["difference"] > 0
            else "Inconclusive or negative"
        )
        rows.append(result)
    return pd.DataFrame(rows)


def recommendations(f):
    rows = []
    for stage, row in f.iloc[1:].iterrows():
        if pd.isna(row.dropoff):
            continue
        impact = round(float(row.dropoff) * 10, 2)
        confidence, ease = 5, 5  # Neutral placeholders; calibrate with experiment history.
        rows.append({
            "stage": stage,
            "hypothesis": f"Reducing friction before {stage} may improve completion",
            "impact": impact, "confidence": confidence, "ease": ease,
            "ICE": impact * confidence * ease,
            "metric": f"{stage} completion",
            "guardrail": "Downstream conversion and verification quality",
        })
    return pd.DataFrame(rows).sort_values("ICE", ascending=False)


def weekly_anomalies(u):
    weekly = u.set_index("signup").resample("W").converted.agg(["mean", "count"])
    prior = weekly["mean"].shift(1)
    average = prior.rolling(8, min_periods=4).mean()
    deviation = prior.rolling(8, min_periods=4).std()
    weekly["z"] = (weekly["mean"] - average) / deviation.replace(0, np.nan)
    weekly["flag"] = weekly.z.abs() > 3
    return weekly


def churn_model(u, e):
    """Exploratory baseline only; performance must be compared with a naive baseline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss

    active = e[e.event == "Active"].merge(u[["user_id", "signup"]], on="user_id")
    active["day"] = (active.date - active.signup).dt.days
    frame = u[["user_id", "signup", "channel"]].copy()
    frame["active_d1"] = frame.user_id.isin(active.loc[active.day == 1, "user_id"]).astype(int)
    frame["active_d7"] = frame.user_id.isin(active.loc[active.day == 7, "user_id"]).astype(int)
    frame["churn"] = ~frame.user_id.isin(active.loc[active.day == 30, "user_id"])
    frame = frame.sort_values("signup")
    split = int(len(frame) * .8)
    train, test = frame.iloc[:split], frame.iloc[split:]
    columns = ["channel", "active_d1", "active_d7"]
    model = make_pipeline(
        ColumnTransformer([("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"])], remainder="passthrough"),
        LogisticRegression(),
    )
    model.fit(train[columns], train.churn)
    probability = model.predict_proba(test[columns])[:, 1]
    return {
        "auc": float(roc_auc_score(test.churn, probability)),
        "brier": float(brier_score_loss(test.churn, probability)),
        "baseline_brier": float(brier_score_loss(test.churn, np.full(len(test), train.churn.mean()))),
        "test_users": len(test),
    }
