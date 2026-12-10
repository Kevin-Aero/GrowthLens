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


def segment_summary(users, events):
    """Describe acquisition segments using funnel and observed exact-day activity."""
    active = events.loc[events.event == "Active"].copy()
    signup = users[["user_id", "signup", "channel"]].copy()
    active = active.merge(signup, on="user_id", suffixes=("", "_user"))
    active["day"] = (pd.to_datetime(active.date) - pd.to_datetime(active.signup)).dt.days
    activity = active.pivot_table(index="user_id", columns="day", values="event", aggfunc="size", fill_value=0)
    activity = activity.reindex(columns=[1, 7, 30], fill_value=0).gt(0)
    activity.columns = ["D1_active", "D7_active", "D30_active"]
    frame = users.merge(activity, left_on="user_id", right_index=True, how="left")
    frame[["D1_active", "D7_active", "D30_active"]] = frame[["D1_active", "D7_active", "D30_active"]].fillna(False)
    result = frame.groupby("channel").agg(
        users=("user_id", "nunique"),
        investment_conversion=("converted", "mean"),
        mean_stage=("stage", "mean"),
        D1_retention=("D1_active", "mean"),
        D7_retention=("D7_active", "mean"),
        D30_retention=("D30_active", "mean"),
    )
    return result.sort_values("users", ascending=False)


def churn_model(users, events):
    """Evaluate day-30 inactivity prediction using signup channel and D1/D7 activity only.

    Temporal split is by signup date. D30 activity defines the label and is never
    included as a feature. The no-skill constant predictor is included for context.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

    required_users = {"user_id", "signup", "channel"}
    if not required_users.issubset(users.columns):
        raise ValueError("Users missing columns required for churn modelling")
    if not {"user_id", "event", "date"}.issubset(events.columns):
        raise ValueError("Events missing columns required for churn modelling")

    active = events.loc[events.event == "Active"].merge(
        users[["user_id", "signup"]], on="user_id"
    )
    active["day"] = (pd.to_datetime(active.date) - pd.to_datetime(active.signup)).dt.days
    ids_d1 = set(active.loc[active.day == 1, "user_id"])
    ids_d7 = set(active.loc[active.day == 7, "user_id"])
    ids_d30 = set(active.loc[active.day == 30, "user_id"])

    frame = users[["user_id", "signup", "channel"]].copy()
    frame["active_d1"] = frame.user_id.isin(ids_d1).astype(int)
    frame["active_d7"] = frame.user_id.isin(ids_d7).astype(int)
    frame["churn"] = (~frame.user_id.isin(ids_d30)).astype(int)
    frame = frame.sort_values("signup").reset_index(drop=True)
    split = int(len(frame) * .8)
    if split < 20 or len(frame) - split < 20:
        raise ValueError("At least 100 users are recommended for a temporal train/test split")
    train, test = frame.iloc[:split], frame.iloc[split:]
    if train.churn.nunique() < 2 or test.churn.nunique() < 2:
        raise ValueError("Both churn classes must be present in training and testing data")

    features = ["channel", "active_d1", "active_d7"]
    model = make_pipeline(
        ColumnTransformer([
            ("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"])
        ], remainder="passthrough"),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train[features], train.churn)
    probabilities = model.predict_proba(test[features])[:, 1]
    base_rate = float(train.churn.mean())
    baseline_probabilities = np.full(len(test), base_rate)

    return {
        "auc": float(roc_auc_score(test.churn, probabilities)),
        "brier": float(brier_score_loss(test.churn, probabilities)),
        "baseline_brier": float(brier_score_loss(test.churn, baseline_probabilities)),
        "accuracy": float(accuracy_score(test.churn, probabilities >= .5)),
        "baseline_rate": base_rate,
        "test_churn_rate": float(test.churn.mean()),
        "test_users": int(len(test)),
        "features": features,
        "label": "No day-30 activity",
        "split": "Temporal 80/20 by signup date",
        "predictive_lift_over_baseline": bool(
            brier_score_loss(test.churn, probabilities)
            < brier_score_loss(test.churn, baseline_probabilities)
        ),
    }
