from pathlib import Path
import sqlite3
import pandas as pd
from engine import generate, STAGES


def validate(u, e):
    u, e = u.copy(), e.copy()
    for frame, cols in [
        (u, {"user_id", "signup", "channel", "group", "stage", "converted"}),
        (e, {"user_id", "event", "date"}),
    ]:
        if not cols <= set(frame):
            raise ValueError(f"Missing columns: {cols - set(frame)}")
        if frame[list(cols)].isna().any().any():
            raise ValueError("Missing required values")
    if u.empty or u.user_id.duplicated().any() or not e.user_id.isin(u.user_id).all():
        raise ValueError("Invalid user identifiers")
    u["signup"] = pd.to_datetime(u.signup, errors="raise")
    e["date"] = pd.to_datetime(e.date, errors="raise")
    u["stage"] = pd.to_numeric(u.stage, errors="raise")
    if not u.stage.isin(range(len(STAGES))).all():
        raise ValueError("Invalid stage")
    if not u.group.isin(["Control", "Target"]).all():
        raise ValueError("Invalid group")
    if not u.converted.isin([0, 1, True, False]).all() or not (
        u.converted.astype(bool) == (u.stage == 5)
    ).all():
        raise ValueError("Invalid conversion flag")
    if not e.event.isin(STAGES + ["Active"]).all():
        raise ValueError("Unknown event")
    joined = e.merge(u[["user_id", "signup"]], on="user_id")
    if (joined.eval("date < signup")).any():
        raise ValueError("Event predates signup")
    return u, e


def save(path, u, e):
    u, e = validate(u, e)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        u.to_sql("users", db, index=False, if_exists="replace")
        e.to_sql("events", db, index=False, if_exists="replace")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS user_id_idx ON users(user_id)")
        db.execute("CREATE INDEX IF NOT EXISTS event_user_idx ON events(user_id)")


def load(path):
    path = Path(path)
    if not path.exists():
        save(path, *generate())
    with sqlite3.connect(path) as db:
        users = pd.read_sql_query("SELECT * FROM users", db, parse_dates=["signup"])
        events = pd.read_sql_query("SELECT * FROM events", db, parse_dates=["date"])
    return validate(users, events)
