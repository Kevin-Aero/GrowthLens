import pandas as pd
from engine import generate, funnel, retention, experiment


def test_reproducible():
    users, events = generate(1000)
    other_users, other_events = generate(1000)
    pd.testing.assert_frame_equal(users, other_users)
    pd.testing.assert_frame_equal(events, other_events)


def test_funnel():
    users, _ = generate(1000)
    result = funnel(users)
    assert result.users.iloc[0] == 1000
    assert result.users.is_monotonic_decreasing
    assert result.users.iloc[-1] == users.converted.sum()


def test_retention():
    users, events = generate(1000)
    result = retention(users, events)
    assert result.shape == (12, 3)
    assert ((result >= 0) & (result <= 1)).all().all()


def test_experiment():
    users = pd.DataFrame({
        "group": ["Control"] * 100 + ["Target"] * 100,
        "converted": [1] * 10 + [0] * 90 + [1] * 30 + [0] * 70,
    })
    result = experiment(users)
    assert abs(result["difference"] - .2) < 1e-9
    assert result["p_value"] < .05
    assert result["srm_p"] == 1
