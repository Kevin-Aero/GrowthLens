import pytest
from types import SimpleNamespace as NS
from engine import generate, funnel
from storage import save, load, validate
from advanced import campaigns, recommendations, sample_size, weekly_anomalies, churn_model
from ai import interpret


def test_persistence(tmp_path):
    users, events = generate(1000)
    path = tmp_path / "x.db"
    save(path, users, events)
    loaded_users, loaded_events = load(path)
    assert len(loaded_users) == len(users) and len(loaded_events) == len(events)


def test_validation():
    users, events = generate(100)
    users.loc[0, "stage"] = 99
    with pytest.raises(ValueError):
        validate(users, events)


def test_campaigns():
    users, _ = generate(1000)
    result = campaigns(users)
    assert len(result) == 3
    assert (result.adjusted_p >= result.p_value).all()


def test_power():
    assert sample_size(.1, .01) > sample_size(.1, .03)


def test_recommendations():
    users, _ = generate(1000)
    assert recommendations(funnel(users)).ICE.is_monotonic_decreasing


def test_diagnostics():
    users, events = generate(3000)
    assert len(weekly_anomalies(users)) > 40
    result = churn_model(users, events)
    assert 0 <= result["auc"] <= 1 and result["test_users"] == 600


def test_ai_mock():
    def create(**kwargs):
        assert "synthetic" in kwargs["messages"][0]["content"].lower()
        return NS(choices=[NS(message=NS(content="Test insight"))])
    client = NS(chat=NS(completions=NS(create=create)))
    assert interpret({"count": 1}, "why?", client) == "Test insight"
