import joblib

from app.config import ROOT


def test_transition_challenger_artifacts_are_loadable():
    emergence = joblib.load(ROOT / "Models/transition_challengers/emergence_champion.joblib")
    persistence = joblib.load(ROOT / "Models/transition_challengers/persistence_champion.joblib")

    assert emergence["task"] == "emergence"
    assert emergence["model_name"] == "balanced_random_forest"
    assert persistence["task"] == "persistence"
    assert persistence["model_name"] == "balanced_catboost"
    assert emergence["training_period_end"] < emergence["audit_period"]
