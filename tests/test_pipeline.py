"""Component tests. Run after training: python -m pytest tests -q"""
import pytest

from src.actions import suggest_actions
from src.nlp import analyse_sentiment
from src.pipeline import BankingSupportPipeline
from src.risk import assess_risk, extract_amount


@pytest.fixture(scope="module")
def pipeline():
    return BankingSupportPipeline(log_to_db=False)


@pytest.mark.parametrize("text,expected", [
    ("transaction of ₹10,000 I didn't make", 10000.0),
    ("lost Rs 5k yesterday", 5000.0),
    ("they took 2 lakh", 200000.0),
    ("no amount here", None),
])
def test_extract_amount(text, expected):
    assert extract_amount(text) == expected


def test_sample_workflow_is_high_risk_with_block_action(pipeline):
    result = pipeline.process("I see a transaction of ₹10,000 I didn't make")
    assert result["intent"] == "Fraud"
    assert result["risk"]["level"] == "High"
    assert any("Block" in a["action"] for a in result["actions"])


@pytest.mark.parametrize("query,intent", [
    ("What documents do I need for KYC?", "KYC"),
    ("What is the minimum CIBIL score for a personal loan?", "Loan"),
    ("I forgot my net banking password", "Account Access"),
    ("Hello", "General"),
])
def test_intent_routing(pipeline, query, intent):
    assert pipeline.process(query)["intent"] == intent


def test_duplicate_charge_is_low_risk():
    assert assess_risk("duplicate charge of ₹999", "Fraud", 0.0)["level"] == "Low"


def test_large_amount_is_high_risk():
    assert assess_risk("card charged ₹75,000 by unknown merchant", "Fraud", 0.0)["level"] == "High"


def test_urgency_escalates_risk():
    assert assess_risk("my kyc is pending", "KYC", 0.8)["level"] == "High"


def test_fraud_model_score_escalates(pipeline):
    result = pipeline.process("question about my card statement", transaction={
        "amount_inr": 45000, "hour_of_day": 3, "velocity_flag": "Yes",
        "geo_anomaly_flag": "Yes", "high_amount_flag": "Yes"})
    assert result["fraud_probability"] > 0.7


def test_sentiment_urgent():
    assert analyse_sentiment("URGENT someone hacked my account, help now!")["urgency_score"] >= 0.6


def test_empty_query_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.process("   ")


def test_policy_retrieval_finds_fraud_risk_section(pipeline):
    hits = pipeline.knowledge_base.search("fraud risk classification high medium low", "policy", 3)
    assert any("§5" in h["reference"] for h in hits)


def test_response_never_requests_secrets(pipeline):
    text = pipeline.process("someone asked for my OTP on a call")["response"]["text"].lower()
    assert "never ask" in text


def test_actions_include_sar_for_large_amount():
    actions = suggest_actions("Fraud", "High", "card fraud of ₹6 lakh", 600000)
    assert any("SAR" in a["action"] for a in actions)
