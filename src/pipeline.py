"""End-to-end pipeline: query -> intent/sentiment -> RAG -> risk -> actions -> response."""
import time
from typing import Dict, Optional, Set

from src.actions import suggest_actions
from src.config import TOP_K_POLICY, TOP_K_TICKETS
from src.db import initialise_database, log_query
from src.fraud_model import FraudScorer
from src.nlp import IntentClassifier, analyse_sentiment
from src.rag import KnowledgeBase
from src.responder import generate_response
from src.risk import assess_risk

# Which policy files are most relevant per intent (used to focus retrieval).
INTENT_POLICY_SOURCES = {
    "Fraud": {"fraud_handling_policy.txt", "refund_dispute_policy.txt"},
    "Loan": {"loan_processing_policy.txt"},
    "KYC": {"kyc_policy.txt"},
    "Account Access": {"refund_dispute_policy.txt", "kyc_policy.txt"},
}


class BankingSupportPipeline:
    """Loads all trained components once and processes queries."""

    def __init__(self, log_to_db: bool = True):
        self.intent_classifier = IntentClassifier()
        self.knowledge_base = KnowledgeBase.load()
        self.fraud_scorer = FraudScorer()
        self.log_to_db = log_to_db
        if log_to_db:
            initialise_database()

    def process(self, query: str, transaction: Optional[Dict] = None,
                exclude_qa_ids: Optional[Set[str]] = None) -> Dict:
        """Run the full pipeline and return a result dictionary."""
        started = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty")

        intent, confidence = self.intent_classifier.predict(query)
        sentiment = analyse_sentiment(query)

        kb = self.knowledge_base
        sources = INTENT_POLICY_SOURCES.get(intent)
        policy_hits = kb.search(query, "policy", TOP_K_POLICY, sources=sources) if sources else []
        if not policy_hits:
            policy_hits = kb.search(query, "policy", TOP_K_POLICY)
        qa_hits = kb.search(query, "qa", 3, exclude_qa_ids=exclude_qa_ids)
        ticket_hits = kb.search(query, "ticket", TOP_K_TICKETS)

        fraud_probability = self.fraud_scorer.score(transaction) if transaction else None
        risk = assess_risk(query, intent, sentiment["urgency_score"], fraud_probability)
        actions = suggest_actions(intent, risk["level"], query, risk.get("amount"))
        response = generate_response(query, intent, risk["level"], sentiment,
                                     qa_hits, policy_hits, ticket_hits)

        result = {
            "query": query, "intent": intent, "intent_confidence": round(confidence, 3),
            "sentiment": sentiment, "risk": risk, "fraud_probability": fraud_probability,
            "actions": actions, "response": response,
            "retrieved": {"policies": policy_hits, "qa": qa_hits, "tickets": ticket_hits},
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        if self.log_to_db:
            result["query_id"] = log_query(result)
        return result
