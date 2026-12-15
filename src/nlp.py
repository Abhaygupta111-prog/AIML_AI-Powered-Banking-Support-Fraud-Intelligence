"""NLP layer: intent classification and sentiment/urgency detection."""
import json
import re
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline, FeatureUnion

from src.config import (CATEGORY_TO_INTENT, MODEL_DIR, QA_PAIRS_JSON,
                        RANDOM_SEED, TICKETS_CSV)

INTENT_MODEL_PATH = MODEL_DIR / "intent_model.joblib"

# Hand-written General-intent examples (greetings, branch info, thanks, etc.)
GENERAL_QUERIES = [
    "What are your branch timings?", "Hello", "Hi there", "Thank you for your help",
    "Where is the nearest ATM?", "How do I contact customer care?",
    "What is the bank's customer care number?", "Good morning",
    "What are the savings account interest rates?", "Do you offer locker facilities?",
    "Can I get a passbook update?", "How do I download my account statement?",
    "What are the bank holidays this month?", "Tell me about your credit card offers",
    "How do I open a fixed deposit?", "What is the IFSC code of my branch?",
    "Is the bank open on Saturday?", "How do I give feedback about the service?",
    "What mobile app features are available?", "Can you tell me about your services?",
    "Do you have a recurring deposit scheme?", "Who is my relationship manager?",
    "I want to update my email address", "How can I register for SMS alerts?",
    "What is the minimum balance for a savings account?", "Help",
]

# Extra paraphrased training queries so the classifier sees more than 66 templates.
AUGMENTED_QUERIES = {
    "Fraud": [
        "Someone hacked my account and took money", "I did not authorise this debit",
        "Money was withdrawn from my card and I was not there",
        "A stranger called asking for my OTP", "My card got skimmed I think",
        "There is a suspicious charge on my statement", "I lost my debit card and see transactions",
        "I got a phishing SMS and clicked the link", "Unknown UPI collect request debited me",
        "Fraudulent transaction on my credit card", "What is the chargeback process timeline?",
        "How do I dispute a card transaction", "Refund for a failed UPI payment that was debited",
        "ATM did not dispense cash but account was debited", "How long does a refund take after a dispute", "Block my card someone is misusing it",
        "I think my account is compromised", "Chargeback for a transaction I never made",
        "Scammer tricked me into sharing my CVV", "Dispute a charge from a merchant I never used",
    ],
    "Loan": [
        "When will my loan be disbursed", "What documents are needed for a car loan",
        "Can I prepay part of my home loan", "My EMI amount is wrong",
        "Check eligibility for a personal loan", "What is the interest rate on education loan",
        "Loan sanction letter not received", "How can I reduce my EMI",
        "I need a moratorium on my loan payments", "Status of my business loan application",
        "Why was my loan declined", "Home loan tenure extension request",
        "What CIBIL score do I need to borrow", "Request for no dues certificate after loan closure",
        "Loan foreclosure charges",
    ],
    "KYC": [
        "My KYC is pending and account is blocked", "Update my address in KYC",
        "Video verification failed again", "How do I link Aadhaar to my account",
        "PAN card not verified", "Re-KYC notification received what to do",
        "My account is restricted because of KYC", "Upload KYC documents online",
        "Name mismatch between PAN and Aadhaar", "What ID proof is accepted for KYC",
        "Dormant account reactivation KYC", "Submit Form 60 for KYC",
        "Why is my account frozen for documents", "NRI KYC requirements",
        "KYC expired how to renew",
    ],
    "Account Access": [
        "I forgot my net banking password", "Mobile app login not working",
        "My ATM PIN is blocked", "Unable to log in to internet banking",
        "Reset my debit card PIN", "Account locked after wrong password attempts",
        "I cannot access my account", "Cheque book request status",
        "NEFT transfer is delayed", "My salary is not credited yet",
        "Fixed deposit maturity amount not received", "Why is my cheque bounced",
        "Update mobile number for OTP", "App says user blocked",
        "Reset my IPIN", "Joint account opening process",
    ],
}


def _build_training_frame() -> pd.DataFrame:
    """Combine tickets, augmented queries and general queries into one frame."""
    tickets = pd.read_csv(TICKETS_CSV)
    tickets["intent"] = tickets["category"].map(CATEGORY_TO_INTENT)
    # Tickets only contain ~66 unique texts; de-duplicate to avoid inflated metrics.
    tickets = tickets.drop_duplicates(subset="query_text")
    frame = tickets[["query_text", "intent"]].rename(columns={"query_text": "text"})
    frame["text"] = frame["text"].str.replace(r"₹[\d,]+", "₹AMT", regex=True)

    rows = [{"text": q, "intent": k} for k, qs in AUGMENTED_QUERIES.items() for q in qs]
    rows += [{"text": q, "intent": "General"} for q in GENERAL_QUERIES]
    frame = pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)
    return frame.drop_duplicates(subset="text").reset_index(drop=True)


def load_qa_pairs() -> pd.DataFrame:
    """Load the structured Q&A pairs used as a held-out evaluation set."""
    with open(QA_PAIRS_JSON, encoding="utf-8") as handle:
        frame = pd.DataFrame(json.load(handle))
    frame["intent"] = frame["category"].map(CATEGORY_TO_INTENT)
    return frame


def _make_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    classifier = LogisticRegression(max_iter=2000, C=10, class_weight="balanced")
    return Pipeline([("features", features), ("clf", classifier)])


def train_intent_model() -> Dict[str, float]:
    """Train the intent classifier, evaluate it honestly, and save it.

    Evaluation uses (a) a stratified split of de-duplicated training texts and
    (b) the 20 QA pairs, which are never used for training in this evaluation.
    The saved production model is retrained on everything, QA pairs included.
    """
    frame = _build_training_frame()
    qa_frame = load_qa_pairs()

    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"], frame["intent"], test_size=0.25,
        random_state=RANDOM_SEED, stratify=frame["intent"])
    model = _make_pipeline().fit(x_train, y_train)
    split_acc = accuracy_score(y_test, model.predict(x_test))

    qa_model = _make_pipeline().fit(frame["text"], frame["intent"])
    qa_pred = qa_model.predict(qa_frame["question"])
    qa_acc = accuracy_score(qa_frame["intent"], qa_pred)
    report = classification_report(y_test, model.predict(x_test), zero_division=0)

    final_frame = pd.concat([
        frame, qa_frame.rename(columns={"question": "text"})[["text", "intent"]]
    ], ignore_index=True)
    final_model = _make_pipeline().fit(final_frame["text"], final_frame["intent"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, INTENT_MODEL_PATH)
    return {"split_accuracy": split_acc, "qa_heldout_accuracy": qa_acc,
            "n_train_texts": len(frame), "report": report}


class IntentClassifier:
    """Wrapper around the trained intent model with a confidence fallback."""

    def __init__(self, min_confidence: float = 0.35):
        self.min_confidence = min_confidence
        try:
            self.model = joblib.load(INTENT_MODEL_PATH)
        except FileNotFoundError as err:
            raise RuntimeError("Intent model missing. Run `python train.py` first.") from err

    def predict(self, text: str) -> Tuple[str, float]:
        """Return (intent, confidence). Low-confidence queries become General."""
        probabilities = self.model.predict_proba([text])[0]
        best = probabilities.argmax()
        intent, confidence = self.model.classes_[best], float(probabilities[best])
        if confidence < self.min_confidence:
            return "General", confidence
        return str(intent), confidence


# ---------------------------------------------------------------- sentiment --
URGENCY_TERMS = [
    "immediately", "urgent", "urgently", "asap", "right now", "emergency", "quickly",
    "at once", "help", "now", "stolen", "hacked", "didn't make", "did not make",
    "never made", "never authorised", "never authorized", "unauthorized",
    "unauthorised", "not me", "scam", "fraud",
]
FRUSTRATION_TERMS = [
    "frustrated", "angry", "ridiculous", "unacceptable", "worst", "terrible",
    "fed up", "useless", "again", "still", "third time", "no response",
    "nobody", "waiting", "weeks", "pathetic", "disgusting", "cheated",
]
ANXIETY_TERMS = ["worried", "scared", "afraid", "anxious", "panic", "nervous", "concerned"]
CONFUSION_TERMS = ["confused", "don't understand", "not sure", "unclear", "why", "what does"]


def _count_hits(text: str, terms: List[str]) -> int:
    lowered = text.lower()
    return sum(1 for term in terms if re.search(r"\b" + re.escape(term) + r"\b", lowered))


def analyse_sentiment(text: str) -> Dict[str, object]:
    """Lexicon-based sentiment with an urgency score in [0, 1].

    The ticket dataset's sentiment labels are not predictable from query text
    (identical texts carry different labels), so a trained model would be noise.
    A transparent lexicon approach is used instead.
    """
    urgency_hits = _count_hits(text, URGENCY_TERMS)
    frustration_hits = _count_hits(text, FRUSTRATION_TERMS)
    anxiety_hits = _count_hits(text, ANXIETY_TERMS)
    confusion_hits = _count_hits(text, CONFUSION_TERMS)
    shouting = 1 if sum(c.isupper() for c in text) > 0.5 * max(1, sum(c.isalpha() for c in text)) and len(text) > 8 else 0
    exclaim = min(text.count("!"), 3)

    scores = {
        "Urgent": urgency_hits + 0.5 * exclaim,
        "Frustrated": frustration_hits + shouting + 0.5 * exclaim,
        "Anxious": anxiety_hits,
        "Confused": confusion_hits,
    }
    label = max(scores, key=scores.get) if max(scores.values()) > 0 else "Neutral"
    urgency_score = min(1.0, 0.3 * urgency_hits + 0.2 * frustration_hits
                        + 0.15 * anxiety_hits + 0.1 * exclaim + 0.2 * shouting)
    return {"label": label, "urgency_score": round(urgency_score, 2)}
