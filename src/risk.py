"""Risk classification: rules derived from Fraud Handling Policy §5 + ML score."""
import re
from typing import Dict, Optional

LEVELS = ["Low", "Medium", "High"]

HIGH_FRAUD_TERMS = [
    "didn't make", "did not make", "never made", "not made by me", "unauthorized",
    "unauthorised", "never authorised", "never authorized", "did not authorise",
    "i did not authorize", "hacked", "compromised", "stolen", "stranger", "scam",
    "phishing", "vishing", "cvv", "otp", "sim swap", "skimm", "multiple", "never requested",
    "don't recognize", "don't recognise", "unknown merchant", "unknown", "misusing",
    "fraud", "withdrawal of", "i'm in", "debited", "never signed",
]
SIM_SWAP_TERMS = ["sim swap", "sim card", "otp i didn't", "otp i did not", "never requested",
                  "didn't request", "did not request", "unrequested"]
TAKEOVER_TERMS = ["hacked", "compromised", "account takeover", "someone logged", "password changed"]
MULTIPLE_TERMS = ["multiple", "several", "many transactions", "small transactions", "repeated"]
DUPLICATE_TERMS = ["duplicate", "charged twice", "deducted twice", "double charge"]
SUBSCRIPTION_TERMS = ["subscription", "never signed up", "recurring"]
INFO_TERMS = ["timeline", "process", "how long", "investigation take", "status of my", "what is the process", "update on my", "how does"]
INCIDENT_TERMS = ["didn't make", "did not make", "never made", "hacked", "stolen", "multiple", "otp", "cvv", "skimm", "phishing", "vishing", "sim swap", "withdrawal of", "compromised"]
MERCHANT_DISPUTE_TERMS = ["merchant", "goods not received", "service not received", "refund not received"]
HARDSHIP_TERMS = ["lost my job", "job loss", "restructure", "restructuring", "moratorium",
                  "emi holiday", "can't pay", "cannot pay", "financial hardship", "pause my"]
INTERNATIONAL_TERMS = ["international", "overseas", "abroad", "foreign", "cross-border", "usd", "dollar"]

AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(k|lakh|lakhs|lac|l|crore|cr)?"
    r"|([\d,]+(?:\.\d+)?)\s*(k|lakh|lakhs|lac|crore)\b", re.IGNORECASE)
MULTIPLIERS = {"k": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "l": 1e5,
               "crore": 1e7, "cr": 1e7}


def extract_amount(text: str) -> Optional[float]:
    """Pull the largest rupee amount mentioned (₹10,000 / Rs 5k / 2 lakh)."""
    amounts = []
    for match in AMOUNT_RE.finditer(text):
        number = match.group(1) or match.group(3)
        unit = (match.group(2) or match.group(4) or "").lower()
        try:
            value = float(number.replace(",", ""))
        except (ValueError, AttributeError):
            continue
        amounts.append(value * MULTIPLIERS.get(unit, 1))
    return max(amounts) if amounts else None


def _has(text: str, terms) -> bool:
    return any(term in text for term in terms)


def _raise(level: str, minimum: str) -> str:
    return LEVELS[max(LEVELS.index(level), LEVELS.index(minimum))]


def assess_risk(query: str, intent: str, urgency_score: float,
                fraud_probability: Optional[float] = None) -> Dict[str, object]:
    """Return {level, score, reasons} for a query.

    Policy §5: amount > ₹50,000, multiple fraudulent transactions, SIM swap /
    phishing, cross-border and account takeover are High. An unauthorized-debit
    claim of any size is treated as High-priority at triage (the project brief's
    sample workflow flags ₹10,000 as High); duplicate-charge and subscription
    disputes under ₹10,000 stay Low per policy.
    """
    text = query.lower()
    amount = extract_amount(query)
    reasons = []
    level = "Low"

    if intent == "Fraud":
        if _has(text, DUPLICATE_TERMS + SUBSCRIPTION_TERMS) and not _has(text, ["unauthorized", "unauthorised", "didn't make", "did not make"]):
            level = "Low"
            reasons.append("Duplicate/subscription dispute (policy §5 Low)")
            if amount and amount >= 10_000:
                level = "Medium"
                reasons.append(f"Amount ₹{amount:,.0f} ≥ ₹10,000 (policy §5 Medium)")
        elif _has(text, INFO_TERMS) and not _has(text, INCIDENT_TERMS):
            level = "Medium"
            reasons.append("Fraud process / status enquiry (no new incident reported)")
        elif _has(text, ["unknown merchant", "unknown vendor", "by an unknown", "merchant"]) and not _has(text, INCIDENT_TERMS):
            level = "Medium"
            reasons.append("Merchant dispute (policy §5 Medium)")
        else:
            level = "High"
            reasons.append("Unauthorized/suspicious activity reported")
        if amount and amount > 50_000:
            level = "High"
            reasons.append(f"Amount ₹{amount:,.0f} > ₹50,000 (policy §5 High)")
        if _has(text, MULTIPLE_TERMS):
            level = "High"
            reasons.append("Multiple fraudulent transactions (policy §5 High)")
        if _has(text, SIM_SWAP_TERMS):
            level = "High"
            reasons.append("Suspected SIM swap / phishing (policy §5 High)")
        if _has(text, TAKEOVER_TERMS):
            level = "High"
            reasons.append("Possible account takeover (policy §5 High)")
        if _has(text, INTERNATIONAL_TERMS):
            level = "High"
            reasons.append("Cross-border transaction (policy §5 High)")
    elif intent == "Loan":
        if _has(text, HARDSHIP_TERMS):
            level = "High"
            reasons.append("Financial hardship / restructuring request")
        elif _has(text, ["twice", "pending", "weeks ago", "higher than agreed"]):
            level = "Medium"
            reasons.append("Loan servicing issue needing agent follow-up")
        else:
            reasons.append("General loan enquiry")
    elif intent == "KYC":
        if _has(text, ["restricted", "frozen", "freeze", "blocked", "pending", "mismatch", "don't match", "do not match", "incomplete", "expiring", "verification is failing"]):
            level = "Medium"
            reasons.append("KYC issue is restricting account (KYC policy §6)")
        else:
            reasons.append("KYC information request")
    elif intent == "Account Access":
        if _has(text, ["cannot access", "can't access", "unable", "locked", "blocked", "bounced", "returned", "not credited", "delayed"]):
            level = "Medium" if _has(text, ["bounced", "returned", "not credited", "matured"]) else "Low"
        reasons.append("Account access / operations query")
    else:
        reasons.append("General enquiry")

    if urgency_score >= 0.6 and level != "High":
        level = LEVELS[LEVELS.index(level) + 1]
        reasons.append(f"Customer urgency {urgency_score:.2f} raises priority")

    if fraud_probability is not None:
        if fraud_probability >= 0.7:
            level = "High"
            reasons.append(f"Transaction fraud model score {fraud_probability:.0%}")
        elif fraud_probability >= 0.4:
            level = _raise(level, "Medium")
            reasons.append(f"Transaction fraud model score {fraud_probability:.0%}")

    score = {"Low": 0.2, "Medium": 0.55, "High": 0.9}[level]
    return {"level": level, "score": score, "amount": amount, "reasons": reasons}
