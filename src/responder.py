"""Response generation grounded in retrieved context.

Default mode is extractive and fully offline: the reply is composed only from
retrieved QA answers and policy lines, which prevents hallucinated facts.
If ANTHROPIC_API_KEY is set and the `anthropic` package is installed, an LLM
rewrites the grounded draft; any failure falls back to the extractive reply.
"""
import os
import random
import re
from typing import Dict, List

from src.config import CATEGORY_TO_INTENT
from src.risk import INFO_TERMS, INCIDENT_TERMS

OPENERS = {
    "Fraud": "I'm sorry you're dealing with this, and thank you for reporting it quickly.",
    "Loan": "Thank you for reaching out about your loan.",
    "KYC": "Thanks for getting in touch about your KYC.",
    "Account Access": "Sorry for the trouble accessing your account.",
    "General": "Thank you for contacting us.",
}
CALM_LINE = "Your safety comes first, so we are treating this as a priority."
SAFETY_LINE = "Reminder: the bank will never ask for your OTP, PIN or CVV over phone, SMS or email."
STOPWORDS = set("the a an of to for and or in on is are be as at by with from this that it my i me you your can do what how".split())

QA_ANSWER_THRESHOLD = 0.50  # applied only to QA pairs of the same category as the intent


# Policy-cited playbook statements used when no close QA pair exists. Every fact
# below is taken verbatim in substance from the named policy section.
PLAYBOOK = {
    ("Fraud", "High"): (
        "We are blocking your card and other payment instruments right away (within 30 minutes of your request) "
        "and resetting your net banking and mobile banking credentials. Our fraud risk team has been notified. "
        "If you report within 3 working days you have zero liability; for a delay of 4-7 days your liability is limited to ₹10,000. "
        "For card-not-present fraud a provisional credit is issued within 10 working days, and the investigation is completed within 30-45 working days.",
        ["Fraud Handling Policy §3.2-3.3", "Fraud Handling Policy §4", "Fraud Handling Policy §6"]),
    ("Fraud", "Medium"): (
        "A senior agent will review your case and raise a dispute. You will get a complaint reference number and an update every 7 days. "
        "For merchant disputes a provisional credit is issued within 10 working days (amounts above ₹1,000) and the final resolution within 45 working days.",
        ["Fraud Handling Policy §5", "Refund & Dispute Resolution Policy §3"]),
    ("Fraud", "Low"): (
        "We will verify the charge and process a reversal if it is a duplicate or an unwanted subscription. "
        "Please raise the dispute within 30 days of the transaction; you will receive a complaint reference number.",
        ["Refund & Dispute Resolution Policy §3", "Fraud Handling Policy §5"]),
}


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def _policy_lines(chunks: List[Dict], query: str, max_lines: int = 2) -> List[str]:
    """Pick the policy lines that overlap most with the query (extractive)."""
    query_tokens = _tokens(query)
    scored = []
    for chunk in chunks:
        for line in chunk["text"].splitlines()[1:]:
            clean = re.sub(r"^\d+\.\d+\s+", "", line.strip(" -\t"))
            if len(clean) < 25 or clean.endswith(":"):
                continue
            overlap = len(query_tokens & _tokens(clean))
            if overlap < 2:
                continue
            scored.append((overlap + 0.5 * chunk["score"], clean, chunk["reference"]))
    scored.sort(reverse=True)
    picked, seen = [], set()
    for _, line, ref in scored:
        if line not in seen:
            picked.append(line)
            seen.add(line)
        if len(picked) >= max_lines:
            break
    if not picked and chunks:  # nothing overlapped enough: show the top section's opening lines
        body = [re.sub(r"^\d+\.\d+\s+", "", l.strip(" -\t")) for l in chunks[0]["text"].splitlines()[1:]]
        picked = [l for l in body if len(l) >= 25 and not l.endswith(":")][:max_lines]
    return picked


def generate_response(query: str, intent: str, risk_level: str, sentiment: Dict,
                      qa_matches: List[Dict], policy_matches: List[Dict],
                      ticket_matches: List[Dict]) -> Dict[str, object]:
    """Compose the customer-facing reply and list the sources used."""
    parts = [OPENERS.get(intent, OPENERS["General"])]
    if intent == "Fraud" and (risk_level == "High" or sentiment["label"] in ("Urgent", "Anxious", "Angry")):
        parts.append(CALM_LINE)
    sources: List[str] = []

    same_category = [m for m in qa_matches if CATEGORY_TO_INTENT.get(m.get("category")) == intent]
    if same_category and same_category[0]["score"] >= QA_ANSWER_THRESHOLD:
        parts.append(same_category[0]["answer"])
        sources.append(same_category[0]["reference"])
        mode = "qa_grounded"
    elif (intent, risk_level) in PLAYBOOK and not (any(t in query.lower() for t in INFO_TERMS) and not any(t in query.lower() for t in INCIDENT_TERMS)):
        text, refs = PLAYBOOK[(intent, risk_level)]
        parts.append(text)
        sources.extend(refs)
        mode = "playbook_grounded"
    elif intent == "General":
        parts.append("I can help with fraud reports, loans, KYC and account access. "
                     "For anything else, I can connect you to an agent or you can call our 24x7 helpline.")
        mode = "general"
    elif policy_matches:
        lines = _policy_lines(policy_matches, query)
        if lines:
            parts.append("Here is what our policy says:\n" + "\n".join(f"- {l.rstrip('.')}." for l in lines) + "\n")
        sources.extend(m["reference"] for m in policy_matches[:2])
        mode = "policy_grounded"
    else:
        parts.append("I could not find a specific policy for this. I'm connecting you with an agent who can help.")
        mode = "fallback"

    if intent == "Fraud":
        ref = f"CMP{random.Random(query).randint(100000, 999999)}"
        parts.append(f"Your complaint reference number is {ref}; we will update you every 7 days.")
        parts.append(SAFETY_LINE)
    if risk_level == "High" and intent != "Fraud":
        parts.append("Because this is time-sensitive, a senior agent will contact you shortly.")

    draft = " ".join(p if not p.endswith("\n") else p for p in parts)
    final = _llm_rewrite(draft, query) or draft
    return {"text": final, "mode": mode, "sources": sources}


def _llm_rewrite(draft: str, query: str):
    """Optionally polish the grounded draft with an LLM; returns None on failure."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"), max_tokens=400,
            system=("You are a bank support assistant. Rewrite the draft reply so it is warm and clear. "
                    "Use ONLY facts present in the draft. Do not add numbers, timelines or policies."),
            messages=[{"role": "user", "content": f"Customer: {query}\n\nDraft reply:\n{draft}"}])
        return message.content[0].text.strip()
    except Exception:  # noqa: BLE001 - any API/network error must fall back safely
        return None
