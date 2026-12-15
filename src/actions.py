"""Action layer: map intent + risk to concrete next steps for agents."""
from typing import Dict, List, Optional

CARD_TERMS = ["card", "atm", "pos", "debit", "credit"]


def suggest_actions(intent: str, risk_level: str, query: str,
                    amount: Optional[float] = None) -> List[Dict[str, str]]:
    """Return an ordered list of {action, priority, detail, policy_ref}."""
    text = query.lower()
    actions: List[Dict[str, str]] = []

    def add(action, priority, detail, ref=""):
        actions.append({"action": action, "priority": priority, "detail": detail, "policy_ref": ref})

    if intent == "Fraud":
        if risk_level == "High":
            add("Block all payment instruments", "Immediate",
                "Block card/UPI/net banking within 30 minutes of request.", "Fraud Policy §4.2, §6.1")
            add("Reset credentials", "Immediate",
                "Reset net banking and mobile banking credentials.", "Fraud Policy §6.2")
            add("Escalate to fraud risk team", "Within 1 hour",
                "Notify fraud risk team and acknowledge customer within 1 working hour.", "Fraud Policy §6.3, §4.1")
            if any(t in text for t in CARD_TERMS):
                add("Initiate chargeback", "Within 24 hours",
                    "File chargeback with the acquiring bank for card fraud.", "Fraud Policy §6.6")
            if any(t in text for t in ["multiple", "skimm", "stolen", "sim swap", "phishing", "vishing"]):
                add("Advise FIR / dispatch new card", "Same day",
                    "Advise customer to file an FIR; dispatch replacement card.", "QA004, QA003")
            if amount and amount > 500_000:
                add("File SAR with FIU-IND", "Compliance", "Amount exceeds ₹5 lakh.", "Fraud Policy §6.4")
            if amount and amount > 10_000_000:
                add("Report to RBI within 24 hours", "Compliance", "Fraud above ₹1 crore.", "Fraud Policy §9.2")
        elif risk_level == "Medium":
            add("Raise dispute and assign senior agent", "Same day",
                "Senior agent review; raise dispute with complaint reference.", "Fraud Policy §5, Refund Policy §5.2")
            add("Provide complaint reference number", "Immediate", "Share a unique reference and update every 7 days.", "Fraud Policy §8.2, §8.3")
        else:
            add("Standard agent handling", "Standard", "Verify duplicate/subscription charge and process reversal.", "Fraud Policy §5, Refund Policy §3")
            add("Provide complaint reference number", "Immediate", "Share a unique reference number.", "Fraud Policy §8.2")
        add("Preserve logs", "Compliance", "Retain transaction logs and records for 7 years.", "Fraud Policy §6.5")
    elif intent == "Loan":
        if risk_level == "High":
            add("Initiate restructuring request", "Same day", "Collect employment separation proof; evaluate EMI moratorium.", "Loan Policy §8, QA010")
            add("Connect to relationship manager", "Same day", "Warm transfer to RM for hardship assessment.")
        elif risk_level == "Medium":
            add("Check application / EMI status", "Within 1 day", "Verify status in loan system and respond with timeline.", "Loan Policy §4")
            add("Escalate if SLA breached", "Conditional", "Escalate to Level 2 nodal officer if unresolved in 5 working days.", "Loan Policy §8")
        else:
            add("Share eligibility / document checklist", "Standard", "Send product eligibility, rates and documents.", "Loan Policy §2, §3")
    elif intent == "KYC":
        if risk_level == "Medium":
            add("Check document verification status", "Within 48 hours", "Escalate if pending > 48 hours.", "KYC Policy §6, QA011")
            add("Request missing documents", "Standard", "Ask for Aadhaar/PAN or correction documents.", "KYC Policy §2.1")
        else:
            add("Share KYC document checklist", "Standard", "Send OVD list by account type.", "KYC Policy §2.1")
        if "video" in text or "v-cip" in text:
            add("Re-send V-CIP link", "Standard", "Fallback: branch visit for physical KYC.", "KYC Policy §5")
    elif intent == "Account Access":
        if any(t in text for t in ["password", "locked", "login", "pin", "ipin", "access"]):
            add("Guide credential reset", "Standard", "IPIN via ATM, IVR or branch with ID proof.", "QA015")
        else:
            add("Trace transaction / escalate to operations", "Standard", "Trace NEFT/RTGS/cheque status.", "QA016")
    else:
        add("Provide general information", "Standard", "Answer from FAQs; offer to connect to an agent.")
    return actions
