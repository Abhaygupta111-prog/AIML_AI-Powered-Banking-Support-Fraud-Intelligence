"""Central configuration: paths and constants shared across modules."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "banking_support.db"

TICKETS_CSV = DATA_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV = DATA_DIR / "02_transactions.csv"
QA_PAIRS_JSON = DATA_DIR / "04_qa_pairs.json"
POLICY_FILES = [
    DATA_DIR / "fraud_handling_policy.txt",
    DATA_DIR / "kyc_policy.txt",
    DATA_DIR / "loan_processing_policy.txt",
    DATA_DIR / "refund_dispute_policy.txt",
]

INTENT_LABELS = ["Fraud", "Loan", "KYC", "Account Access", "General"]
# Map dataset category names onto the intent labels used by the system.
CATEGORY_TO_INTENT = {
    "Fraud/Unauthorized": "Fraud",
    "Fraud": "Fraud",
    "Loan": "Loan",
    "KYC": "KYC",
    "Account Access": "Account Access",
}

RANDOM_SEED = 42
TOP_K_POLICY = 3
TOP_K_TICKETS = 3
