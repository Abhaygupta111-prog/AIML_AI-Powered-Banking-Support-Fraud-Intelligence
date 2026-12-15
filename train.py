"""Train all models and build the vector index + database. Run once: python train.py"""
import json

from src.config import MODEL_DIR
from src.db import initialise_database
from src.fraud_model import train_fraud_model
from src.nlp import train_intent_model
from src.rag import KnowledgeBase


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    print("== Intent classifier ==")
    intent = train_intent_model()
    print(f"split accuracy: {intent['split_accuracy']:.3f}   "
          f"QA held-out accuracy: {intent['qa_heldout_accuracy']:.3f}   "
          f"unique train texts: {intent['n_train_texts']}")
    print(intent["report"])

    print("== Fraud model ==")
    fraud = train_fraud_model()
    print(f"ROC-AUC {fraud['metrics']['roc_auc']:.3f}  PR-AUC {fraud['metrics']['pr_auc']:.3f}")
    print(fraud["metrics"]["report"])
    print(f"(with leaky categorical columns: ROC-AUC {fraud['metrics_with_leak']['roc_auc']:.3f})")
    print("top features:", fraud["top_features"])

    print("== Knowledge base ==")
    kb = KnowledgeBase()
    kb.build()
    kb.save()
    kinds = {}
    for chunk in kb.chunks:
        kinds[chunk.kind] = kinds.get(chunk.kind, 0) + 1
    print("indexed chunks:", kinds)

    print("== Database ==")
    initialise_database()
    print("database ready")

    with open(MODEL_DIR / "training_summary.json", "w") as handle:
        json.dump({"intent_split_accuracy": intent["split_accuracy"],
                   "intent_qa_heldout_accuracy": intent["qa_heldout_accuracy"],
                   "fraud_roc_auc": fraud["metrics"]["roc_auc"],
                   "fraud_pr_auc": fraud["metrics"]["pr_auc"],
                   "fraud_roc_auc_with_leak": fraud["metrics_with_leak"]["roc_auc"]}, handle, indent=2)


if __name__ == "__main__":
    main()
