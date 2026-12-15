"""Evaluate the system on the 20 QA pairs using leave-one-out retrieval.

Metrics
-------
intent_accuracy        intent predicted vs. QA category (model also trained on the QA
                       questions in production, so use the held-out figure from train.py
                       for an unbiased number; here retrieval is leave-one-out)
policy_hit@3 / MRR     cited policy section appears among top-3 retrieved policy chunks
ticket_category@3      share of top-3 past tickets whose category matches the question
risk_accuracy          predicted risk level vs. QA risk_level
response_similarity    cosine (TF-IDF) between generated reply and gold answer, with the
                       question's own QA entry excluded from retrieval
action_coverage        share of gold action keywords present in suggested actions
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import MODEL_DIR
from src.nlp import load_qa_pairs
from src.pipeline import BankingSupportPipeline

POLICY_KEYS = {"fraud": "fraud_handling_policy.txt", "kyc": "kyc_policy.txt",
               "loan": "loan_processing_policy.txt", "refund": "refund_dispute_policy.txt"}


def parse_policy_ref(ref: str):
    """'Fraud Handling Policy §3.2, §6' -> ('fraud_handling_policy.txt', {'3','6'})."""
    lowered = ref.lower()
    source = next((v for k, v in POLICY_KEYS.items() if lowered.startswith(k)), None)
    sections = {m.split(".")[0] for m in re.findall(r"§(\d+(?:\.\d+)?)", ref)}
    return source, sections


def main() -> None:
    pipeline = BankingSupportPipeline(log_to_db=False)
    qa = load_qa_pairs()
    gold_answers = qa["answer"].tolist()
    similarity_model = TfidfVectorizer(stop_words="english").fit(
        gold_answers + [pipeline.knowledge_base.chunks[0].text])

    intent_ok, risk_ok, hits, rr, ticket_scores, sims, action_cov = [], [], [], [], [], [], []
    for row in qa.itertuples():
        result = pipeline.process(row.question, exclude_qa_ids={row.id})
        intent_ok.append(result["intent"] == row.intent)
        risk_ok.append(result["risk"]["level"] == row.risk_level)

        source, sections = parse_policy_ref(row.policy_ref)
        if source and sections:
            ranked = pipeline.knowledge_base.search(row.question, "policy", 10)
            rank = next((i + 1 for i, h in enumerate(ranked)
                         if h["source"] == source and h.get("section_no") in sections), None)
            hits.append(1.0 if rank and rank <= 3 else 0.0)
            rr.append(1.0 / rank if rank else 0.0)

        top_tickets = result["retrieved"]["tickets"]
        if top_tickets:
            from src.config import CATEGORY_TO_INTENT
            ticket_scores.append(np.mean([CATEGORY_TO_INTENT.get(t["category"]) == row.intent for t in top_tickets]))

        generated = result["response"]["text"]
        vectors = similarity_model.transform([generated, row.answer])
        sims.append(float(cosine_similarity(vectors[0], vectors[1])[0, 0]))

        keywords = [w for w in re.findall(r"[a-z]+", row.suggested_action.lower()) if len(w) > 3]
        action_text = " ".join(a["action"] + " " + a["detail"] for a in result["actions"]).lower()
        if keywords:
            action_cov.append(np.mean([k in action_text for k in keywords]))

    metrics = {
        "n_questions": len(qa),
        # Production intent model is trained on these questions, so its score here is
        # optimistic; the unbiased figure is the held-out one computed in train.py.
        "intent_accuracy_in_sample": float(np.mean(intent_ok)),
        "intent_accuracy_heldout": json.load(open(MODEL_DIR / "training_summary.json"))["intent_qa_heldout_accuracy"],
        "policy_hit_at_3": float(np.mean(hits)),
        "policy_mrr": float(np.mean(rr)),
        "ticket_category_match_at_3": float(np.mean(ticket_scores)),
        "risk_accuracy": float(np.mean(risk_ok)),
        "response_similarity_leave_one_out": float(np.mean(sims)),
        "action_keyword_coverage": float(np.mean(action_cov)),
    }
    print(json.dumps(metrics, indent=2))
    with open(MODEL_DIR / "evaluation_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)

    print("\nMisses:")
    for row, ok_i, ok_r in zip(qa.itertuples(), intent_ok, risk_ok):
        if not (ok_i and ok_r):
            print(f"  {row.id} intent_ok={ok_i} risk_ok={ok_r}  {row.question}")


if __name__ == "__main__":
    main()
