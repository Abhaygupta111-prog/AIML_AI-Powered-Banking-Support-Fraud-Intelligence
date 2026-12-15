# AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG)

Understands a customer's message, retrieves the relevant bank policy and similar past cases, and returns a grounded reply, a risk level and next actions for the support agent.

```
Customer query
   ↓
Intent classifier (TF-IDF + LogReg)  +  Sentiment / urgency (lexicon)
   ↓
Retriever: FAISS index over policy sections, past tickets, Q&A pairs (hybrid LSA + TF-IDF)
   ↓
Risk engine (policy §5 rules + optional transaction fraud model)  →  Action layer
   ↓
Grounded response generator (extractive; optional LLM polish)
   ↓
Streamlit dashboard  +  SQLite query log
```

## Quick start

```bash
pip install -r requirements.txt
python train.py        # trains models, builds FAISS index, creates SQLite DB
python evaluate.py     # writes models/evaluation_metrics.json
python -m pytest tests -q
streamlit run app.py
```

Everything runs offline. No API key is needed.

Optional upgrades:
- `EMBEDDING_BACKEND=sbert` (after `pip install sentence-transformers`, then re-run `train.py`) uses neural embeddings. Needs internet to download the model.
- `ANTHROPIC_API_KEY=...` (after `pip install anthropic`) lets an LLM rewrite the grounded draft more naturally. It is told to use only facts in the draft, and any API failure falls back to the offline reply.

## Project layout

| Path | Purpose |
|---|---|
| `src/nlp.py` | Intent classifier, lexicon sentiment/urgency |
| `src/rag.py` | Policy chunking by section, embeddings, FAISS index, hybrid search |
| `src/fraud_model.py` | Random-forest transaction fraud scorer |
| `src/risk.py` | High / Medium / Low rules from Fraud Policy §5 + amount extraction |
| `src/actions.py` | Policy-cited next actions (block card, escalate, SAR, chargeback ...) |
| `src/responder.py` | Grounded reply composer (QA answer → policy playbook → policy lines) |
| `src/db.py` | Normalised SQLite schema, indexes, query log, paginated reads |
| `src/pipeline.py` | End-to-end orchestration |
| `app.py` | Streamlit UI: Assistant, Query history, Data explorer, Metrics |
| `train.py`, `evaluate.py`, `tests/` | Training, evaluation, unit tests |
| `data/` | The provided datasets and policy files |

## Database

SQLite (`banking_support.db`), normalised with lookup tables `intents` and `risk_levels`, plus `support_tickets`, `transactions`, `query_log` and `query_log_actions` (one-to-many). Indexes cover category, risk, fraud label, account, timestamp and foreign keys. Back it up by copying the `.db` file.

## Results (run `train.py` and `evaluate.py` to reproduce)

| Metric | Value | How to read it |
|---|---|---|
| Intent accuracy, held-out split of unique texts | 0.81 | Realistic estimate; the tickets contain only 66 unique texts |
| Intent accuracy on the 20 QA questions (held out) | 1.00 | Tiny sample (n=20), treat as indicative only |
| Policy retrieval hit@3 / MRR | 0.69 / 0.65 | Cited policy section found in top 3 for 11 of 16 questions with a section reference |
| Past-ticket category match@3 | 0.82 | |
| Risk accuracy on QA | 1.00 | Optimistic: rules were tuned while looking at these 20 items |
| Response similarity to gold answer (leave-one-out) | 0.17 | Low by design: the question's own QA entry is hidden, so replies come from policy text, not the gold answer |
| Fraud model ROC-AUC | 1.00 | **Not meaningful**, see below |

## Dataset findings you should mention in your evaluation

1. **Transaction data is perfectly separable.** `is_international`, `city`, `merchant_category` and `transaction_type` each split fraud from legitimate rows with no overlap (for example every Dubai, London and New York row is fraud, every Credit Card row is legitimate). Even the behavioural-only model scores 1.0. The model is useful as a pipeline component, but the score says nothing about real-world fraud detection.
2. **Ticket sentiment labels are random.** The same query text appears with all six sentiments, so a trained sentiment model would be noise. Sentiment uses a transparent lexicon instead.
3. **Tickets have only 66 unique queries.** Intent metrics on the raw tickets would be inflated, so duplicates are removed and extra paraphrases and General queries were added in `src/nlp.py`.
4. **Risk definitions conflict slightly.** Policy §5 says an amount under ₹10,000 is Low, but the project brief flags a ₹10,000 unauthorized debit as High. The engine treats any unauthorized-debit claim as High at triage, and keeps Low for duplicate-charge and subscription disputes.

## Known limitations

- Retrieval is lexical-semantic (LSA), so paraphrases with no shared words can miss. Switching to SBERT embeddings is the main upgrade.
- Replies are extractive and template-grounded. They are safe but less fluent than an LLM; use the optional LLM polish for that.
- Account Access has no dedicated policy file; those answers rely on the QA pairs.
- All data is synthetic. Do not use for real customer decisions.

## Demo walkthrough

1. Start the app and pick "I see a transaction of ₹10,000 I didn't make": High risk, block card, reset credentials, escalate to fraud team, with policy citations.
2. Open "attach a transaction" and add amount ₹45,000, hour 3, all three flags: the fraud-model score appears and raises the risk.
3. Try "What is the status of my home loan application?": Low risk, answer drawn from the loan policy.
4. Visit Query history (filter by risk), Data explorer (paginated) and Metrics.
