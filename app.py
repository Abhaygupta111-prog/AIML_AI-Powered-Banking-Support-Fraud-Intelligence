"""Streamlit dashboard: Banking Support & Fraud Intelligence. Run: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src.config import MODEL_DIR
from src.db import count_rows, fetch_query_log, fetch_table_page
from src.pipeline import BankingSupportPipeline

st.set_page_config(page_title="Banking Support & Fraud Intelligence", page_icon="🏦", layout="wide")

RISK_STYLE = {"High": ("🔴", "#c62828"), "Medium": ("🟠", "#ef6c00"), "Low": ("🟢", "#2e7d32")}
EXAMPLES = [
    "I see a transaction of ₹10,000 I didn't make",
    "URGENT!! someone hacked my account and took ₹2 lakh",
    "I got a call asking for my CVV",
    "What is the status of my home loan application?",
    "I lost my job. Can I pause my loan EMIs?",
    "My KYC documents are submitted but account is restricted",
    "I'm locked out of my net banking",
]


@st.cache_resource(show_spinner="Loading models and knowledge base...")
def load_pipeline() -> BankingSupportPipeline:
    return BankingSupportPipeline(log_to_db=True)


def risk_badge(level: str) -> str:
    icon, colour = RISK_STYLE[level]
    return (f"<div style='padding:14px;border-radius:10px;background:{colour};color:white;"
            f"text-align:center;font-size:22px;font-weight:700'>{icon} {level.upper()} RISK</div>")


def render_result(result: dict) -> None:
    left, mid, right = st.columns([1, 1, 1])
    left.markdown(risk_badge(result["risk"]["level"]), unsafe_allow_html=True)
    mid.metric("Intent", result["intent"], f"{result['intent_confidence']:.0%} confidence", delta_color="off")
    right.metric("Sentiment", result["sentiment"]["label"], f"urgency {result['sentiment']['urgency_score']:.2f}", delta_color="off")

    st.subheader("Suggested response")
    st.info(result["response"]["text"])
    st.caption(f"Mode: {result['response']['mode']}  |  Sources: {', '.join(result['response']['sources']) or 'n/a'}  |  {result['latency_ms']} ms")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Next actions")
        for item in result["actions"]:
            st.markdown(f"**{item['action']}** · _{item['priority']}_  \n{item['detail']}  \n`{item['policy_ref']}`" if item["policy_ref"]
                        else f"**{item['action']}** · _{item['priority']}_  \n{item['detail']}")
        st.subheader("Why this risk level")
        for reason in result["risk"]["reasons"]:
            st.write(f"- {reason}")
        if result["fraud_probability"] is not None:
            st.metric("Transaction fraud-model score", f"{result['fraud_probability']:.0%}")
    with col_b:
        st.subheader("Retrieved context")
        with st.expander("Policy sections", expanded=True):
            for hit in result["retrieved"]["policies"]:
                st.markdown(f"**{hit['reference']}** (score {hit['score']:.2f})")
                st.text(hit["text"][:600])
        with st.expander("Similar past tickets"):
            for hit in result["retrieved"]["tickets"]:
                st.markdown(f"**{hit['reference']}** · {hit['category']} · {hit['risk_level']} (score {hit['score']:.2f})")
                st.write(f"Query: {hit['text']}")
                st.caption(f"Resolution: {hit['resolution']}")
        with st.expander("Similar Q&A"):
            for hit in result["retrieved"]["qa"]:
                st.markdown(f"**{hit['reference']}** (score {hit['score']:.2f})")
                st.write(hit["text"])


def page_assistant(pipeline: BankingSupportPipeline) -> None:
    st.title("🏦 Banking Support & Fraud Intelligence")
    st.caption("Intent + sentiment → RAG retrieval (FAISS) → risk score → suggested response and actions")
    st.session_state.setdefault("query_text", "")
    choice = st.selectbox("Try an example", [""] + EXAMPLES)
    if choice:
        st.session_state["query_text"] = choice
    query = st.text_area("Customer query", key="query_text", height=90, placeholder="Type the customer's message...")

    with st.expander("Optional: attach a transaction for fraud scoring"):
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Amount (₹)", min_value=0.0, value=0.0, step=500.0)
        hour = c2.slider("Hour of day", 0, 23, 12)
        velocity = c3.checkbox("Velocity flag (unusual frequency)")
        geo = c1.checkbox("Geo anomaly flag")
        high_amount = c2.checkbox("High-amount flag")
        attach = c3.checkbox("Use this transaction", value=False)

    if st.button("Analyse", type="primary", disabled=not query.strip()):
        transaction = None
        if attach:
            transaction = {"amount_inr": amount, "hour_of_day": hour,
                           "velocity_flag": "Yes" if velocity else "No",
                           "geo_anomaly_flag": "Yes" if geo else "No",
                           "high_amount_flag": "Yes" if high_amount else "No"}
        try:
            st.session_state["result"] = pipeline.process(query, transaction)
        except Exception as err:  # noqa: BLE001 - show any failure to the agent, never crash the UI
            st.error(f"Could not process the query: {err}")
    if "result" in st.session_state:
        render_result(st.session_state["result"])


def page_history() -> None:
    st.title("Query history")
    risk = st.selectbox("Filter by risk", ["All", "High", "Medium", "Low"])
    page_size = st.selectbox("Rows per page", [10, 20, 50], index=1)
    total = count_rows("query_log")
    pages = max(1, -(-total // page_size))
    page = st.number_input("Page", 1, pages, 1)
    frame = fetch_query_log(page_size, (page - 1) * page_size, risk)
    st.caption(f"{total} queries logged")
    st.dataframe(frame, width="stretch", hide_index=True)


def page_data_explorer() -> None:
    st.title("Data explorer")
    table = st.radio("Dataset", ["support_tickets", "transactions"], horizontal=True)
    where, params = "", ()
    if table == "transactions":
        label = st.selectbox("Fraud label", ["All", "Fraud (1)", "Legitimate (0)"])
        if label != "All":
            where, params = "WHERE fraud_label = ?", (1 if label.startswith("Fraud") else 0,)
    else:
        category = st.selectbox("Category", ["All", "Fraud/Unauthorized", "Loan", "KYC", "Account Access"])
        if category != "All":
            where, params = "WHERE category = ?", (category,)
    page_size = 25
    total = count_rows(table, where, params)
    page = st.number_input("Page", 1, max(1, -(-total // page_size)), 1)
    st.caption(f"{total} rows")
    st.dataframe(fetch_table_page(table, page_size, (page - 1) * page_size, where, params),
                 width="stretch", hide_index=True)


def page_metrics() -> None:
    st.title("Model & retrieval metrics")
    evaluation = MODEL_DIR / "evaluation_metrics.json"
    training = MODEL_DIR / "training_summary.json"
    if not evaluation.exists() or not training.exists():
        st.warning("Run `python train.py` and `python evaluate.py` to generate metrics.")
        return
    ev, tr = json.loads(evaluation.read_text()), json.loads(training.read_text())
    c = st.columns(4)
    c[0].metric("Intent accuracy (held-out QA)", f"{ev['intent_accuracy_heldout']:.0%}")
    c[1].metric("Policy retrieval hit@3", f"{ev['policy_hit_at_3']:.0%}")
    c[2].metric("Policy MRR", f"{ev['policy_mrr']:.2f}")
    c[3].metric("Risk accuracy (QA)", f"{ev['risk_accuracy']:.0%}")
    c = st.columns(4)
    c[0].metric("Ticket category match@3", f"{ev['ticket_category_match_at_3']:.0%}")
    c[1].metric("Response similarity (leave-one-out)", f"{ev['response_similarity_leave_one_out']:.2f}")
    c[2].metric("Action keyword coverage", f"{ev['action_keyword_coverage']:.0%}")
    c[3].metric("Fraud model ROC-AUC", f"{tr['fraud_roc_auc']:.3f}")
    st.info("Caveats: the QA set has only 20 items, and the transaction dataset is synthetic and perfectly "
            "separable, so the fraud model's near-perfect score does not predict real-world performance. "
            "Risk rules were tuned while looking at these same QA items, so that figure is optimistic.")
    st.json(ev)


def main() -> None:
    try:
        pipeline = load_pipeline()
    except RuntimeError as err:
        st.error(str(err))
        st.stop()
    page = st.sidebar.radio("Navigate", ["Assistant", "Query history", "Data explorer", "Metrics"])
    st.sidebar.caption("Synthetic data only. Not for real customer decisions.")
    {"Assistant": lambda: page_assistant(pipeline), "Query history": page_history,
     "Data explorer": page_data_explorer, "Metrics": page_metrics}[page]()


main()
