"""Streamlit demo UI: chat with route/cost visibility, handoffs, costs."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Cost-Aware Support Bot", page_icon="💬")
st.title("💬 Cost-Aware Support Bot")
st.caption(
    "Sample help center for the fictional product NovaDesk. "
    "Simple questions are answered from FAQ cache or a small model; "
    "complex ones go to a large LLM; sensitive cases go to a human."
)

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

ROUTE_BADGES = {
    "cache": "🟢 FAQ cache · $0",
    "small": "🔵 Small model",
    "large": "🟣 Large model",
    "handoff": "🟠 Human handoff",
}

tab_chat, tab_handoffs, tab_costs = st.tabs(["Chat", "Handoff queue", "Costs"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            for source in msg.get("sources", []):
                with st.expander(f"Source: {source['source']} ({source['score']:.2f})"):
                    st.write(source["snippet"])

    question = st.chat_input("Ask about NovaDesk (sample data)…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            resp = requests.post(
                f"{API_URL}/chat",
                json={"message": question, "session_id": st.session_state.session_id},
                timeout=120,
            )
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")
        else:
            if resp.status_code == 200:
                data = resp.json()
                st.session_state.session_id = data["session_id"]
                badge = ROUTE_BADGES.get(data["route"], data["route"])
                meta = (
                    f"{badge} · model: {data['model']} · "
                    f"cost: ${data['cost']['cost_usd']:.6f} · "
                    f"confidence: {data['confidence']:.2f} · {data['route_reason']}"
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "meta": meta,
                        "sources": data.get("sources", []),
                    }
                )
            else:
                detail = resp.json().get("detail", resp.text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"⚠️ {detail}"}
                )
        st.rerun()

    if st.button("New conversation"):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.rerun()

with tab_handoffs:
    if st.button("Refresh handoffs"):
        st.rerun()
    try:
        data = requests.get(f"{API_URL}/handoffs", timeout=30).json()
        handoffs = data.get("handoffs", [])
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
        handoffs = []
    if not handoffs:
        st.info("No handoffs yet. Ask something sensitive or uncovered in Chat.")
    for handoff in handoffs:
        with st.expander(
            f"{handoff['id']} · {handoff['status']} · {handoff['reason']}"
        ):
            for turn in handoff["history"]:
                st.markdown(f"**{turn['role']}:** {turn['content']}")
            if handoff["status"] == "open" and st.button(
                "Mark resolved", key=f"resolve-{handoff['id']}"
            ):
                requests.post(
                    f"{API_URL}/handoffs/{handoff['id']}/resolve",
                    json={"resolution_note": "Resolved from demo UI"},
                    timeout=30,
                )
                st.rerun()

with tab_costs:
    if st.button("Refresh costs"):
        st.rerun()
    try:
        summary = requests.get(f"{API_URL}/cost/summary", timeout=30).json()
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
        summary = None
    if summary:
        col1, col2, col3 = st.columns(3)
        col1.metric("Messages", summary["messages"])
        col2.metric("Total cost", f"${summary['total_cost_usd']:.6f}")
        col3.metric(
            "Always-large cost",
            f"${summary['comparison']['always_large_model_cost_usd']:.6f}",
        )
        st.metric(
            "Estimated savings from routing",
            f"${summary['comparison']['estimated_savings_usd']:.6f} "
            f"({summary['comparison']['estimated_savings_pct']}%)",
        )
        st.caption(summary["comparison"]["note"])
        st.json(summary["by_route"])
