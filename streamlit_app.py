import requests
import streamlit as st

API = "https://optimix-ai.duckdns.org/optimize"
CHANNELS = ["Channel 1", "Channel 2", "Channel 3"]

st.set_page_config(page_title="OptiMix.AI", layout="centered")
st.title("OptiMix.AI")
st.caption(
    "Marketing budget allocation powered by Media Mix Modeling. "
    "Enter your total budget and get a data-driven split across channels."
)

budget = st.number_input("Total budget", min_value=0.01, value=5.28, step=0.1)

if st.button("Get allocation", type="primary"):
    with st.spinner("Optimizing..."):
        resp = requests.post(API, json={"budget": budget}, timeout=60)
    if resp.ok and resp.json().get("success"):
        st.session_state["budget"] = budget
        st.session_state["allocation"] = resp.json()["allocation"]
    else:
        st.error(f"Request failed: {resp.status_code} {resp.text}")

if "allocation" in st.session_state:
    alloc = st.session_state["allocation"]
    total = sum(alloc)
    st.subheader("Recommended allocation")
    st.bar_chart({"allocation": alloc})
    st.table(
        [
            {
                "Channel": name,
                "Allocation": round(value, 2),
                "Share": f"{value / total:.1%}" if total else "-",
            }
            for name, value in zip(CHANNELS, alloc)
        ]
    )

    st.subheader("Why this split?")
    # LLM explanation + Q&A (Dec 24): explain.py sits next to this file.
    # Optional import so the page still works before explain.py is added.
    try:
        from explain import answer, explain

        st.write(explain(st.session_state["budget"], alloc))
        question = st.text_input("Ask about this allocation")
        if question:
            st.write(answer(question, st.session_state["budget"], alloc))
    except ImportError:
        st.info("LLM explanation coming soon.")
