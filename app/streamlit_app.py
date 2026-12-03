import random

import streamlit as st

# label + color for each source_type
BADGES = {
    "official": ":green[Official]",
    "peer_reviewed": ":blue[Peer-reviewed]",
    "community": ":orange[Community]",
}

# fake answers in the DECISIONS.md section 8 format
# TODO: replace with Benny's real function
FAKE_ANSWERS = [
    {
        "answer": "Water on the surface keeps the steak near 100 °C, so browning is slow [1]. "
                  "Pat it dry with paper towels before searing [2].",
        "citations": [
            {"n": 1, "chunk_id": "PMC0000001_results_c0",
             "url": "https://europepmc.org/article/PMC/PMC0000001",
             "source_type": "peer_reviewed",
             "passage": "Fake passage: surface water limits the meat temperature to about 100 °C ..."},
            {"n": 2, "chunk_id": "sa_6886_c0",
             "url": "https://cooking.stackexchange.com/a/6886",
             "source_type": "community",
             "passage": "Fake passage: always dry the steak with paper towels first ..."},
        ],
        "flags": [],
        "quip": "",
        "latency_ms": {"retrieve": 120, "rerank": 0, "generate": 4300},
    },
    {
        "answer": "Cook chicken to 165 °F (74 °C) [1]. Rest it for 15 minutes.",
        "citations": [
            {"n": 1, "chunk_id": "usda_0001_c0",
             "url": "https://www.fsis.usda.gov/",
             "source_type": "official",
             "passage": "Fake passage: cook all poultry to an internal temperature of 165 °F ..."},
        ],
        "flags": ["unverified_number"],
        "quip": "",
        "latency_ms": {"retrieve": 95, "rerank": 0, "generate": 3100},
    },
]


def answer(question):
    # fake answer() until generation/answer.py is ready
    # pick one at random, so we can see both cases
    return random.choice(FAKE_ANSWERS)


def show_answer(result):
    st.write(result["answer"])

    if "unverified_number" in result["flags"]:
        st.warning("Some numbers in this answer were not found in the sources.")

    for c in result["citations"]:
        badge = BADGES.get(c["source_type"], c["source_type"])
        st.markdown(f"**[{c['n']}]** {badge} · [{c['url']}]({c['url']})")
        with st.expander("Show passage"):
            st.write(c["passage"])

    if result["quip"]:
        st.caption(result["quip"])

    total = sum(result["latency_ms"].values())
    st.caption(f"Time: {total / 1000:.1f} s")


st.title("Mise en Science")
st.caption("Cooking questions, answered with food science and sources.")

# chat history survives reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["content"])
        else:
            show_answer(msg["content"])

question = st.chat_input("Ask a cooking question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    result = answer(question)
    st.session_state.messages.append({"role": "assistant", "content": result})
    with st.chat_message("assistant"):
        show_answer(result)
