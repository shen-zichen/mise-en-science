import re
import time

import streamlit as st

from generation.answer import answer, answer_stream

# label + color for each source_type
BADGES = {
    "official": ":green[Official]",
    "peer_reviewed": ":blue[Peer-reviewed]",
    "community": ":orange[Community]",
}

WARMUP_QUESTION = "Why won't my steak brown?"


@st.cache_resource(show_spinner="Warming up the models...")
def warm_up():
    # one full question loads bge and qwen3 before the first real user
    # runs once per server start; a failure is not cached, so it tries again
    answer(WARMUP_QUESTION)
    return True


def unverified_numbers(flags):
    # "unverified_number:54" -> "54"
    return [f.split(":", 1)[1] for f in flags if f.startswith("unverified_number:")]


def highlight(text, numbers):
    for n in numbers:
        # whole number only, and not a citation mark like [3]
        pattern = r"(?<![\d.\[])" + re.escape(n) + r"(?![\d\]]|[.,]\d)"
        text = re.sub(pattern, f":orange-background[{n}]", text)
    return text


def cited_numbers(text):
    # "[1]", "[2][4]" or "[1, 4]" -> {1, 2, 4}
    found = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        found.update(int(n) for n in re.findall(r"\d+", group))
    return found


def source_line(c):
    badge = BADGES.get(c["source_type"], c["source_type"])
    title = c["title"].replace("[", "(").replace("]", ")")   # brackets break the link
    return f"**[{c['n']}]** {badge} · [{title}]({c['url']}) · {c['section']}"


def show_answer(result, timing=None):
    numbers = unverified_numbers(result["flags"])
    # off-topic: the backend refused before calling the model, so show a plain note
    out_of_scope = "out_of_scope" in result["flags"]
    if out_of_scope:
        st.info(result["answer"])
    else:
        st.markdown(highlight(result["answer"], numbers))

    # a mark like [n] or [7] that points to no source below
    if "invalid_citation" in result["flags"]:
        st.warning("Some citation marks don't match any source below. "
                   "Check those claims before you rely on them.")

    if numbers:
        st.warning("Not found in the sources: " + ", ".join(numbers))

    # set by the backend for a safety question with no official source cited
    if "missing_official_citation" in result["flags"]:
        st.warning("Food safety question, but no official source (USDA / FDA) is cited. "
                   "Check an official guide before you rely on this answer.")

    # sources the answer really cites go first; the rest are folded away
    used = cited_numbers(result["answer"])
    cited = [c for c in result["citations"] if c["n"] in used]
    others = [c for c in result["citations"] if c["n"] not in used]

    if not cited and not out_of_scope:
        st.caption("The answer cites no sources.")
    for c in cited:
        st.markdown(source_line(c))
        with st.expander("Show passage"):
            st.write(c["passage"])
            st.caption(f"License: {c['license']}")

    if others:
        # Streamlit can't nest expanders, so passages here are plain small text
        with st.expander(f"Other retrieved sources ({len(others)})"):
            for c in others:
                st.markdown(source_line(c))
                st.caption(c["passage"])

    if result["quip"]:
        st.caption(result["quip"])

    if timing:
        # UI times count from the click; backend first_token counts from the end of retrieval
        ms = result.get("latency_ms", {})
        st.caption(
            f"First words: {timing['first']:.1f} s · Total: {timing['total']:.1f} s"
            f" · Retrieve: {ms.get('retrieve', 0) / 1000:.1f} s"
            f" · Model first token: {ms.get('first_token', 0) / 1000:.1f} s")


def ask(question):
    # stream the text first, then swap in the checked final answer
    start = time.time()
    timing = {"first": None, "total": None}
    final = {}

    def tokens():
        for event in answer_stream(question):
            if event["type"] == "token":
                if timing["first"] is None:
                    timing["first"] = time.time() - start
                yield event["text"]
            elif event["type"] == "done":
                final.update(event["answer"])

    box = st.empty()
    with box.container():
        st.caption("Checking numbers...")
        st.write_stream(tokens())

    timing["total"] = time.time() - start
    if timing["first"] is None:          # no text came back
        timing["first"] = timing["total"]

    with box.container():                # replaces the streamed text
        show_answer(final, timing)
    return final, timing


st.title("Mise en Science")
st.caption("Cooking questions, answered with food science and sources.")

try:
    warm_up()
except Exception as e:
    st.warning(f"Warm-up failed: {e}. Is Ollama running?")

# chat history survives reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["content"])
        else:
            show_answer(msg["content"], msg.get("timing"))

question = st.chat_input("Ask a cooking question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            result, timing = ask(question)
        except Exception as e:
            st.error(f"Sorry, something went wrong: {e}")
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": result, "timing": timing})
