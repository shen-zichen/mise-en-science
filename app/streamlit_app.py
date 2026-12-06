import base64
import re
import time
from pathlib import Path

import streamlit as st

from generation.answer import answer, answer_stream

# label + color for each source_type
BADGES = {
    "official": ":green[Official]",
    "peer_reviewed": ":blue[Peer-reviewed]",
    "community": ":orange[Community]",
}

# our own drawings: a little chick asks, an old chef answers
AVATAR_DIR = Path(__file__).parent / "avatars"
AVATARS = {"user": str(AVATAR_DIR / "chick.svg"), "assistant": str(AVATAR_DIR / "chef.svg")}

WARMUP_QUESTION = "Why won't my steak brown?"

# shown as buttons when the chat is empty; same questions as the smoke test, which answer well
EXAMPLES = [
    "Why does a seared steak turn brown?",
    "Is it safe to eat leftover rice?",
    "How do I keep mayonnaise from splitting?",
    "Why does dry brining make a steak juicier?",
]

# shown only in the sidebar, together with EXAMPLES
MORE_EXAMPLES = [
    "What temperature should chicken be cooked to?",
    "How long can cooked food sit out at room temperature?",
    "What's the capital of France?",   # off-topic on purpose: shows the out-of-scope refusal
]


@st.cache_resource(show_spinner="Warming up the models...")
def warm_up():
    # one full question loads bge and qwen3 before the first real user
    # runs once per server start; a failure is not cached, so it tries again
    answer(WARMUP_QUESTION)
    return True


def unverified_numbers(flags):
    # "unverified_number:54" -> "54"
    return [f.split(":", 1)[1] for f in flags if f.startswith("unverified_number:")]


def number_pattern(n):
    # whole number only, and not a citation mark like [3]
    return r"(?<![\d.\[])" + re.escape(n) + r"(?![\d\]]|[.,]\d)"


def highlight(text, numbers):
    for n in numbers:
        text = re.sub(number_pattern(n), f":orange-background[**{n}**]", text)
    return text


def in_context(text, n):
    # a few words around the first place the number shows up, so the warning says where it is
    m = re.search(number_pattern(n), text)
    if not m:
        return f":orange-background[**{n}**]"
    before, after = text[:m.start()], text[m.end():]
    if len(before) > 30:
        before = "..." + before[-30:].split(" ", 1)[-1]   # don't start in the middle of a word
    if len(after) > 20:
        after = after[:20].rsplit(" ", 1)[0] + "..."
    snippet = f"{before}:orange-background[**{n}**]{after}".replace("\n", " ")
    return snippet.replace("$", r"\$")                     # $ would start a math formula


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
        st.warning("Not found in the sources:\n" +
                   "\n".join(f"- {in_context(result['answer'], n)}" for n in numbers))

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


# browser tab title and icon; must be the first Streamlit call
st.set_page_config(page_title="Mise en Science", page_icon=AVATARS["assistant"])

# food wallpaper behind the page; the middle column gets a cream panel so text stays easy to read
wallpaper = base64.b64encode((Path(__file__).parent / "food_wallpaper.svg").read_bytes()).decode()
st.markdown(f"""<style>
.stApp {{
    background-image: url("data:image/svg+xml;base64,{wallpaper}");
    background-repeat: repeat;
    background-size: 480px auto;
    background-attachment: fixed;
}}
[data-testid="stHeader"], [data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{
    background: rgba(251, 246, 238, 0.9);
    border-radius: 24px;
    margin-top: 3rem;
    margin-bottom: 2rem;
}}
</style>""", unsafe_allow_html=True)

st.title("Mise en Science", anchor=False, text_alignment="center")
st.caption("Cooking questions, answered with food science and sources.", text_alignment="center")

with st.sidebar:
    st.header("About")
    st.markdown(
        "Mise en Science answers cooking questions with the science behind them. "
        "Every claim cites a source, and numbers not found in the cited sources are "
        ":orange-background[**marked**].\n\n"
        "**Sources**\n\n"
        f"- {BADGES['official']}: USDA and FDA food-safety pages\n"
        f"- {BADGES['peer_reviewed']}: open-access papers (Europe PMC)\n"
        f"- {BADGES['community']}: Seasoned Advice answers (Cooking Stack Exchange)\n\n"
        "Everything runs locally: Qwen3-8B through Ollama, no hosted LLM APIs.\n\n"
        "[Code on GitHub](https://github.com/shen-zichen/mise-en-science)")

    # example questions that stay clickable after the chat starts
    st.header("Try a question")
    picked = None
    for i, q in enumerate(EXAMPLES + MORE_EXAMPLES):
        if st.button(q, key=f"side_{i}", width="stretch"):
            picked = q

try:
    warm_up()
except Exception as e:
    st.warning(f"Warm-up failed: {e}. Is Ollama running?")

# chat history survives reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            st.write(msg["content"])
        else:
            show_answer(msg["content"], msg.get("timing"))

first_question = not st.session_state.messages
if not first_question:
    question = st.chat_input("Ask a cooking question", key="bottom_input")   # pinned to the bottom
    question = question or picked     # a sidebar click counts as typing it

# empty chat: the input box sits right under the title, with example questions to click
else:
    welcome = st.empty()
    with welcome.container():
        # inside a container the chat input stays in place instead of going to the bottom
        question = st.chat_input("Ask a cooking question", key="top_input")
        st.markdown("Ask why food behaves the way it does: searing, brining, sauces, dough, "
                    "or food safety. Or try one of these:", text_alignment="center")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, width="stretch"):
                question = example
    question = question or picked     # a sidebar click counts as typing it
    if question:
        welcome.empty()           # hide the welcome once a question is asked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.write(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            result, timing = ask(question)
        except Exception as e:
            st.error(f"Sorry, something went wrong: {e}")
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": result, "timing": timing})

    # the welcome box and its input are gone now, so put the input at the bottom for the next question
    if first_question:
        st.chat_input("Ask a cooking question", key="bottom_input")
