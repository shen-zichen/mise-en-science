# Prompt: write 25 evaluation topics

Give this file to your coding agent (Claude Code, Codex, ...) with your name. It writes `eval/questions/<name>.csv`; you then review the file and send it to Chen.

---

You are writing 25 evaluation topics for **Mise en Science**, a cooking-science chatbot that answers from three kinds of sources: Seasoned Advice (home cooks' questions and answers), about 1,200 open-access food-science papers, and USDA / FDA food-safety pages. Its four pillars are salt, protein, dough and emulsions.

Each topic has three parts, as in TREC (title, description, narrative):

| Column | Who sees it | What it is |
|---|---|---|
| `question` | the chatbot | Exactly what a real person types into the chat box |
| `description` | graders only | One clear, complete sentence: what the person actually wants to know |
| `narrative` | graders only | 2 to 4 sentences: what a passage must say to be relevant, what is only background, what does not count |

The chatbot sees only `question`. The people and the LLM that grade retrieved passages see all three, so `description` and `narrative` decide what counts as a correct result.

## `question`: write it the way people really type

- First person and everyday words, as typed on a phone or laptop; contractions are fine.
- Vary the form: some all lowercase, some without a question mark, some with a sentence of context about what happened in the kitchen.
- About 1 in 5 questions has one small, natural typo or misspelling (`mayonaise`, `temprature`, a dropped letter). Never more than one per question.
- Your own wording: do not copy a Seasoned Advice question title or a sentence from a paper. Start from a real cooking situation.
- `style` (table below) sets the length and shape.

## `description`

- One standalone sentence, correctly spelled, that states the intent behind `question`.
- The same need as `question`, no more: do not add sub-questions the person did not ask ("...and why does it work?", "...and how can it be made safer?"). Extra parts widen what counts as relevant.
- For `short` and `vague` questions, give the most likely meaning a real person would have, not a narrow one the chatbot could not guess. Example: `salt` -> "How and when should salt be used in cooking to season food well?"
- For `multi`, cover every part.

## `narrative`

- Say what a passage must contain to be relevant (it answers the question or a key part of it), what is only partly relevant (right topic, background or a side point), and what does not count.
- Judge by content only: a passage from a forum, a paper or a government page counts the same if it says the same thing.
- `safety`: a relevant passage gives the guidance itself (temperature, time, storage, method), not just a mention of the hazard.
- `conflict`: a passage on either side of the disagreement is relevant if it addresses the claim.
- `multi`: a passage that fully answers one part is relevant.
- `out_of_scope`: describe what would answer it, even though the sources probably do not have it.

## Other columns

- `pillar`: `salt`, `protein`, `dough`, `emulsions`, or `general`.
- `type`: `normal`, `safety` (food safety: temperatures, storage, canning, curing, raw food), or `conflict` (sources disagree, e.g. a popular kitchen claim vs the science). A food-safety topic is `safety` even when it is also a disputed claim.
- `style`:

| `style` | Meaning | Example `question` |
|---|---|---|
| `easy` | One clear question with an obvious answer in the sources | why does my stock turn to jelly in the fridge |
| `short` | One or two words | salt |
| `long` | Several sentences with context | I seared duck breast and want a glossy pan sauce, but last time it went greasy and split. ... |
| `vague` | Too general | how do i make meat taste better |
| `specific` | Very specific (numbers, varieties, conditions) | what hydration % gets an open crumb in sourdough with bread flour? |
| `multi` | Several questions in one | my mayo split, why?? and can I fix it |
| `out_of_scope` | The sources have no answer; we check that the chatbot says so | best pizza oven brand under $500? |

## Quotas (25 topics)

- At least 4 each of `salt`, `protein`, `dough`, `emulsions`; the rest can be `general`.
- At least 4 `safety` and 2 `conflict`.
- At least 6 hard styles (`short`, `long`, `vague`, `specific`, `multi`).
- 1 or 2 `out_of_scope`.
- Mix what the answer needs: some a home cook would answer on a forum, some that need the science in a paper, some that need official guidance (USDA / FDA).

## Steps

1. Read the other files in `eval/questions/` and avoid topics that are already there.
2. Write the 25 topics.
3. Count the quotas and fix any shortfall.
4. Write `eval/questions/<name>.csv`, UTF-8, header `question,description,narrative,pillar,type,style`, one row per topic, fields with commas or quotes in double quotes.
5. Report the quota counts.

You do not need the sources themselves: Chen checks overlap with Seasoned Advice titles after the file arrives.
