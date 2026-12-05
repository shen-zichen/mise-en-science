# Evaluation: gold topics

Each of us brings **25 topics** in `eval/questions/<name>.csv` and sends the file to Chen. **Due Sat 12/5, 9 am. Earlier is better:** each file is processed as soon as it arrives.

## Topics follow TREC

Each topic has three parts:

| Column | Who sees it | What it is |
|---|---|---|
| `question` | the chatbot | Exactly what a real person types: casual, short, sometimes misspelled |
| `description` | graders only | One clear sentence: what the person actually wants to know |
| `narrative` | graders only | What a passage must say to be relevant, what is only background, what does not count |

The chatbot is tested on the way people really type, and the graders still know exactly what counts. Plus `pillar`, `type` and `style` (quotas and styles in `eval/topic_prompt.md`).

## Steps

1. **Generate:** give `eval/topic_prompt.md` to your coding agent (Claude Code, Codex, ...) with your name. It writes `eval/questions/<name>.csv`.
2. **Review the topics (about 15 minutes):** for every row, check that `question` sounds like something you would type, `description` is what you would mean, and `narrative` draws the line where you would. Edit anything; you own the file.
3. **Send** the file to Chen.

## What happens after you send it

1. A script collects the passages that the five retrieval configurations in DECISIONS §11 return for each `question` (about 16 per topic).
2. An LLM (Claude) grades every passage 0 / 1 / 2 against the `description` and `narrative`, with a one-line reason and the sentence it relied on.
3. Chen sends you a local HTML page with the grades for **your own topics** (double-click to open, nothing to install). Press Enter to accept the LLM grade, or 0 / 1 / 2 to change it. Expect about an hour for 25 topics. **Review due Sat 12/5, 12 noon.**
4. On the same page, 2 of your topics, picked at random, come first **without** the LLM grades: you grade those passages yourself before you see the LLM's. This is how we measure how often the LLM agrees with a person; don't skip it.
5. Click Export and send the downloaded file back to Chen.

Grades:

| Grade | Meaning |
|---|---|
| 2 | Relevant: answers the topic, or a key part of it; you would cite it in an answer |
| 1 | Partly relevant: right topic, but only background or a side point |
| 0 | Not relevant |

Passages graded 2 after your review become the `gold_chunk_ids` of the topic in `eval/gold.jsonl` (format in DECISIONS §8). `description`, `narrative` and `style` stay in the CSV.

The graders ask 1 easy question, 2 hard ones (length; too general, very specific, several questions in one) and 2 of their own choice. We also hand them 4 calibration questions, picked later from our `easy` topics that the system answers well.
