# Evaluation: gold questions

Each of us writes **25 questions** in `eval/questions/<name>.csv` (copy `eval/questions/template.csv`) and sends the file to Chen. **Due Sat 12/5, 9 am. Earlier is better:** each file is processed as soon as it arrives.

## What happens after you send it

1. A script collects the passages that the five retrieval configurations in DECISIONS §11 return for each question (about 16 per question).
2. An LLM (Claude) grades every passage 0 / 1 / 2, with a one-line reason and the sentence it relied on.
3. Chen sends you a local HTML page with the grades for **your own questions** (double-click to open, nothing to install). Press Enter to accept the LLM grade, or 0 / 1 / 2 to change it. Expect about an hour for 25 questions. **Review due Sat 12/5, 12 noon.**
4. On the same page, 2 of your questions, picked at random, come first **without** the LLM grades: you grade those passages yourself before you see the LLM's. This is how we measure how often the LLM agrees with a person; don't skip it.
5. Click Export and send the downloaded file back to Chen.

Grades:

| Grade | Meaning |
|---|---|
| 2 | Relevant: answers the question, or a key part of it; you would cite it in an answer |
| 1 | Partly relevant: right topic, but only background or a side point |
| 0 | Not relevant |

Passages graded 2 after your review become the `gold_chunk_ids` of the question in `eval/gold.jsonl` (format in DECISIONS §8).

## Rules for writing questions

1. **Think of the question first, then check the corpus.** Start from a real cooking situation and write it in your own words. Do not copy a Seasoned Advice question title or a sentence from a paper: the SA title is part of every SA chunk, so a copied title gives keyword search and community answers a free win and skews the comparison.
2. **One row per question.** Columns:
   - `question`: the question, in English;
   - `pillar`: `salt`, `protein`, `dough`, `emulsions`, or `general`;
   - `type`: `normal`, `safety` (food safety: temperatures, storage, canning, curing, raw food), or `conflict` (sources disagree, e.g. a popular kitchen claim vs the science);
   - `style`: see the table below. `style` is not part of `gold.jsonl`; it is kept in the CSV for the breakdown by question style.
3. **Quota per person (25):**
   - at least 4 each of `salt`, `protein`, `dough`, `emulsions`; the rest can be `general`;
   - at least 4 `safety` and 2 `conflict`;
   - at least 6 "hard" styles (`short`, `long`, `vague`, `specific`, `multi`);
   - 1 or 2 `out_of_scope`.
4. Mix sources: some questions a cook would ask on Seasoned Advice, some that need the science in a paper, some that need official guidance (USDA / FDA).
5. Avoid repeating a question already in another file under `eval/questions/`.

## Styles (mirror how the graders will ask)

| `style` | Meaning | Example |
|---|---|---|
| `easy` | One clear question with an obvious answer in the corpus | Why does stock turn to jelly in the fridge? |
| `short` | One or two words | salt |
| `long` | Several sentences with context | I'm making a pan sauce after searing duck breast and want it glossy, not greasy; ... |
| `vague` | Too general | How do I make meat taste better? |
| `specific` | Very specific (numbers, varieties, conditions) | What hydration gives an open crumb in sourdough? |
| `multi` | Several questions in one | Why did my mayonnaise split, and how do I fix it? |
| `out_of_scope` | The corpus has no answer; we check that the system says so | What is the best pizza oven brand? |

The graders ask 1 easy question, 2 hard ones (length; too general, very specific, several questions in one) and 2 of their own choice. We also hand them 4 calibration questions, picked later from our `easy` questions that the system answers well.
