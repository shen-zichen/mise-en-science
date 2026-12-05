# Relevance judge prompt

Used as is for every LLM relevance judgment (`eval/pool.py`, process in `eval/README.md`). Changing it means judging again. The grading steps are adapted from UMBRELA (Upadhyay et al., 2024, arXiv 2406.06519), which builds on Thomas et al. (SIGIR 2024); the scale is our three grades, and UMBRELA's trustworthiness step is left out because source authority is handled by the system, not by relevance.

## Task

You judge whether passages from a cooking and food-science corpus are relevant to a question. The corpus has Seasoned Advice answers (a cooking Q&A site; each passage starts with the question title it answers), open-access research papers (the passage starts with the paper title and section), and USDA / FDA food-safety pages.

For each passage, give one grade:

- **2 = relevant:** the passage answers the question, or a key part of it. Someone answering the question would cite this passage.
- **1 = partly relevant:** right topic, but the passage only gives background, a side point, or a related case that does not answer the question.
- **0 = not relevant:** a different topic, or only shares words with the question.

Steps for each passage:

1. Work out what the person asking most likely wants to know. In a long question, the actual question is usually at the end; the rest is context. A one-word question asks about the topic in general: a passage that explains the topic counts as 2.
2. Judge how well the passage meets that need, using only the passage text. Do not use what you know to fill gaps, and do not judge whether the passage is correct or trustworthy.
3. A question with several parts: a passage that answers one part well is 2.
4. Judge each passage on its own, not against the other passages.

## Output

For every passage, one JSON object per line:

```json
{"qid": "g001", "chunk_id": "sa_123_c0", "grade": 2, "reason": "one sentence on why", "evidence": "a sentence copied from the passage"}
```

- `reason`: one short sentence.
- `evidence`: for grades 1 and 2, the sentence (or the shortest span) of the passage that the grade rests on, **copied character for character** from the passage text; it is checked against the text. For grade 0, an empty string.
- Exactly one line for every passage in the input; nothing else in the output.

## Input

A JSON batch file: `{"batch": "...", "items": [{"qid", "question", "chunks": [{"chunk_id", "text"}]}]}`. The passages appear in a fixed random order.
