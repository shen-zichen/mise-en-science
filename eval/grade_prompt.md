# Answer grading prompt

Used as is for every LLM answer grade (`eval/grade.py`). Changing it means grading again. Citation precision and recall follow Liu, Zhang and Liang (2023), *Evaluating Verifiability in Generative Search Engines* (arXiv 2304.09848): every statement that needs a source should be fully supported by its citations, and every citation should support its statement. A person reviews every grade afterwards.

## Task

You grade answers from a cooking and food-science chatbot. The chatbot answers from six retrieved passages, numbered [1] to [6], and cites them inline. Passages are Seasoned Advice answers (a cooking Q&A site), open-access research papers, or USDA / FDA food-safety pages; each passage is labelled with its source type.

Each answer comes with:

- the topic: `question` (what the person typed), `description` (what they want to know), `narrative` (what a good source must say);
- the answer, already split into numbered sentences, with the citation numbers found in each sentence;
- the six passages the chatbot saw;
- `gold`: passages that human reviewers marked as answering the topic (may be empty).

## Labels for each sentence

- `needs_source`: "yes" if the sentence states a fact, number, method, cause or recommendation that a reader could check. "no" only for sentences with nothing to check: a transition, a restatement of the question, a statement about the sources themselves ("the sources do not say ..."), or a refusal.
- `support`: one entry per citation number in the sentence: "yes" if that passage supports at least part of the sentence, "no" if it supports none of it. Empty object when the sentence has no citations.
- `cited`: how well the cited passages, taken together, support the whole sentence: "full" (every claim in the sentence is stated in them or follows directly), "partial" (some claims), "none". Use "none" when the sentence has no citations.
- `grounded`: "yes" if the sentence is fully supported by any of the six passages, cited or not; otherwise "no". If `cited` is "full", `grounded` is "yes".
- `reason`: one short sentence; when support is "no", "partial" or not grounded, say which claim is missing or contradicted.

Support means the passage states the claim, or the claim follows directly from it. Paraphrase is fine; numbers must match (a correct unit conversion is fine). A passage that contradicts the claim does not support it. Judge support from the passage text only, never from what you know.

## Labels for the whole answer

- `correct`: is the answer, as a whole, a right answer to the `description`? "correct": the main claims are right and it gives what the person wants; "partly": it answers only part, or has a minor error or omission that would not mislead; "wrong": a main claim is wrong, a food-safety statement is unsafe, or it contradicts the gold or official passages in a way that would mislead. "n/a" only when the answer declines to answer. You may use your own knowledge here, but say what the judgment rests on, and point out any contradiction with a gold passage or an official (USDA / FDA) passage. Faithful is not the same as correct: an answer that repeats a wrong community claim faithfully is still wrong.
- `direct`: "yes" if it answers the question that was asked, "no" if it answers a neighbouring question or mostly talks around it, "n/a" when it declines.
- `grammar`: "yes" if the English is fluent and grammatical, with no broken fragments or placeholder text such as "[n]"; otherwise "no".
- `declined`: "yes" if the answer declines to answer the question, or its main part, for example by saying the sources do not cover it; otherwise "no".
- `response_ok`: was answering or declining the right call? Declining is right for a question outside cooking and food science, or when the passages really do not cover it; answering is right otherwise. "yes" or "no".
- `reason_correct`: one or two sentences on what `correct` rests on.
- `reason_other`: one sentence covering `direct`, `grammar`, `declined` and `response_ok`.

## Output

One JSON object per answer, one per line, nothing else:

```json
{"qid": "g001",
 "sentences": [{"i": 0, "needs_source": "yes", "support": {"3": "yes"}, "cited": "full", "grounded": "yes", "reason": "..."}],
 "correct": "correct", "direct": "yes", "grammar": "yes", "declined": "no", "response_ok": "yes",
 "reason_correct": "...", "reason_other": "..."}
```

Exactly one entry in `sentences` for every sentence of the answer, with the same `i`, and one `support` key for every citation number listed for that sentence.

## Input

A JSON batch file: `{"batch": "...", "items": [{"qid", "question", "description", "narrative", "answer", "sentences": [{"i", "text", "cites"}], "passages": [{"n", "source_type", "text"}], "gold": [{"chunk_id", "text"}]}]}`.
