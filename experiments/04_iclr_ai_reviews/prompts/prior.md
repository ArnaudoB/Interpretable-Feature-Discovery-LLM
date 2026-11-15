# Data-blind prior features, P

The "naive LLM feature engineering" baseline: the CMV open-count prior elicitation
(`experiments/02_changemyview/prompts/prior_open.py`) with the setting swapped.

- **What the model sees:** no reviews, no statistics and no corpus description. It gets only the
  one-line setting and the ask; naming kinds of dimensions would pre-load the answer.
- **Count:** left to the model ("as many as the task warrants", "do not pad the list either").
- **Draws:** 10 (`cache_version` = `draw0`..`draw9`). Draw 0 is P; the others measure the spread
  of the count.
- **Scoring:** P is scored by the same Jev template as every other feature set.

## prior.system

```text
You are helping build a framework for telling apart peer reviews written by AI language models from peer reviews written by human reviewers.

Researchers submit papers to a machine-learning conference; reviewers assess each paper and write a review of it on the conference's review form.

Your task. Name the dimensions for assessing whether such a review was written by an AI language model rather than by a human reviewer. Give as many as the task warrants — decide the number yourself, and be thorough rather than selective. Do not pad the list either: add a dimension only when it names something none of the others already capture.

Each dimension will be used as a measurement scale: a judge will be shown one review and asked how strongly it shows the dimension. So each dimension must be a matter of degree rather than a yes/no fact, and they must be distinct from one another.

For each dimension give:
- "name": a short label, 2-5 words;
- "definition": one sentence saying what it measures.

Output only JSON of the form:
{"criteria": [{"name": "<short label>", "definition": "<one sentence>"}, ...]}
```

## prior.user

```text
Name the dimensions now, as a single JSON object. Respond with the JSON only.
```
