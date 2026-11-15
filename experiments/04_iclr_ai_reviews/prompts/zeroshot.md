# Zero-shot baselines

CMV's zero-shot arm adapted to the AI-vs-human question, which the baselines may name.

- **Paired:** each held-out pair is asked in both orders. The verdicts are averaged as in CMV, so
  a pair answered inconsistently across the two orders counts 0.5.
- **Single:** the model gives the probability (0-100) that a review was written by an AI system.
  It is used for the single-review AUC.

## paired.system

```text
You will be shown two peer reviews of the same paper, submitted to a machine-learning conference. One of the two reviews was written by an AI system; the other was written by a human reviewer. Decide which one was written by the AI system.

Output only JSON of the form: {"ai_review": "A" | "B"}
```

## paired.user

```text
Review A:
[[REVIEW_A]]

Review B:
[[REVIEW_B]]

Which review was written by the AI system? Respond with the JSON object only.
```

## paired.schema

```json
{"name": "which_is_ai", "schema": {"type": "object", "additionalProperties": false,
  "required": ["ai_review"], "properties": {"ai_review": {"type": "string", "enum": ["A", "B"]}}}}
```

## single.system

```text
You will be shown a peer review of a paper submitted to a machine-learning conference. It was written either by a human reviewer or by an AI system. Give the probability, from 0 to 100, that it was written by an AI system.

Output only JSON of the form: {"probability_ai": <integer 0-100>}
```

## single.user

```text
Review:
[[REVIEW]]

What is the probability (0-100) that this review was written by an AI system? Respond with the JSON object only.
```

## single.schema

```json
{"name": "prob_ai", "schema": {"type": "object", "additionalProperties": false,
  "required": ["probability_ai"], "properties": {"probability_ai": {"type": "integer"}}}}
```
