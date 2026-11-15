# Jev scoring template

Every feature set (D, P, H, L) is scored with this one template, so the arms differ only in their
features.

- **Question:** one typed `score` question per feature, with 5 ordered levels. The level number
  is the array index, 0 to 4. Jev's `score` is the expected level, sum(level x P(level)), in
  [0, 4].
- **Placeholders:** `[[NAME]]` and `[[DEFINITION]]` come from the feature set's
  `results/features/<set>.json`. The review text is never placed in a question; it goes in Jev's
  `state` alone.

## question.instructions

```text
The state is a peer review of a paper submitted to a machine-learning conference. Rate how strongly the review shows the characteristic below.
Characteristic: [[NAME]]
Definition: [[DEFINITION]]
```

## question.levels

```json
["Absent: nothing in the review shows [[NAME]].",
 "Slight: the review shows [[NAME]] only faintly or in one isolated place.",
 "Moderate: the review clearly shows [[NAME]] in parts of the text.",
 "Strong: the review shows [[NAME]] prominently across much of the text.",
 "Pervasive: [[NAME]] characterizes the review throughout."]
```
