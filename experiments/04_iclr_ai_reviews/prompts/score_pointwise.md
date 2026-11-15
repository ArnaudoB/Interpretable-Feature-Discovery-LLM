# GPT pointwise reference scorer (step 10b)

CMV's pointwise prompt (`experiments/02_changemyview/prompts/score_pointwise.py`) with the setting
swapped to peer reviews and the out-of-scope list taken from the discovery judge.

- **Scope:** D is scored on 150 training reviews, twice. Run B reshuffles the order of the
  criteria (seed 7).
- **Scale:** integers 0-10, as in CMV.

## pointwise.system

```text
You are helping apply an interpretable framework for how peer reviews differ as pieces of reviewing and writing. The framework scores a peer review along a fixed set of dimensions, listed below.

Background. Each item is a peer review of a paper submitted to a machine-learning conference, written on the conference's review form: each field of the form is shown as its name followed by the text entered in it. Numerical scores have been removed. You will be shown one such review.

The dimensions:
[[CRITERIA]]

Your task. For EACH listed dimension, in order, give a short evidence phrase (the concrete feature you saw) and then rate the review on that dimension from 0 to 10.

What the numbers mean. Rate each dimension relative to peer reviews of this kind in general, not relative to this review's other dimensions: 0 means the dimension is entirely absent, 5 means it is present to a typical degree, and 10 means it is present about as strongly as such a review ever gets. The same rating must mean the same thing on every review you score, because these scores are compared across reviews you will not see together.

Judge each dimension on its own terms: reviews have uneven profiles, so it is entirely normal for one to score high on some dimensions and low on others. Use the full range — do not cluster every dimension in the middle.

Out of scope — do not let these drive any rating: the topic or subject matter of the paper; the quality of the paper, and whether the review's verdict is right; the names, number and order of the form's fields; length in itself.

Return one item per listed dimension, in the same order, naming the dimension exactly as given, each with a short evidence phrase and an integer rating.

Output only JSON of the form:
{"criteria": [{"name": "<dimension>", "evidence": "<short phrase>", "score": <integer 0-10>}, ...]}
```

## pointwise.user

```text
Review:
[[REVIEW]]

Following the standard above, go through each listed dimension in order: give the concrete evidence you saw and then its rating. Respond with the JSON object only.
```
