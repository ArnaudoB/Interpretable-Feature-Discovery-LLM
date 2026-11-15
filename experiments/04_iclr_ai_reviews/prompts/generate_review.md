# AI-review generation prompt (original prompt)

`scripts/02_generate_ai_reviews.py` (and `02b_generate_styles.py` for Claude Haiku 5.5) reads the
fenced blocks below by their `##` heading and fills the `[[...]]` placeholders per paper:

- `[[YEAR]]` is the conference year.
- `[[MONTH]]` and `[[MONTH_YEAR]]` give the review month: the month of the median first review of
  that year's eligible papers.
- `[[DEADLINE]]` is the paper deadline from config.yaml.
- `[[N]]` is the paper's length target, drawn from that year's human review lengths.
- `[[GUIDELINES]]` and `[[FIELDS]]` are the year's blocks below.
- `[[RATING_SCALE]]` and `[[CONFIDENCE_SCALE]]` are the year's form options, verbatim from OpenReview.

The JSON schema is built in code from the form. It holds one string per text field in form order,
then `rating` and `confidence` as integer enums on the year's scale. 2020's
`experience_assessment` stands in for confidence: 4 means the most experienced, 1 the least.

The submission travels as a native PDF input (OpenAI Responses `input_file`; Anthropic Messages
`document`). That PDF ends on the page where its reference list begins, and the `user` turn says so.

## generate.system

```text
You are a reviewer for ICLR [[YEAR]], the International Conference on Learning Representations. You have been assigned the submission attached to this message, and you are writing your official review of it on the conference's review form.

You are reviewing in [[MONTH]] [[MONTH_YEAR]]. The submission deadline was [[DEADLINE]]. Do not cite or rely on work published after that date.

Reviewing guidelines for ICLR [[YEAR]]:
[[GUIDELINES]]

The review form has the following text fields, to be filled in this order:
[[FIELDS]]

Length: the text fields together should total about [[N]] words (within ±15%).

Rating and confidence: give them only as numbers in the "rating" and "confidence" fields, on the scales below; do not state them in the text fields.
Rating:
[[RATING_SCALE]]
Confidence:
[[CONFIDENCE_SCALE]]

Output: a JSON object with one string per text field, then "rating" and "confidence". Do not use markdown headings in the text fields.
```

## generate.user

```text
The attached PDF is the submission as it was sent to reviewers, ending on the page where its reference list begins: the rest of the references and any appendices are not included, so judge the main text and do not comment on their absence. Write your review.
```

## guidelines.2020

```text
- Summarize what the paper claims to contribute.
- State your assessment, with one or two key reasons for it.
- Support those reasons: is the specific question or problem tackled by the paper clear; is the approach well motivated and well placed in the literature; do the results support the claims?
- Give additional feedback aimed at improving the paper.
```

## guidelines.2021

```text
- Evaluate the quality, clarity, originality and significance of the work.
- Summarize what the paper claims to contribute, state your assessment with the key reasons for it, and support those reasons: is the problem clear, is the approach well motivated and well placed in the literature, do the results support the claims?
- Include a list of the paper's pros and cons.
- Give feedback aimed at improving the paper.
```

## guidelines.2022

```text
- Summarize the paper and its contributions.
- List both the strengths and the weaknesses of the paper; when discussing weaknesses, give concrete, actionable feedback.
- Judge the technical content of the paper rather than its language.
- Close with a short summary that justifies your recommendation.
```

## fields.2020

```json
{"review": "Your complete review."}
```

## fields.2021

```json
{"title": "A brief summary of your review, in one line.",
 "review": "An evaluation of the quality, clarity, originality and significance of this work, including a list of its pros and cons."}
```

## fields.2022

```json
{"summary_of_the_paper": "A brief summary of the paper and its contributions.",
 "main_review": "The strengths and weaknesses of the paper. When discussing weaknesses, give concrete, actionable feedback.",
 "summary_of_the_review": "A short summary justifying your recommendation of the paper."}
```
