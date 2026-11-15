# Placement prompt (step 06)

On the 249 traces, the taxonomy call over the 2,290 dimensions cited at least twice leaves some
dimensions unplaced. This follow-up call assigns them to the criteria that call produced, under
the taxonomy prompt's own rules (`discovery.md`, `taxonomy.user`): group by meaning, send
genuinely-apart dimensions to "Other", no single-member criteria. Same model and settings as the
taxonomy call (gpt-5.4, high reasoning, chat completions, no schema). Placeholders:
`[[CRITERIA_LIST]]` (one `- name: definition` line per criterion of the taxonomy call) and
`[[INDEXED_DIMENSION_LIST]]` (the unplaced dimensions, in the format of `discovery.md`).

## placement.system

```text
You organize evaluation dimensions into canonical criteria and output only JSON.
```

## placement.user

```text
You are completing the organization of a list of evaluation dimensions into canonical criteria.

These dimensions were produced by judges comparing pairs of execution traces of LLM-based multi-agent systems. Every execution failed its task, and the two executions in a pair worked on different tasks, often from different domains. On each comparison a judge identified what went wrong in each execution and named the dimensions along which the two executions differed in these reasons. Aggregated across many comparisons, the same underlying construct was named in many slightly different ways.

Most dimensions have already been grouped into the criteria below. Each criterion has a NAME and a one-sentence DEFINITION.

[[CRITERIA_LIST]]

The dimensions below were left unplaced. Each entry has an INDEX in square brackets, a short NAME, a one-sentence DESCRIPTION of what it captures, and CITATIONS (how many times it was named — for your awareness only).

[[INDEXED_DIMENSION_LIST]]

Instructions:
- Assign each dimension to the criterion that denotes the SAME underlying construct, judging by MEANING, not by surface wording. A dimension named after a shortcoming and a dimension named after the corresponding quality denote the same construct.
- If a dimension does not clearly share a construct with any listed criterion — including a reason specific to one task's subject matter (a particular library, codebase or kind of mathematics) that does not recur as a general reason executions go wrong — assign it to "Other". Do not absorb a genuinely-apart dimension into a loosely-related criterion to tidy up.
- Only if several of these dimensions share a construct that no listed criterion covers, you may define a new criterion for them, with a NAME and a one-sentence DEFINITION. Do not create single-member criteria.
- Citations are context only. Counts do not determine assignment.

Rules (these will be checked programmatically):
- Every input index must appear exactly once. Assign all of them; drop none; duplicate none.
- Do not invent indices that are not in the input.
- Each "name" must be the exact input NAME at that index — this is a cross-check, so copy it from the bracketed entry, do not paraphrase.
- Each "criterion" must be exactly the NAME of a listed criterion, "Other", or the NAME of a new criterion you define.

Output only JSON:
{"new_criteria": [{"name": "<canonical noun phrase>", "definition": "<one sentence>"}, ...], "assignments": [{"index": <int>, "name": "<verbatim input name at that index>", "criterion": "<criterion name>"}, ...]}
```
