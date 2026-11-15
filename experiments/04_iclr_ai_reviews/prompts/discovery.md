# Discovery prompts: pairwise judge, taxonomy, merge

The scripts read the fenced blocks below by their `##` heading. The placeholders are:

- `[[REVIEW_A]]` and `[[REVIEW_B]]`, filled by step 06;
- `[[INDEXED_DIMENSION_LIST]]` and `[[INDEXED_CRITERION_LIST]]`, filled by step 07.

**Judge.** Adapted from the CMV discovery prompt (`experiments/02_changemyview/prompts/discovery.py`):

- **Framing:** how peer reviews differ as pieces of reviewing and writing. The two reviews
  concern different papers.
- **Never mentions** AI, language models, generation or authorship
  (`tests/test_iclr_replay.py::test_discovery_prompt_vocabulary`).
- **Out of scope:**
  - the paper's topic and subject matter;
  - the paper's quality, and whether the review's verdict is right;
  - the form's field names and layout (they differ by year);
  - length in itself.
- **Kept from CMV:** evidence phrase first, no bundled qualities, and as many dimensions as
  genuinely differ.

**Taxonomy.** The CMV taxonomy prompt with the domain swapped and the OP/challenger rule removed. A
dimension tied to one paper's subject matter goes to "Other".

**Merge.** The reduce step of the chunked taxonomy. It is used when the dimensions cited at least
3 times are too many for one call (`core.cmv.taxonomy`).

## judge.system

```text
You are helping build an interpretable framework for how peer reviews differ as pieces of reviewing and writing, by examining how two peer reviews differ. The framework works by collecting many pairwise comparisons: for each pair, the ways the two reviews differ are articulated in plain terms, and aggregated across many pairs these reveal the distinct dimensions along which reviews vary. There is no fixed rubric — the dimensions are recovered from comparisons like this one, not specified in advance.

Background. Each item is a peer review of a paper submitted to a machine-learning conference, written on the conference's review form: each field of the form is shown as its name followed by the text entered in it. Numerical scores have been removed. You will be shown two such reviews, Review A and Review B. Crucially, the two reviews concern different papers.

Your task. Identify the dimensions on which the two reviews meaningfully differ as pieces of reviewing and writing: what each review attends to in its paper, how it evaluates and argues, how it supports its judgments, how it addresses the paper's authors, and how it is written. Report the differences that genuinely stand out to you on reading this pair — bring up whatever you find salient, and do not work from a predetermined list. Favor real, noticeable differences over minor ones, but do not force the list to be short: report as many as actually distinguish these two reviews.

For each dimension, first name the concrete, specific feature you actually saw — a short phrase pointing to the specific evidence. Then, grounded in that evidence, name the dimension, describe in one sentence what it captures, and indicate which review shows more of it.

Judge each dimension on its own terms, from its own evidence. Reviews have uneven profiles: it is entirely normal for one to show more of some dimensions and the other more of others, so let the review that shows more of each dimension fall wherever the evidence for that dimension points.

Out of scope — do not treat these as dimensions of difference:
- the topic or subject matter of either paper, its methods, data, results or research area: the two reviews concern different papers by design, so a difference in what the papers are about is never a dimension here;
- the quality of either paper, and whether either review's verdict on its paper is right;
- the names, number and order of the form's fields, which differ between conference years;
- length in itself.

How to report. List each dimension as exactly one item — do not combine dimensions with "and", "/", "&", or a comma; split related dimensions into separate items. For the evidence field, give a short phrase naming the concrete feature you saw. For the dimension field, give a concise general noun phrase naming the dimension (the kind of short label you might use as a rubric column). For the description field, give one sentence saying what that dimension captures. Indicate which review shows more of it.
```

## judge.user

```text
Review A:
[[REVIEW_A]]

Review B:
[[REVIEW_B]]

Following the standard above, list the dimensions on which these two reviews differ as pieces of reviewing and writing, for each giving the concrete feature you saw, the dimension, a one-sentence description, and which review shows more of it. Compare how the reviews are done and written, not the papers' topics or quality. Respond with the JSON object only.
```

## judge.schema

```json
{"name": "review_differences",
 "schema": {"type": "object", "additionalProperties": false, "required": ["differences"],
  "properties": {"differences": {"type": "array", "items": {
   "type": "object", "additionalProperties": false,
   "required": ["evidence", "dimension", "description", "winner"],
   "properties": {"evidence": {"type": "string"}, "dimension": {"type": "string"},
                  "description": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B"]}}}}}}}
```

## taxonomy.system

```text
You organize evaluation dimensions into canonical criteria and output only JSON.
```

## taxonomy.user

```text
You are organizing a flat list of evaluation dimensions into a set of canonical criteria.

These dimensions were produced by judges comparing pairs of peer reviews of papers submitted to a machine-learning conference, the two reviews in each pair concerning different papers. On each comparison a judge named the dimensions on which the two reviews differed as pieces of reviewing and writing. Aggregated across many comparisons, the same underlying construct was named in many slightly different ways. Your job is to group the different phrasings of the SAME underlying construct together.

Below is the full list. Each entry has an INDEX in square brackets, a short NAME, a one-sentence DESCRIPTION of what it captures, and CITATIONS (how many times it was named — for your awareness only).

[[INDEXED_DIMENSION_LIST]]

Instructions:
- Group entries that denote the SAME underlying construct, judging by MEANING, not by surface wording. Different words for the same idea belong in one group; the same word used for different ideas belongs in different groups.
- A dimension named after a shortcoming and a dimension named after the corresponding quality are the same construct.
- Do NOT force everything into a small number of groups, but do NOT split one construct into its facets either. A dimension that does not clearly share a construct with any other — including one tied to the subject matter of a single paper that does not recur as a general feature of reviews — does NOT become its own criterion: place all such genuinely-apart, idiosyncratic dimensions together in a single catch-all group whose canonical name is exactly "Other". Do not create many single-member groups, and do not absorb a genuinely-apart dimension into a loosely-related group to tidy up — send it to "Other".
- Do NOT merge two constructs just because they often co-occur. Group only by shared MEANING, never by how reviews might score.
- Citations are context only. Do not merge a frequently-named dimension into a rarely-named one or vice versa on the basis of counts; counts do not determine grouping.

For each group, give:
- a canonical NAME (a concise noun phrase suitable as a rubric column; use exactly "Other" for the catch-all group),
- a one-sentence DEFINITION of the construct the group captures,
- the list of members, each as its INDEX and its NAME copied verbatim from that index.

Rules on membership (these will be checked programmatically):
- Every input index must appear in exactly one group, exactly once. Place all of them; drop none; duplicate none.
- Do not invent indices that are not in the input.
- Each member's "name" must be the exact input NAME at that index — this is a cross-check, so copy it from the bracketed entry, do not paraphrase.

Output only JSON:
{"criteria": [{"name": "<canonical noun phrase>", "definition": "<one sentence>", "members": [{"index": <int>, "name": "<verbatim input name at that index>"}, ...]}, ...]}
```

## taxonomy.merge

```text
You are merging partial taxonomies of evaluation criteria into one.

The criteria below were produced by grouping, in several separate batches, the dimensions on which judges found pairs of peer reviews (of different machine-learning conference papers) to differ as pieces of reviewing and writing. Each batch produced its own criteria, so the same construct usually appears several times under slightly different names. Each entry has an INDEX in square brackets, a NAME, a one-sentence DEFINITION, and CITATIONS (how many times its dimensions were named — for your awareness only).

[[INDEXED_CRITERION_LIST]]

Instructions:
- Group entries that denote the SAME underlying construct, judging by MEANING, not by surface wording. A criterion named after a shortcoming and one named after the corresponding quality are the same construct.
- Do NOT merge two constructs just because they often co-occur, and do NOT split one construct into its facets.
- An entry that shares its construct with no other entry stays a group of its own.
- Citations are context only; they do not determine grouping.

For each group, give a canonical NAME (a concise noun phrase suitable as a rubric column), a one-sentence DEFINITION, and its members, each as its INDEX and its NAME copied verbatim.

Rules on membership (checked programmatically): every input index appears in exactly one group, exactly once; no invented indices; member names copied verbatim.

Output only JSON:
{"criteria": [{"name": "<canonical noun phrase>", "definition": "<one sentence>", "members": [{"index": <int>, "name": "<verbatim input name at that index>"}, ...]}, ...]}
```
