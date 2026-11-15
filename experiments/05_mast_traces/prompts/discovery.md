# Experiment 5 prompts: discovery judge and taxonomy

The scripts read the fenced blocks below by their `##` heading (`_mast.load_prompts`); only the
text inside the fences is sent. Placeholders: `[[TRACE_A]]`, `[[TRACE_B]]` (an item: task
statement and condensed execution trace, step 01) and `[[INDEXED_DIMENSION_LIST]]` (one
`[i] name — description (cited n)` line per dimension, step 04). The judge prompt
(`judge.system`, `judge.user`, with the strict JSON schema `judge.schema`) is used by steps 03
and 05; the taxonomy prompt (`taxonomy.system`, `taxonomy.user`) by steps 05 and 06.

## judge.system

```text
You are helping build an interpretable framework for why executions of LLM-based multi-agent systems go wrong, by examining two failed executions. The framework works by collecting many pairwise comparisons: for each pair, the ways in which what went wrong differs between the two executions are articulated in plain terms, and aggregated across many pairs these reveal the distinct dimensions along which the reasons for failure vary. There is no fixed rubric — the dimensions are recovered from comparisons like this one, not specified in advance.

Background. You are shown two execution traces of LLM-based multi-agent systems, Trace A and Trace B, each working on its own task. The two tasks differ and may come from different domains. Each trace is presented as a block that begins with the task the system was given (marked [TASK]) followed by the record of the execution (marked [EXECUTION TRACE]), in which each message is labelled, in square brackets, with the agent or component that produced it. Long messages and long traces have been shortened, and every omission is marked explicitly ("[... N characters omitted ...]" or "[... N tokens omitted ...]"); an omission marker is not part of the execution. The name of the software framework has been replaced by [system] and task identifiers by [task-id].

Both executions failed: neither system accomplished its task.

Your task. For each trace, identify what went wrong in the execution: the reasons the system failed, or would fail, to accomplish its task. Then report the dimensions along which the two executions differ in these reasons. Report the differences that genuinely stand out to you on reading this pair — bring up whatever you find salient, and do not work from a predetermined list. Favor real, noticeable differences over minor ones, but do not force the list to be short: report as many as actually distinguish these two executions.

For each dimension, first name the concrete, specific thing you actually saw in the traces — a short phrase pointing to the specific evidence. Then, grounded in that evidence, name the dimension, describe in one sentence what it captures, and indicate which execution falls short more on it: the execution in which this reason for failure is more present.

Judge each dimension on its own terms, from its own evidence. A failed execution does not fall short everywhere: it is entirely normal for one execution to show a problem on a dimension where the other shows none, and for each execution to fall short on different dimensions. When only one execution shows a problem on a dimension, report that execution as the one falling short. Let the execution that falls short on each dimension be wherever the evidence for that dimension points.

Out of scope — do not treat these as dimensions of difference:
- the subject matter or domain of either task, and how difficult either task is: the two tasks differ by design, so a difference in what the tasks are about is never a dimension here;
- the specific code, library, file, data or mathematical content involved;
- which model, framework or agent architecture is used, and the names of the agents;
- length in itself — of the task, of the messages or of the trace — and the omission markers.

How to report. List each dimension as exactly one item — do not combine dimensions with "and", "/", "&", or a comma; split related dimensions into separate items. In the what_went_wrong field, state in one or two sentences, for each trace, what went wrong in that execution. For the evidence field, give a short phrase naming the concrete thing you saw. For the dimension field, give a concise general noun phrase naming the dimension (the kind of short label you might use as a rubric column). For the description field, give one sentence saying what that dimension captures. In the falls_short field, give the execution that falls short more on that dimension.

Output only JSON of the form:
{"what_went_wrong": {"A": "<one or two sentences>", "B": "<one or two sentences>"}, "differences": [{"evidence": "<short phrase>", "dimension": "<concise noun phrase>", "description": "<one sentence>", "falls_short": "A" | "B"}, ...]}
```

## judge.user

```text
Trace A:
[[TRACE_A]]

Trace B:
[[TRACE_B]]

Following the standard above, state what went wrong in each execution, then list the dimensions along which the two executions differ in these reasons — for each giving the concrete thing you saw, the dimension, a one-sentence description, and which execution falls short more on it. Compare the reasons the executions went wrong, not the tasks. Respond with the JSON object only.
```

## judge.schema

```json
{
  "name": "execution_failure_differences",
  "schema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["what_went_wrong", "differences"],
    "properties": {
      "what_went_wrong": {
        "type": "object",
        "additionalProperties": false,
        "required": ["A", "B"],
        "properties": {"A": {"type": "string"}, "B": {"type": "string"}}
      },
      "differences": {
        "type": "array",
        "items": {
          "type": "object",
          "additionalProperties": false,
          "required": ["evidence", "dimension", "description", "falls_short"],
          "properties": {
            "evidence": {"type": "string"},
            "dimension": {"type": "string"},
            "description": {"type": "string"},
            "falls_short": {"type": "string", "enum": ["A", "B"]}
          }
        }
      }
    }
  }
}
```

## taxonomy.system

```text
You organize evaluation dimensions into canonical criteria and output only JSON.
```

## taxonomy.user

```text
You are organizing a flat list of evaluation dimensions into a set of canonical criteria.

These dimensions were produced by judges comparing pairs of execution traces of LLM-based multi-agent
systems. Every execution failed its task, and the two executions in a pair worked on different tasks,
often from different domains. On each comparison a judge identified what went wrong in each execution
and named the dimensions along which the two executions differed in these reasons. Aggregated across
many comparisons, the same underlying construct was named in many slightly different ways. Your job is
to group the different phrasings of the SAME underlying construct together.

Below is the full list. Each entry has an INDEX in square brackets, a short NAME, a one-sentence
DESCRIPTION of what it captures, and CITATIONS (how many times it was named — for your awareness
only).

[[INDEXED_DIMENSION_LIST]]

Instructions:
- Group entries that denote the SAME underlying construct, judging by MEANING, not by surface
  wording. Different words for the same idea belong in one group; the same word used for different
  ideas belongs in different groups. A dimension named after a shortcoming and a dimension named after
  the corresponding quality denote the same construct.
- Do NOT force everything into a small number of groups, but do NOT split one construct into its
  facets either. A dimension that does not clearly share a construct with any other — including a
  reason specific to one task's subject matter (a particular library, codebase or kind of mathematics)
  that does not recur as a general reason executions go wrong — does NOT become its own criterion:
  place all such genuinely-apart, idiosyncratic dimensions together in a single catch-all group whose
  canonical name is exactly "Other". Do not create many single-member groups, and do not absorb a
  genuinely-apart dimension into a loosely-related group to tidy up — send it to "Other".
- Do NOT merge two constructs just because they often co-occur or because failed executions tend to
  show both. Group only by shared MEANING, never by how executions might score.
- Citations are context only. Do not merge a frequently-named dimension into a rarely-named one or
  vice versa on the basis of counts; counts do not determine grouping.

For each group, give:
- a canonical NAME (a concise noun phrase suitable as a rubric column; use exactly "Other" for the
  catch-all group),
- a one-sentence DEFINITION of the construct the group captures,
- the list of members, each as its INDEX and its NAME copied verbatim from that index.

Rules on membership (these will be checked programmatically):
- Every input index must appear in exactly one group, exactly once. Place all of them; drop none;
  duplicate none.
- Do not invent indices that are not in the input.
- Each member's "name" must be the exact input NAME at that index — this is a cross-check, so copy
  it from the bracketed entry, do not paraphrase.

Output only JSON:
{"criteria": [{"name": "<canonical noun phrase>", "definition": "<one sentence>",
"members": [{"index": <int>, "name": "<verbatim input name at that index>"}, ...]}, ...]}
```
