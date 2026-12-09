# Phase 4: constrained decoder

State on 2026-12-08. The decoder is built and tested against **scripted and random scores only**. No language model has run through it, and the running pipeline does not call it yet.

## Files

|File|Role|
|---|---|
|`pipeline/yaml_state.py`|Immutable character-level state: template choice, keys, values, nesting, required keys, EOS gate, allowed tokens.|
|`pipeline/constrained_decoder.py`|Greedy loop, logit masking, indentation repair, forced required fields, trace, status.|
|`tests/test_phase4_decoder.py`, `tests/scripted_model.py`|Conformance tests and mock models.|
|`evaluation/decoder_coverage.py`|Reference replay and random-score soundness.|

## Model interface (for Phase 5)

`vocabulary` (token strings), `eos_id`, `encode(text)`, `scores(ids)`, `reset()`.

## Paper behaviour implemented

|Paper|Implementation|
|---|---|
|String selection (3.4)|A token is allowed when every character keeps some legal output possible. Disallowed logits are set to negative infinity; the highest allowed token wins.|
|Library selection|Templates of all k modules compete; the chosen module's schema governs the rest.|
|Static text|The indent, or the whole module line when there is one template, is copied.|
|Variable part|Keys from the active schema, closed lists for documented choices, open values elsewhere.|
|Dynamic template (A.1.4)|Indentation enters nested schemas and list items; dedentation returns to the parent.|
|Invalid indentation (A.1.4)|The model picks indentation freely. If the column is illegal, the line start is removed, `reset()` is called and the closest legal column is inserted.|
|Required fields|End of sequence is blocked while any is missing; the decoder then offers only the missing keys.|
|No duplicate keys|At every level, aliases included.|

## Engineering decisions the paper does not make

- Any tokenization of a legal string is allowed, not only the tokenizer's encoding of that string.
- Two equally close indentations: the deeper one.
- A block with missing required keys cannot be closed by dedenting.
- After an inserted indentation, an end request is masked.
- At a line start, a blank line, text outdented past the task, or a new `- ` item counts as an attempt to end.
- Documented `choices` are closed, even to Jinja expressions. Booleans and numbers also accept a quoted value or a quoted `{{ }}` expression.
- A list option also accepts one inline value, `[]` or an expression.
- An item of a list of mappings must be a mapping.
- Status is `complete`, `budget_exhausted`, `dead_end` or `invalid_yaml`. Only `complete` is success.

## Limits

- Repair applies to indentation the model emits as its own tokens. A single token carrying an illegal indent plus text is masked instead.
- Not generated: `null`, block scalars (`|`, `>`), multi-line strings, anchors, comments, non-empty flow collections, more than one task.
- No inter-field dependencies (none in the documentation).
- None of the old hints, placeholders, field retries or query triggers are used.

## Checks

63 tests pass across Phases 1-4.

**Random scores over real schemas** (mock, 1,500 runs): 1,485 completed, 15 ran out of budget, none dead-ended, and no completed output failed to parse or validate. The validator reads the same schemas, so this shows the decoder obeys them, not that they are right.

**Reference replay** (OOD train): of 12,158 tasks that satisfy their schema, 11,699 (96.22%) can be written. That is 83.86% of all 13,950, a ceiling on exact structural match. References are first rewritten as single-line block YAML. Rules were adjusted using these rows, so do not read the figure as held-out.

## Speed: fix before Phase 5

The decoder scans the whole vocabulary at every masked step. With a synthetic 50,000-token vocabulary this took 0.49 s at a key position and 1.29 s inside a free value. Greedy decoding only needs the highest-scoring legal token, so testing tokens in score order would avoid most of that work. The trace's `allowed` count would then need another definition.

## Reproduce

```text
python -B -m unittest discover -s tests -p "test_phase*.py"
python -B -m evaluation.decoder_coverage replay --data data_frozen/v1 --docs-root ../../Structured-generation/nl2structure/guidance_pipeline/docs
python -B -m evaluation.decoder_coverage soundness --data data_frozen/v1 --docs-root ../../Structured-generation/nl2structure/guidance_pipeline/docs --runs 1500
```

Run tests with `discover`; `python -m unittest tests.<name>` picks up an unrelated installed `tests` package.
