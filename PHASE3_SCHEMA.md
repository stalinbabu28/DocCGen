# Phase 3: schemas, templates and validation

State on 2026-12-08. Goal agreed with the owner: implement the paper's method faithfully; matching its numbers is not the aim.

## Files

|File|Role|
|---|---|
|`pipeline/ansible_schema.py`|Recursive schema from documentation: types, required, choices, aliases, nested dictionaries and list items, free-form and any-key modules.|
|`pipeline/templates.py`|Prompt forms of Listing 6, indentation columns, one template per module spelling.|
|`pipeline/ansible_validate.py`|Checks a parsed task against a schema.|
|`evaluation/schema_coverage.py`|Share of reference tasks that satisfy the schemas.|
|`tests/test_phase3_schema.py`, `tests/fixtures/schema/`|Hand-written expectations over six real documents plus synthetic nested cases.|

The old `schema_extractor.py`, grammar builder and decoders are unchanged, and **nothing in the running pipeline uses the new files yet**.

## Decisions

Approved by the owner: task keywords such as `when` and `register` may follow the module arguments.

Engineering choices the paper does not make:

- Both the fully qualified and the short module name are templates. A short name is offered only when it identifies one module (`ansible.builtin`, or unique in the corpus).
- `action`, `local_action` and a second `name` are not offered. `args` is accepted for free-form modules only.
- An undocumented type accepts any value; with suboptions it is a dictionary.
- A dictionary or list item without suboptions accepts any key.
- `set_fact.key_value` and `win_dsc.free_form` mean any argument name. `free_form` elsewhere means a string argument.
- An option name beats a colliding alias (12 collisions).
- Choice lists written as prose with markup are not enforced (1 case).
- 116 documents declare a different module from the name they are filed under. The filed name stays the identity.

## Not covered

- **Inter-field dependencies.** The paper mentions them, but the documentation corpus has no `required_if`, `required_together` or `mutually_exclusive` data. None are modelled or invented. The handoff's Phase 3 criterion for dependencies is therefore not met.
- The validator is a local measure. It is not the paper's Schema Correct, and it never runs Ansible.
- Legacy `key=value` strings for ordinary modules are reported as `string_arguments`.
- The validator reads the same schema objects as the decoder will, so it cannot catch extraction errors by itself. The real-document tests and coverage runs are the check on extraction.

## Reference coverage

|Split and part|Tasks|Conform|
|---|---:|---:|
|OOD train|13,950|87.15%|
|OOD test|1,718|85.51%|
|ID test|2,293|86.61%|

Rules were examined on OOD train failures only. The one rule added from them (markup choices) is general. ID test rows overlap other splits' train rows, so these are not three independent samples.

The most common failure is a missing required option (953 OOD train tasks), often credentials that documentation examples omit. Next are undocumented options (649), then type and choice mismatches. Sampled cases were disagreements between the documentation and its examples; not every case was reviewed.

**Consequence for Phase 4:** a decoder that follows the paper forces required options, so it cannot reproduce roughly one reference task in seven exactly. Keep the rule and report this ceiling beside any accuracy figure.

## Reproduce

```text
python -B -m unittest discover -s tests -p "test_phase*.py"
python -B -m evaluation.schema_coverage --data data_frozen/v1 --docs-root ../../Structured-generation/nl2structure/guidance_pipeline/docs --split ood --part train
```
