"""Check a parsed task against a module schema. Local measure, not the paper's Schema Correct.

Type rules follow Ansible's usual coercions, so "yes" is a bool and "5" is an int.
Any string holding a Jinja expression is accepted wherever a value is expected.
Dependencies between options are not checked because the documentation has none.
"""
from pipeline.ansible_schema import LOOKUP_PREFIX, TASK_KEYWORDS, lookup

BOOL_WORDS = {"yes": "true", "on": "true", "true": "true", "no": "false", "off": "false", "false": "false"}


def templated(value):
    return isinstance(value, str) and ("{{" in value or "{%" in value)


def _number(value, cast):
    if isinstance(value, bool):
        return False
    try:
        return cast(str(value).strip()) is not None
    except ValueError:
        return False


def _fits(value, kind):
    scalar = isinstance(value, (str, int, float, bool))
    if kind in ("raw", "json"):
        return True
    if kind in ("str", "path"):
        return scalar or hasattr(value, "isoformat")
    if kind == "bool":
        return isinstance(value, bool) or str(value).strip().lower() in BOOL_WORDS or value in (0, 1)
    if kind == "int":
        return _number(value, int)
    if kind == "float":
        return _number(value, float)
    if kind == "list":
        return isinstance(value, list) or scalar
    if kind == "dict":
        return isinstance(value, dict) or (isinstance(value, str) and "=" in value)
    if kind == "condition":
        return scalar or isinstance(value, list)
    raise ValueError(f"Unknown kind {kind}")


def _word(value):
    text = str(value)
    return BOOL_WORDS.get(text.strip().lower(), text)


def _value(option, value, path, found):
    if value is None or templated(value):
        return
    if not _fits(value, option.type):
        found.append(("wrong_type", path))
        return
    if option.choices and _word(value) not in {_word(c) for c in option.choices}:
        found.append(("bad_choice", path))
    if option.type == "list" and option.elements:
        # A comma-separated string is how Ansible accepts a short list.
        items = value if isinstance(value, list) else \
            [part.strip() for part in value.split(",")] if isinstance(value, str) else [value]
        for position, item in enumerate(items):
            _value(option.elements, item, f"{path}[{position}]", found)
    elif option.children is not None and isinstance(value, dict):
        _mapping(option.children, value, path + ".", found)


def _mapping(options, mapping, path, found, any_keys=False):
    table = lookup(options)
    used = {}
    for key, value in mapping.items():
        option = table.get(str(key))
        if option is None:
            if not any_keys:
                found.append(("unknown_option", path + str(key)))
            continue
        if option.name in used:
            found.append(("alias_conflict", path + option.name))
        used[option.name] = value
        _value(option, value, path + str(key), found)
    for option in options.values():
        if option.required and used.get(option.name) is None:
            found.append(("missing_required", path + option.name))


def validate(schema, task, spelling):
    """Return a list of (code, path). task is the parsed mapping holding key spelling."""
    found = []
    if not isinstance(task, dict) or spelling not in task:
        return [("not_a_task", spelling)]
    arguments, extra = task[spelling], task.get("args")
    for key, value in task.items():
        key = str(key)
        if key in (spelling, "name") or (key == "args" and schema.free_form):
            continue
        if key.startswith(LOOKUP_PREFIX):
            continue
        if key not in TASK_KEYWORDS:
            found.append(("unknown_task_keyword", key))
        elif value is not None and not templated(value) and not _fits(value, TASK_KEYWORDS[key]):
            found.append(("bad_keyword_type", key))
    if isinstance(arguments, str) and not templated(arguments):
        if not schema.free_form:
            return found + [("string_arguments", spelling)]
        if extra is not None and not isinstance(extra, dict):
            return found + [("wrong_type", "args")]
        # The string already supplies the command; only keys given under args are checked.
        table = lookup(schema.options)
        for key, value in (extra or {}).items():
            if str(key) not in table:
                found.append(("unknown_option", str(key)))
            else:
                _value(table[str(key)], value, str(key), found)
        return found
    if templated(arguments):
        return found
    if arguments is not None and not isinstance(arguments, dict):
        return found + [("wrong_type", spelling)]
    merged = dict(extra) if schema.free_form and isinstance(extra, dict) else {}
    merged.update(arguments or {})
    if schema.free_form_required and not merged:
        found.append(("missing_required", "free_form"))
    _mapping(schema.options, merged, "", found, schema.any_keys)
    return found
