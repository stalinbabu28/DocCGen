"""Recursive module schemas read from Ansible documentation (paper profile).

Only what the documentation states is encoded. The corpus carries no structured
required_if, required_together or mutually_exclusive rules, so none are modelled.
The legacy pipeline/schema_extractor.py is unchanged and not used here.
"""
import re
from dataclasses import dataclass, field

SCHEMA_VERSION = 1
DOC_MARKUP = re.compile(r"\b[CIMBUOVE]\(")  # ansible-doc formatting such as C(value)

TYPES = {"str": "str", "string": "str", "sid": "str", "path": "path", "bool": "bool", "boolean": "bool",
         "int": "int", "integer": "int", "float": "float", "list": "list", "dict": "dict",
         "raw": "raw", "json": "json", "jsonarg": "json"}

# Documented pseudo-options that do not name a key the user writes.
FREE_FORM_NAMES = ("free_form", "free-form")
ANY_KEY_OPTIONS = {"ansible.builtin.set_fact": "key_value", "ansible.windows.win_dsc": "free_form"}

# Task keywords the output may carry after the module arguments, with the value kind each accepts.
# "name" is already in the prompt. "action" and "local_action" would name a second module.
# "args" supplies module arguments and is offered only for free-form modules.
TASK_KEYWORDS = {
    "any_errors_fatal": "bool", "async": "int", "become": "bool", "become_exe": "str", "become_flags": "str",
    "become_method": "str", "become_user": "str", "changed_when": "condition", "check_mode": "bool",
    "collections": "list", "connection": "str", "debugger": "str", "delay": "int", "delegate_facts": "bool",
    "delegate_to": "str", "diff": "bool", "environment": "raw", "failed_when": "condition",
    "ignore_errors": "bool", "ignore_unreachable": "bool", "listen": "list", "loop": "list",
    "loop_control": "dict", "module_defaults": "raw", "no_log": "bool", "notify": "list", "poll": "int",
    "port": "int", "register": "str", "remote_user": "str", "retries": "int", "run_once": "bool",
    "tags": "list", "throttle": "int", "timeout": "int", "until": "condition", "vars": "dict",
    "when": "condition",
}
LOOKUP_PREFIX = "with_"  # with_items, with_dict, ... : any value


@dataclass(frozen=True)
class Option:
    name: str
    type: str  # one of the values of TYPES
    declared_type: bool  # False when the documentation gave none
    required: bool = False
    choices: tuple = ()  # for lists these restrict each element
    aliases: tuple = ()
    children: dict | None = None  # documented keys; None means any key is allowed
    elements: "Option | None" = None  # list item schema


@dataclass(frozen=True)
class ModuleSchema:
    module: str
    options: dict
    free_form: bool = False  # arguments may be a plain string
    free_form_required: bool = False
    any_keys: bool = False  # arbitrary argument names are legal
    notes: tuple = field(default=())  # documentation problems found while reading


def spellings(option):
    return (option.name,) + option.aliases


def lookup(options):
    """Map every accepted spelling to its option. A canonical name wins over an alias."""
    table = {name: option for name, option in options.items()}
    for option in options.values():
        for alias in option.aliases:
            table.setdefault(alias, option)
    return table


def _kind(raw, nested):
    if raw is None:
        return ("dict" if nested else "raw"), False
    return TYPES.get(str(raw).strip().lower(), "raw"), True


def _option(name, info, notes, path):
    nested = info.get("suboptions")
    nested = nested if isinstance(nested, dict) and nested else None
    kind, declared = _kind(info.get("type"), nested)
    choices = info.get("choices")
    choices = tuple(choices) if isinstance(choices, (list, dict)) else ()
    if any(isinstance(c, str) and DOC_MARKUP.search(c) for c in choices):
        notes.append(f"{path}: choices are prose with markup, left unrestricted")
        choices = ()
    aliases = tuple(str(a) for a in info.get("aliases") or () if str(a) != name)
    children = elements = None
    if kind == "list":
        item_kind, item_declared = _kind(info.get("elements"), nested)
        elements = Option(f"{name}[]", item_kind, item_declared, choices=choices,
                          children=_options(nested, notes, path) if nested else None)
        choices = ()
    elif nested:
        if kind not in ("dict", "raw"):
            notes.append(f"{path}: type {kind} with suboptions, treated as dict")
            kind = "dict"
        children = _options(nested, notes, path)
    return Option(name, kind, declared, info.get("required") is True, choices, aliases, children, elements)


def _options(raw, notes, path=""):
    result = {}
    for name, info in raw.items():
        name = str(name)
        if not isinstance(info, dict):
            notes.append(f"{path}{name}: option entry is not a mapping")
            continue
        result[name] = _option(name, info, notes, f"{path}{name}.")
    claimed = {}
    for option in result.values():
        for alias in option.aliases:
            if alias in result or claimed.setdefault(alias, option.name) != option.name:
                notes.append(f"{path}{option.name}: alias {alias} collides")
    return result


def declared_module(doc):
    return doc["module"] if "." in doc["module"] else f"{doc['collection']}.{doc['module']}"


def load_schema(doc, module=None):
    """Build a ModuleSchema from one documentation JSON object.

    Pass module when the document is filed under an alias of the module it declares;
    the caller's name stays the identity and the difference is noted.
    """
    declared = declared_module(doc)
    module = module or declared
    raw = dict(doc.get("options") or {})
    notes = [f"document declares {declared}"] if declared != module else []
    free_form = free_required = any_keys = False
    pseudo = ANY_KEY_OPTIONS.get(module)
    if pseudo in raw:
        raw.pop(pseudo)
        any_keys = True
    for name in FREE_FORM_NAMES:
        if name in raw:
            info = raw.pop(name) or {}
            free_form = True
            free_required = info.get("required") is True
    return ModuleSchema(module, _options(raw, notes), free_form, free_required, any_keys, tuple(notes))
