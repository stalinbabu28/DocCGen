"""Character-level state of one constrained Ansible task.

feed(state, char) returns the next state, or None when no legal output continues that
way. A token is allowed when all of its characters can be fed, which is the paper's
"forms a prefix of a legal string" test applied to any tokenization. States are
immutable, so testing a token never disturbs the current one.

YAML written here is a block subset: one task, one line per scalar, no block scalars,
anchors, comments or flow collections other than "[]" and "{}".
"""
import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache

import yaml

from pipeline.ansible_schema import LOOKUP_PREFIX, TASK_KEYWORDS, ModuleSchema, Option, lookup

LOOKUPS = ("items", "dict", "file", "fileglob", "together", "subelements", "sequence", "nested",
           "first_found", "together", "indexed_items", "flattened", "random_choice", "lines", "filetree")
BOOLS = ("true", "false", "yes", "no", "True", "False")
NULLS = {"null", "Null", "NULL", "~", "=", "<<"}
RESERVED_KEYS = {"true", "false", "yes", "no", "on", "off", "null", "y", "n"}
KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*\Z")
EXTRA_SPACES = 8  # how far past the deepest legal column an indentation may run before repair


# Value specifications: what may follow "key:".
@dataclass(frozen=True)
class Spec:
    kind: str  # choice, bool, int, float, scalar, map, list, any, condition
    choices: tuple = ()
    options: tuple = ()  # (name, Option) pairs of a documented mapping
    open: bool = False  # mapping accepts undocumented keys
    item: "Spec | None" = None


def render(value):
    """The spellings of one documented choice that YAML reads back as that value."""
    if isinstance(value, bool):
        return ("true", "yes") if value else ("false", "no")
    text = str(value)
    try:
        plain = text == text.strip() and "\n" not in text and str(yaml.safe_load(f"k: {text}")["k"]) == text
    except (yaml.YAMLError, ValueError, TypeError, KeyError):
        plain = False
    quoted = json.dumps(text, ensure_ascii=False)
    single = "'" + text.replace("'", "''") + "'"
    return ((text,) if plain and text else ()) + (quoted, single)


def spec_of(option):
    if option.choices and option.type != "list":
        return Spec("choice", tuple(s for c in option.choices for s in render(c)))
    kind = option.type
    if kind == "bool":
        return Spec("bool")
    if kind in ("int", "float"):
        return Spec(kind)
    if kind in ("str", "path"):
        return Spec("scalar")
    if kind == "list":
        item = spec_of(option.elements) if option.elements else Spec("scalar")
        return Spec("list", item=item)
    if kind == "dict":
        children = option.children
        return Spec("map", options=tuple((children or {}).items()), open=children is None)
    return Spec("any")


def keyword_spec(kind):
    return {"bool": Spec("bool"), "int": Spec("int"), "str": Spec("scalar"),
            "condition": Spec("condition"), "list": Spec("list", item=Spec("scalar")),
            "dict": Spec("map", open=True), "raw": Spec("any")}[kind]


# Scalar recognizers.
def _unwritable(text):
    """Control characters, line separators and the replacement character of a partial byte."""
    return any(ord(c) < 32 or c in "\x7f\x85\u2028\u2029\ufeff\ufffd" for c in text)


def _quoted(text):
    """(is a legal prefix, is complete) for a one-line quoted scalar."""
    if _unwritable(text):
        return False, False
    quote, body, index = text[0], text[1:], 0
    while index < len(body):
        char = body[index]
        if quote == '"' and char == "\\":
            if index + 1 == len(body):
                return True, False
            if body[index + 1] not in '"\\/nt':
                return False, False
            index += 2
            continue
        if char == quote:
            if quote == "'" and body[index + 1:index + 2] == "'":
                index += 2
                continue
            return index + 1 == len(body), index + 1 == len(body)
        index += 1
    return True, False


def _scalar(text):
    if any(ord(c) < 32 or c in "\x7f\x85  ﻿�" for c in text):
        return False, False
    if text[0] in "\"'":
        return _quoted(text)
    if text[0] in "?:,[]{}#&*!|>%@` " or ": " in text or " #" in text or (text[0] == "-" and text[1:2] == " "):
        return False, False
    complete = not (text.endswith((":", " ")) or text == "-" or text in NULLS)
    return True, complete


def _expression(text):
    """(legal prefix, complete) of a quoted Jinja expression."""
    if text[0] not in "\"'":
        return False, False
    ok, done = _quoted(text)
    head = text[0] + "{{"
    return ok and (head.startswith(text) or text.startswith(head)), done and text.startswith(head)


def _either(first, second):
    return first[0] or second[0], first[1] or second[1]


def _words(words, text):
    return any(w.startswith(text) for w in words), text in words


def _number(kind, text):
    """(prefix, complete). Every accepted prefix can still become complete: no leading zeros."""
    whole = r"(0|[1-9]\d*)"
    fraction = r"(\.\d*)?" if kind == "float" else ""
    done = rf"-?{whole}" + (r"(\.\d+)?" if kind == "float" else "")
    return bool(re.fullmatch(rf"-?({whole}{fraction})?", text)), bool(re.fullmatch(done, text))


def match(spec, text):
    """(legal prefix, complete value) of text for an inline value."""
    if spec.kind == "choice":  # documented choices are closed, as in the paper
        return _words(spec.choices, text)
    if spec.kind == "bool":
        quoted = tuple(q + word + q for word in BOOLS for q in "\"'")
        return _either(_words(BOOLS + quoted, text), _expression(text))
    if spec.kind in ("int", "float"):
        found = _number(spec.kind, text)
        if text[0] in "\"'":  # a quoted number is coerced by Ansible
            closed = len(text) > 1 and text.endswith(text[0])
            inner = _number(spec.kind, text[1:-1] if closed else text[1:])
            # After the closing quote nothing may follow, so a closed value must be complete.
            found = (inner[1], inner[1]) if closed else (inner[0], False)
        return _either(found, _expression(text))
    if spec.kind == "map":  # inline only an empty mapping or an expression
        empty = () if any(o.required for _, o in spec.options) else ("{}",)
        return _either(_words(empty, text), _expression(text))
    if spec.kind == "list":
        # "[]", an expression, or the single value Ansible reads as a one-item list.
        found = _either(_words(("[]",), text), _expression(text))
        if spec.item and spec.item.kind in ("choice", "bool", "int", "float", "scalar"):
            found = _either(found, match(spec.item, text))
        return found
    if spec.kind == "any":
        return _either(_words(("[]", "{}"), text), _scalar(text))
    return _scalar(text)


@dataclass(frozen=True)
class Frame:
    kind: str  # task, map, list
    column: int
    options: tuple = ()  # (name, Option)
    open: bool = False
    used: frozenset = frozenset()
    item: Spec | None = None
    keywords: bool = False  # the task-level mapping

    def missing(self):
        return tuple(n for n, o in self.options if o.required and n not in self.used)


@dataclass(frozen=True)
class State:
    templates: tuple
    layout: object
    phase: str = "select"  # select, module, line, dash, key, colon, value
    buffer: str = ""
    template: int = -1
    frames: tuple = ()
    pending: tuple | None = None  # (column of owning key, Spec, may be left empty)
    spec: Spec | None = None
    column: int = 0  # spaces seen on the current line
    force: bool = False  # only missing required keys may be written
    string_arguments: bool = False

    @property
    def schema(self) -> ModuleSchema:
        return self.templates[self.template].schema

    @property
    def spelling(self):
        return self.templates[self.template].spelling


def start(templates, layout):
    if not templates:
        raise ValueError("No candidate templates")
    return State(tuple(templates), layout)


def surviving(state):
    """Indexes of templates still compatible with the output."""
    if state.template >= 0:
        return (state.template,)
    return tuple(i for i, t in enumerate(state.templates)
                 if t.static_text(state.layout).startswith(state.buffer))


# Structure.
def open_frame_at(state, column, dash):
    """The state after closing and opening blocks for a line starting at column, or None."""
    frames, pending = state.frames, state.pending
    if pending:
        owner, spec, optional = pending
        if dash and spec.kind in ("list", "any", "condition") and column in (owner, owner + 2):
            item = spec.item or Spec("any" if spec.kind == "any" else "scalar")
            return replace(state, frames=frames + (Frame("list", column, item=item),), pending=None)
        if not dash and spec.kind in ("map", "any") and column == owner + 2:
            frame = Frame("map", column, spec.options, spec.open or spec.kind == "any")
            return replace(state, frames=frames + (frame,), pending=None)
        if not optional:
            return None
    while frames and (frames[-1].column > column or
                      (frames[-1].kind == "list" and frames[-1].column == column and not dash)):
        if frames[-1].missing():
            return None  # a block with outstanding required keys may not close
        frames = frames[:-1]
    if not frames or frames[-1].column != column or (frames[-1].kind == "list") != dash:
        return None
    return replace(state, frames=frames, pending=None)


def valid_columns(state):
    deepest = max([f.column for f in state.frames] + [state.pending[0] if state.pending else 0]) + 2
    return tuple(c for c in range(deepest + 1)
                 if any(open_frame_at(state, c, dash) and _has_room(open_frame_at(state, c, dash))
                        for dash in (False, True)))


def _has_room(state):
    """Whether the innermost block can still take a line."""
    frame = state.frames[-1]
    if state.force and frame.missing():
        return True
    if state.force and frame.used:
        return False
    if frame.kind == "list" or frame.open:
        return True
    return any(name not in frame.used for name, _ in frame.options) or (
        frame.keywords and any(k not in frame.used for k in keyword_names(state)))


def forced_column(state):
    """Where the next outstanding obligation must be written, or None if none."""
    if state.pending and not state.pending[2]:
        owner, spec, _ = state.pending
        return owner if spec.kind in ("list", "condition") else owner + 2
    for frame in reversed(state.frames):
        if frame.missing():
            return frame.column
    return None


def can_end(state):
    """EOS gate: every obligation is met and the output stops at a legal boundary."""
    if state.phase == "line":
        return not (state.pending and not state.pending[2]) and not any(f.missing() for f in state.frames)
    finished = feed(state, "\n") if state.phase in ("value", "module") else None
    return finished is not None and finished.phase == "line" and can_end(finished)


def keyword_names(state):
    names = list(TASK_KEYWORDS) + [LOOKUP_PREFIX + n for n in dict.fromkeys(LOOKUPS)]
    if state.schema.free_form and state.string_arguments:
        names.append("args")
    return names


_TABLES = {}


def _table(options):
    """lookup() cached by object identity, since options hold dictionaries and cannot be hashed."""
    key = tuple(id(option) for _, option in options)
    found = _TABLES.get(key)
    if found is None:
        found = _TABLES[key] = (lookup(dict(options)), options)  # keep options alive with their ids
    return found[0]


def _forcing(state):
    """Forcing narrows keys only where something is missing; a new empty block takes any key."""
    return state.force and bool(state.frames[-1].missing())


@lru_cache(maxsize=None)
def key_forms(name):
    """How a key must be written: bare, or quoted when YAML would read it as another type."""
    try:
        bare = list(yaml.safe_load(f"{name}: 1")) == [name]
    except (yaml.YAMLError, ValueError, TypeError):
        bare = False
    if bare:
        return (name,)
    return ("'" + name.replace("'", "''") + "'", json.dumps(name, ensure_ascii=False))


_KEY_CACHE = {}


def _key_choices(state):
    """Spellings that may be written now: {spelling: (canonical name, Spec)}.

    The answer depends only on the open frame, the template and two flags, not on the characters
    typed so far, yet decoding asks for it once per character of every candidate token. It is
    therefore cached per (frame, template, flags). The cache holds the frame and the templates so
    their ids cannot be reused, and is dropped when it grows large.
    """
    return _key_entry(state)[0]


def _key_entry(state):
    frame = state.frames[-1]
    key = (id(frame), state.force, state.template, id(state.templates), state.string_arguments)
    entry = _KEY_CACHE.get(key)
    if entry is None:
        if len(_KEY_CACHE) > 4096:
            _KEY_CACHE.clear()
        choices = _compute_key_choices(state)
        prefixes = {name[:i] for name in choices for i in range(len(name) + 1)}
        entry = _KEY_CACHE[key] = (choices, prefixes, frame, state.templates)
    return entry


def _compute_key_choices(state):
    frame = state.frames[-1]
    result = {}
    for spelling, option in _table(frame.options).items():
        if option.name in frame.used or (_forcing(state) and not option.required):
            continue
        for form in key_forms(spelling):
            result[form] = (option.name, spec_of(option))
    if frame.keywords and not _forcing(state):
        for name in keyword_names(state):
            if name in frame.used:
                continue
            if name == "args":
                options = tuple(state.schema.options.items())
                result[name] = (name, Spec("map", options=tuple(
                    (n, Option(o.name, o.type, o.declared_type, False, o.choices, o.aliases, o.children,
                               o.elements)) for n, o in options), open=state.schema.any_keys))
            elif name.startswith(LOOKUP_PREFIX):
                result[name] = (name, Spec("any"))
            else:
                result[name] = (name, keyword_spec(TASK_KEYWORDS[name]))
    return result


def _key_prefix(state, text):
    frame = state.frames[-1]
    if text in _key_entry(state)[1]:  # text is a prefix of some spelling that may be written now
        return True
    return frame.open and not _forcing(state) and bool(KEY.match(text))


def _finish_key(state):
    frame, text = state.frames[-1], state.buffer
    found = _key_choices(state).get(text)
    if found:
        name, spec = found
    elif frame.open and not _forcing(state) and KEY.match(text) and text.lower() not in RESERVED_KEYS \
            and text not in _table(frame.options) and text not in frame.used:
        name, spec = text, Spec("any")
    else:
        return None
    frames = state.frames[:-1] + (replace(frame, used=frame.used | {name}),)
    return replace(state, frames=frames, phase="colon", spec=spec, buffer="", force=False)


def _after_module(state, string_form):
    schema, layout = state.schema, state.layout
    task = Frame("task", layout.task_indent, used=frozenset({"name", state.spelling}), keywords=True)
    return replace(state, frames=(task,), string_arguments=string_form)


def _end_line(state, **changes):
    return replace(state, phase="line", buffer="", column=0, **changes)


def _item_mapping(state):
    """Reread an undocumented list item "key:" as the first key of a mapping."""
    if state.spec.kind != "item_any" or not state.buffer.endswith(":"):
        return None
    frame = Frame("map", state.frames[-1].column + 2, open=True)
    inner = replace(state, frames=state.frames + (frame,), phase="key", buffer=state.buffer[:-1], spec=None)
    return _finish_key(inner)


def feed(state, char):
    phase, text = state.phase, state.buffer + char
    if phase == "select":
        matches = [i for i, t in enumerate(state.templates) if t.static_text(state.layout).startswith(text)]
        if not matches:
            return None
        done = [i for i in matches if state.templates[i].static_text(state.layout) == text]
        if done:
            return replace(state, phase="module", template=done[0], buffer="")
        return replace(state, buffer=text)
    if phase == "module":
        schema = state.schema
        required = any(o.required for o in schema.options.values()) or schema.free_form_required
        if char == "\n":
            after = _after_module(state, False)
            if schema.options or schema.any_keys or required:
                spec = Spec("map", options=tuple(schema.options.items()), open=schema.any_keys)
                return _end_line(after, pending=(state.layout.task_indent, spec, not required))
            return _end_line(after)
        if char == " " and schema.free_form:
            return replace(_after_module(state, True), phase="value", spec=Spec("scalar"), buffer="")
        return None
    if phase == "line":
        if char == " ":
            limit = max([f.column for f in state.frames] + [state.pending[0] + 2 if state.pending else 0])
            return replace(state, column=state.column + 1) if state.column < limit + EXTRA_SPACES else None
        dash = char == "-"
        opened = open_frame_at(state, state.column, dash)
        if opened is None:
            return None
        if dash:
            # While forcing required fields, a new item is legal only to fill the required list itself.
            if opened.force and not state.pending:
                return None
            return replace(opened, phase="dash", buffer="", force=False)
        return replace(opened, phase="key", buffer=char) if _key_prefix(opened, char) else None
    if phase == "dash":
        return replace(state, phase="item", buffer="") if char == " " else None
    if phase == "item":
        frame = state.frames[-1]
        spec = frame.item
        if spec.kind == "map":  # items of a mapping list are mappings, so their obligations apply
            column = frame.column + 2
            inner = replace(state, frames=state.frames + (Frame("map", column, spec.options, spec.open),),
                            phase="key", buffer=char)
            return inner if _key_prefix(inner, char) else None
        if spec.kind == "list":
            spec = Spec("scalar")
        elif spec.kind == "any":
            spec = Spec("item_any")  # a scalar, until "key: " shows it is a mapping
        return replace(state, phase="value", spec=spec, buffer=char) if match(spec, char)[0] else None
    if phase == "key":
        if char == ":":
            return _finish_key(state)
        return replace(state, buffer=text) if _key_prefix(state, text) else None
    if phase == "colon":
        spec = state.spec
        if char == " " and spec.kind != "colon":
            return replace(state, phase="value", buffer="")
        if char == "\n" and spec.kind in ("map", "list", "any", "condition"):
            return _end_line(state, pending=(state.frames[-1].column, spec, False), spec=None)
        return None
    if phase == "value":
        if char == "\n":
            if not state.buffer or not match(state.spec, state.buffer)[1]:
                keyed = _item_mapping(state)
                return feed(keyed, "\n") if keyed else None
            return _end_line(state, spec=None)
        if match(state.spec, text)[0]:
            return replace(state, buffer=text)
        if char == " ":
            keyed = _item_mapping(state)
            return feed(keyed, " ") if keyed else None
        return None
    raise ValueError(f"Unknown phase {phase}")


def advance(state, text):
    for char in text:
        state = feed(state, char)
        if state is None:
            return None
    return state


def trie(vocabulary, skip=()):
    """Prefix tree over token strings so shared prefixes are tested once."""
    root = {}
    for token_id, text in enumerate(vocabulary):
        if token_id in skip or not text:
            continue
        node = root
        for char in text:
            node = node.setdefault(char, {})
        node.setdefault(None, []).append(token_id)
    return root


def allowed_tokens(state, root):
    allowed, stack = [], [(root, state)]
    while stack:
        node, current = stack.pop()
        for char, child in node.items():
            if char is None:
                continue
            following = feed(current, char)
            if following is not None:
                allowed.extend(child.get(None, ()))
                stack.append((child, following))
    return sorted(allowed)
