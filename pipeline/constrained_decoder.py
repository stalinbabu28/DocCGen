"""Greedy constrained decoding over k retrieved templates (paper section 3.4, A.1.4).

The model is any object with:
    vocabulary      list of token strings, indexed by token id
    eos_id          int
    encode(text)    token ids
    scores(ids)     one logit per vocabulary entry for the next token
    reset()         drop cached state (called after a rewind)

The paper profile has no hints, placeholders, field retries or query heuristics.
"""
from dataclasses import dataclass, field, replace

import yaml

from pipeline import yaml_state as grammar
from pipeline.templates import Layout

NEG_INF = float("-inf")


@dataclass
class Result:
    status: str  # complete, budget_exhausted, dead_end, invalid_yaml
    text: str  # prompt plus generated task
    generated: str
    module: str | None
    spelling: str | None
    tokens_used: int
    trace: list = field(default_factory=list)


def mask(logits, allowed):
    """Logits with every disallowed token at negative infinity; allowed values unchanged."""
    keep = set(allowed)
    return [value if index in keep else NEG_INF for index, value in enumerate(logits)]


def greedy(logits):
    best = max(range(len(logits)), key=lambda i: (logits[i], -i))
    return best


def closest(columns, wanted):
    """Nearest legal column; a tie goes to the deeper one (engineering decision, see U5)."""
    return min(columns, key=lambda c: (abs(c - wanted), -c))


class Decoder:
    def __init__(self, model, max_tokens=512):
        self.model = model
        self.max_tokens = max_tokens
        self.tree = grammar.trie(model.vocabulary, skip={model.eos_id})

    def run(self, templates, layout: Layout):
        initial = grammar.start(templates, layout)
        self.model.reset()
        out, trace, used = "", [], 0
        state = initial
        locked = False  # indentation has just been inserted; the next token must be content

        def write(text, kind, **extra):
            nonlocal out, state
            before = grammar.surviving(state)
            state = grammar.advance(state, text)
            out += text
            after = grammar.surviving(state)
            event = {"kind": kind, "text": text, **extra}
            if len(after) != len(before):
                event["surviving"] = [state.templates[i].spelling for i in after]
            trace.append(event)

        # Static text is copied, not generated: the indent, or the whole line if only one template.
        if len(templates) == 1:
            write(templates[0].static_text(layout), "static")
        elif layout.task_indent:
            write(" " * layout.task_indent, "static")
        ids = list(self.model.encode(layout.prompt + out))

        def rewind(column, reason):
            """Drop the current line's indentation, clear the model cache, insert a legal one."""
            nonlocal out, state, ids, locked
            force = reason != "invalid_indentation"
            kept = out[:out.rfind("\n") + 1]
            state = grammar.advance(initial, kept)
            if force:
                state = replace(state, force=True)
                column = grammar.forced_column(state)
            else:
                column = closest(grammar.valid_columns(state), column)
            trace.append({"kind": "rewind", "reason": reason, "removed": out[len(kept):], "column": column})
            state = replace(state, column=column)
            out = kept + " " * column
            self.model.reset()
            ids = list(self.model.encode(layout.prompt + out))
            locked = True

        def result(status):
            text = out[:len(out.rstrip(" "))]
            if text and not text.endswith("\n"):
                text += "\n"
            full = layout.prompt + text
            if status == "complete":
                try:
                    yaml.safe_load(full)
                except (yaml.YAMLError, ValueError):
                    status = "invalid_yaml"
            chosen = state.templates[state.template] if state.template >= 0 else None
            return Result(status, full, text, chosen and chosen.module, chosen and chosen.spelling, used, trace)

        while used < self.max_tokens:
            logits = list(self.model.scores(ids))
            if len(logits) != len(self.model.vocabulary):
                raise ValueError("Model returned a score vector of the wrong size")
            used += 1
            raw = greedy(logits)
            at_line = state.phase == "line"

            # A completion attempt, detected by end of sequence (and, at a line start, by a
            # blank line or text outdented past the task).
            ending = raw == self.model.eos_id
            if at_line and not ending and not locked:
                text = self.model.vocabulary[raw]
                content = text.lstrip(" ")
                column = state.column + len(text) - len(content)
                if content:
                    dash = content.startswith("-")
                    if content.startswith(("\n", "\r")) or column < layout.task_indent:
                        ending = True
                    elif dash and not grammar.open_frame_at(state, column, True) and grammar.can_end(state):
                        ending = True  # the model began another task
                    elif not any(grammar.open_frame_at(state, column, d) for d in (False, True)):
                        rewind(column, "invalid_indentation")
                        continue
                elif grammar.advance(state, text) is None:
                    rewind(column, "invalid_indentation")
                    continue
                else:
                    ids.append(raw)  # the model chooses its own indentation
                    write(text, "indent", token=raw)
                    continue
            # Right after an inserted indentation the model must write content, so a further
            # end request is simply masked instead of rewinding again.
            if ending and not locked:
                if grammar.can_end(state):
                    trace.append({"kind": "eos"})
                    return result("complete")
                if state.phase in ("value", "module") and grammar.feed(state, "\n"):
                    write("\n", "forced_newline")
                if state.phase == "line" and grammar.forced_column(state) is not None:
                    rewind(None, "required_fields_missing")
                    continue

            allowed = grammar.allowed_tokens(state, self.tree)
            if locked:
                allowed = [i for i in allowed if not self.model.vocabulary[i].startswith(" ")]
            if grammar.can_end(state):
                allowed.append(self.model.eos_id)
            if not allowed:
                return result("dead_end")
            token = greedy(mask(logits, allowed))
            if token == self.model.eos_id:
                trace.append({"kind": "eos", "allowed": len(allowed)})
                return result("complete")
            ids.append(token)
            locked = False
            write(self.model.vocabulary[token], "token", token=token, allowed=len(allowed),
                  **({"masked_choice": raw} if raw != token else {}))
        return result("budget_exhausted")
