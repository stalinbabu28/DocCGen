"""Greedy constrained decoding over k retrieved templates (paper section 3.4, A.1.4).

The model is any object with:
    vocabulary      list of token strings, indexed by token id; "" marks a token that
                    carries no text (special tokens) and is never written
    eos_ids         tuple of end ids (eos_id, a single int, is accepted instead)
    encode(text)    token ids of the whole context for the text generated so far
    scores(ids)     one logit per vocabulary entry for the next token
    reset()         drop cached state (called after a rewind)

Greedy choice over the allowed tokens equals the best-scoring token that the grammar
accepts, so tokens are tried in score order and the first legal one wins. verify=True
also runs the exhaustive scan and fails if the two ever disagree.

The paper profile has no hints, placeholders, field retries or query heuristics.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import yaml

from pipeline import yaml_state as grammar
from pipeline.scoring import top_token
from pipeline.templates import Layout

NEG_INF = float("-inf")
CHUNKS = (32, 512)  # how many top tokens to rank before ranking the whole vocabulary


@dataclass
class Result:
    status: str  # complete, budget_exhausted, dead_end, invalid_yaml; selected (selection_only)
    text: str  # prompt plus generated task
    generated: str
    module: str | None
    spelling: str | None
    tokens_used: int
    trace: list = field(default_factory=list)
    ids: list = field(default_factory=list)  # model context, filled only for status "selected"


def mask(logits, allowed):
    """Logits with every disallowed token at negative infinity; allowed values unchanged."""
    keep = set(allowed)
    return [value if index in keep else NEG_INF for index, value in enumerate(logits)]


def greedy(logits):
    return max(range(len(logits)), key=lambda i: (logits[i], -i))


def ranked(logits):
    """Token ids by descending score, ties by lower id, produced lazily in growing chunks."""
    logits = np.asarray(logits, dtype=np.float64)
    size, done = len(logits), 0
    for chunk in CHUNKS + (size,):
        if chunk >= size:
            order = np.lexsort((np.arange(size), -logits))
        else:
            threshold = np.partition(logits, size - chunk)[size - chunk]
            candidates = np.nonzero(logits >= threshold)[0]  # every tie at the cut is kept
            order = candidates[np.lexsort((candidates, -logits[candidates]))]
        for token in order[done:]:
            yield int(token)
        done = len(order)
        if done >= size:
            return


def closest(columns, wanted):
    """Nearest legal column; a tie goes to the deeper one (engineering decision, see U5)."""
    return min(columns, key=lambda c: (abs(c - wanted), -c))


class Decoder:
    def __init__(self, model, max_tokens=512, verify=False):
        self.model = model
        self.max_tokens = max_tokens
        self.verify = verify
        eos = getattr(model, "eos_ids", None)
        self.eos = tuple(eos) if eos is not None else (model.eos_id,)
        self._tree = None

    @property
    def tree(self):
        if self._tree is None:
            self._tree = grammar.trie(self.model.vocabulary, skip=set(self.eos))
        return self._tree

    def choose(self, state, logits, locked):
        """(token id, tokens examined) of the best-scoring legal token, or (None, examined)."""
        vocabulary, can_end = self.model.vocabulary, grammar.can_end(state)
        examined = 0
        chosen = None
        for token in ranked(logits):
            examined += 1
            if token in self.eos:
                if can_end:
                    chosen = token
                    break
                continue
            text = vocabulary[token]
            if not text or (locked and text.startswith(" ")):
                continue
            if grammar.advance(state, text) is not None:
                chosen = token
                break
        if self.verify:
            self._check(state, logits, locked, can_end, chosen)
        return chosen, examined

    def _check(self, state, logits, locked, can_end, chosen):
        allowed = grammar.allowed_tokens(state, self.tree)
        if locked:
            allowed = [i for i in allowed if not self.model.vocabulary[i].startswith(" ")]
        if can_end:
            allowed += list(self.eos)
        expected = max(allowed, key=lambda i: (logits[i], -i)) if allowed else None
        if expected != chosen:
            raise AssertionError(f"fast path chose {chosen}, exhaustive scan {expected}")

    def run(self, templates, layout: Layout, selection_only=False):
        """Constrained generation. selection_only stops once one template's module line is written."""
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

        vocabulary = self.model.vocabulary
        while used < self.max_tokens:
            if selection_only and state.phase != "select":
                break
            logits = np.asarray(self.model.scores(ids), dtype=np.float64)
            if len(logits) != len(vocabulary):
                raise ValueError("Model returned a score vector of the wrong size")
            used += 1
            raw = top_token(logits)
            at_line = state.phase == "line"

            # A completion attempt, detected by end of sequence (and, at a line start, by a
            # blank line or text outdented past the task).
            ending = raw in self.eos
            text = vocabulary[raw]
            if at_line and not ending and not locked and text:  # special tokens carry no text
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
                    trace.append({"kind": "eos", "token": raw})
                    return result("complete")
                if state.phase in ("value", "module") and grammar.feed(state, "\n"):
                    write("\n", "forced_newline")
                if state.phase == "line" and grammar.forced_column(state) is not None:
                    rewind(None, "required_fields_missing")
                    continue

            token, examined = self.choose(state, logits, locked)
            if token is None:
                return result("dead_end")
            if token in self.eos:
                trace.append({"kind": "eos", "token": token, "examined": examined})
                return result("complete")
            ids.append(token)
            locked = False
            write(vocabulary[token], "token", token=token, examined=examined,
                  **({"masked_choice": raw} if raw != token else {}))
        if selection_only and state.phase != "select":
            chosen = state.templates[state.template]
            return Result("selected", layout.prompt + out, out, chosen.module, chosen.spelling, used, trace, ids)
        return result("budget_exhausted")
