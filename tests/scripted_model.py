"""Test-only stand-ins for a language model. backend=mock, inference=false."""
import random

WORDS = ["name", "state", "present", "absent", "src", "dest", "port", "proto", "tcp", "udp", "host", "true",
         "false", "yes", "register", "when", "file", "file_info", "ansible", ".builtin.", "copy", "thing",
         "rules", "target", ": ", ":\n", "\n  ", "\n    ", "- ", "\n- ", "  - ", "    ", "{{ ", " }}", "[]", "{}"]
CHARS = [chr(c) for c in range(32, 127)] + ["\n"]
VOCABULARY = CHARS + [w for w in WORDS if w not in CHARS] + ["<eos>"]


class Base:
    vocabulary = VOCABULARY
    eos_id = len(VOCABULARY) - 1

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def encode(self, text):
        """Longest match, which is enough to rebuild a context."""
        ids, position = [], 0
        words = sorted(range(self.eos_id), key=lambda i: -len(self.vocabulary[i]))
        while position < len(text):
            found = next((i for i in words if text.startswith(self.vocabulary[i], position)), None)
            if found is None:
                ids.append(self.vocabulary.index("?"))
                position += 1
            else:
                ids.append(found)
                position += len(self.vocabulary[found])
        return ids

    def text_of(self, ids):
        return "".join(self.vocabulary[i] for i in ids)


class Script(Base):
    """Prefers to continue a wished-for output; illegal wishes are what masking must stop.

    wish is generated text (without the prompt). Progress through it is the longest
    in-order match with what has been written, so characters the decoder inserts or
    refuses are skipped. After the wish is exhausted it asks for end of sequence.
    """

    def __init__(self, prompt, wish, fallback="\nx: -"):
        super().__init__()
        self.prompt, self.wish, self.fallback = prompt, wish, fallback

    def scores(self, ids):
        position = 0
        for char in self.text_of(ids)[len(self.prompt):]:
            if position < len(self.wish) and char == self.wish[position]:
                position += 1
        rest = self.wish[position:]
        logits = [0.0] * len(self.vocabulary)
        for index, token in enumerate(self.vocabulary[:-1]):
            if rest and rest.startswith(token):
                logits[index] = 100.0 + len(token)
            elif len(token) == 1 and token in self.fallback:  # earlier in fallback is preferred
                logits[index] = 10.0 - self.fallback.index(token)
        if not rest:
            logits[self.eos_id] = 100.0
        return logits


class Fixed(Base):
    """Replays a function of the generated text, for precise adversarial steps."""

    def __init__(self, prompt, choose):
        super().__init__()
        self.prompt, self.choose = prompt, choose
        self.seen = []

    def scores(self, ids):
        written = self.text_of(ids)[len(self.prompt):]
        self.seen.append(written)
        logits = [0.0] * len(self.vocabulary)
        for rank, token in enumerate(self.choose(written)):
            logits[self.vocabulary.index(token)] = 100.0 - rank
        return logits


class Random(Base):
    def __init__(self, seed, eos_bias=0.0):
        super().__init__()
        self.random = random.Random(seed)
        self.eos_bias = eos_bias

    def scores(self, ids):
        logits = [self.random.random() for _ in self.vocabulary]
        for index, token in enumerate(self.vocabulary):
            if token == "\n":
                logits[index] += 0.8
        logits[self.eos_id] += self.eos_bias
        return logits
