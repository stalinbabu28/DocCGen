"""Hugging Face model behind the interface the constrained decoder and raw baseline share.

Both experimental arms use this one class: raw generation is plain greedy decoding over the
same score vectors, DocCGen decoding masks them. Backend, quantization and numerics are
therefore identical between arms.

Heavy imports (torch, transformers) happen inside the constructor, so tests that do not
load a model run in any environment.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from pipeline.scoring import top_token

REPLACEMENT = "�"


def byte_alphabet():
    """GPT-2 byte-to-character table used by byte-level BPE vocabularies, inverted."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    table, extra = {}, 0
    for byte in range(256):
        if byte in keep:
            table[chr(byte)] = byte
        else:
            table[chr(256 + extra)] = byte
            extra += 1
    return table


def build_vocabulary(tokenizer, size):
    """Text each token id adds to the output, as the decoder needs it.

    "" for added and special tokens and for ids past the tokenizer (never written);
    U+FFFD for a token holding only part of a multi-byte character (never legal).
    """
    table = byte_alphabet()
    control = set(tokenizer.added_tokens_decoder) | set(tokenizer.all_special_ids)
    known = len(tokenizer)  # computed once: asking per token is very slow
    pieces = tokenizer.convert_ids_to_tokens(list(range(min(size, known))))
    vocabulary = []
    for token_id in range(size):
        if token_id in control or token_id >= known:
            vocabulary.append("")
            continue
        try:
            raw = bytes(table[c] for c in pieces[token_id])
        except (KeyError, TypeError):
            vocabulary.append("")
            continue
        try:
            vocabulary.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            vocabulary.append(REPLACEMENT)
    return vocabulary


def common_prefix(a, b):
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


@dataclass
class Stats:
    forward_passes: int = 0
    tokens_fed: int = 0
    forward_seconds: float = 0.0
    resets: int = 0
    crops: int = 0

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Loaded:
    load_seconds: float
    vram_after_load_mib: float
    quantization: str
    model_id: str
    revision: str | None
    vocabulary_size: int
    eos_ids: tuple
    notes: list = field(default_factory=list)


class TransformersAdapter:
    def __init__(self, model_path, *, quantization="nf4", device="cuda", max_context=4096):
        import os
        # transformers 5 can fetch optional kernels from the Hub at load time. Runs must be offline
        # and use only the installed packages, so that is switched off before it is imported.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch, self.device, self.max_context = torch, device, max_context
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        options = {"local_files_only": True, "device_map": {"": 0 if device == "cuda" else "cpu"}}
        if quantization == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        elif quantization == "int8":
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantization == "fp16":
            options["dtype"] = torch.float16
        else:
            raise ValueError(f"Unknown quantization {quantization}")
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **options).eval()
        size = self.model.get_output_embeddings().weight.shape[0]
        self.vocabulary = build_vocabulary(self.tokenizer, size)
        end = self.model.generation_config.eos_token_id
        end = [end] if isinstance(end, int) else list(end or [self.tokenizer.eos_token_id])
        self.eos_ids = tuple(dict.fromkeys(end))
        self.eos_id = self.eos_ids[0]
        self.context = ""  # text placed before everything the decoder writes (the chat prefix)
        self.stats = Stats()
        self._cache, self._ids, self._logits = None, [], None
        if device == "cuda":
            torch.cuda.synchronize()
        config = self.model.config
        self.loaded = Loaded(round(time.perf_counter() - started, 2), self.vram_mib(), quantization,
                             str(model_path), getattr(config, "_commit_hash", None), size, self.eos_ids)

    # Memory and bookkeeping.
    def vram_mib(self):
        return round(self.torch.cuda.memory_allocated() / 2 ** 20, 1) if self.device == "cuda" else 0.0

    def peak_vram_mib(self):
        return round(self.torch.cuda.max_memory_allocated() / 2 ** 20, 1) if self.device == "cuda" else 0.0

    def set_context(self, prefix):
        self.context = prefix
        self.reset()

    # Decoder interface.
    def encode(self, text):
        ids = self.tokenizer.encode(self.context + text, add_special_tokens=False)
        if len(ids) > self.max_context:
            raise ValueError(f"Context of {len(ids)} tokens exceeds max_context {self.max_context}")
        return ids

    def reset(self):
        self._cache, self._ids, self._logits = None, [], None
        self.stats.resets += 1

    def scores(self, ids):
        """Next-token logits for ids, reusing the cache for the shared prefix."""
        torch = self.torch
        ids = list(ids)
        if ids == self._ids and self._logits is not None:
            return self._logits
        keep = min(common_prefix(self._ids, ids), len(ids) - 1)  # the last position is always recomputed
        if self._cache is None or keep == 0:
            from transformers import DynamicCache
            self._cache, keep = DynamicCache(), 0
        elif keep < len(self._ids):
            self._cache.crop(keep - len(self._ids))  # transformers >= 5: negative = number of tokens to remove
            self.stats.crops += 1
        new = ids[keep:]
        started = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([new], device=self.model.device),
                             past_key_values=self._cache, use_cache=True)
            logits = out.logits[0, -1].float().cpu().numpy()
        self.stats.forward_seconds += time.perf_counter() - started
        self.stats.forward_passes += 1
        self.stats.tokens_fed += len(new)
        self._ids, self._logits = ids, logits
        return logits

    # Raw arm.
    def generate_free(self, prompt_text, max_new_tokens):
        """Plain greedy decoding from the same scores the constrained decoder uses.

        Returns (generated text, generated ids, ended by an end token).
        """
        ids = self.encode(prompt_text)
        generated = []
        for _ in range(max_new_tokens):
            logits = self.scores(ids + generated)
            token = top_token(logits)
            if token in self.eos_ids:
                return self.tokenizer.decode(generated, skip_special_tokens=True), generated, True
            generated.append(token)
        return self.tokenizer.decode(generated, skip_special_tokens=True), generated, False

    def chat_prefix(self, user, system=None):
        """Chat template text up to where the assistant starts writing."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
