import os
import unittest

from pipeline.model_adapter import build_vocabulary, byte_alphabet, common_prefix
from pipeline.prompts import strip_fences, task_layout, user_message


def cached_tokenizer():
    """A byte-level BPE tokenizer from the local Hugging Face cache, or None."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from pathlib import Path
    from transformers import AutoTokenizer
    for place in (os.environ.get("DOCCGEN_TEST_TOKENIZER"), os.environ.get("DOCCGEN_TEST_MODEL"),
                  "C:/AI_Models/Qwen2.5-Coder-3B-Instruct",
                  "Xenova/llama-3-tokenizer"):
        if place and (not Path(place).is_absolute() or Path(place).is_dir()):
            try:
                return AutoTokenizer.from_pretrained(place, local_files_only=True)
            except Exception:
                continue
    return None


class Vocabulary(unittest.TestCase):
    def test_byte_alphabet_is_a_bijection_over_all_bytes(self):
        table = byte_alphabet()
        self.assertEqual((len(table), sorted(table.values())), (256, list(range(256))))
        self.assertEqual(table["Ġ"], 32)  # the "G with dot" that stands for a space
        self.assertEqual(table["Ċ"], 10)  # and for a newline

    def test_round_trip_and_special_tokens_on_a_real_byte_level_tokenizer(self):
        tokenizer = cached_tokenizer()
        if tokenizer is None:
            self.skipTest("no cached byte-level tokenizer")
        vocabulary = build_vocabulary(tokenizer, len(tokenizer) + 5)
        for text in ("name: Copy a file\nansible.builtin.copy:\n  src: /tmp/a b.txt\n  mode: '0644'\n",
                     "  - key: {{ var }}\n    other: café ✓\n", "x\n\n\n  y"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            pieces = [vocabulary[i] for i in ids]
            if "�" in pieces:  # a character split across tokens cannot be written by the decoder
                continue
            self.assertEqual("".join(pieces), text)
        for special in tokenizer.all_special_ids:
            self.assertEqual(vocabulary[special], "")
        self.assertTrue(all(v == "" for v in vocabulary[len(tokenizer):]))  # padding ids past the tokenizer
        self.assertTrue(any(v == "�" for v in vocabulary))  # byte fragments are marked unwritable

    def test_common_prefix(self):
        self.assertEqual((common_prefix([1, 2, 3], [1, 2, 9]), common_prefix([], [1]), common_prefix([5], [5])),
                         (2, 0, 1))


class Prompts(unittest.TestCase):
    def test_every_arm_gets_the_same_message_and_name_line(self):
        message = user_message("  Copy   a file ")
        self.assertIn("Request: Copy a file", message)
        self.assertEqual(task_layout("Copy   a file").prompt, "name: Copy a file\n")

    def test_fences_are_stripped(self):
        self.assertEqual(strip_fences("a: 1\n```\nignored\n"), "a: 1\n")
        self.assertEqual(strip_fences("```yaml\na: 1\n```\n"), "a: 1\n")


if __name__ == "__main__":
    unittest.main()
