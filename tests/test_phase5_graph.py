"""The CUDA-graph adapter must give the dynamic-cache adapter's scores, including after rewinds.

Needs a CUDA GPU and the local Qwen2.5-Coder-3B weights; skipped otherwise (it loads the model
twice, about 4.3 GiB of VRAM in total).
"""

import os
import unittest
from pathlib import Path

import numpy as np

MODEL = os.environ.get("DOCCGEN_TEST_MODEL", "C:/AI_Models/Qwen2.5-Coder-3B-Instruct")
TOLERANCE = 0.6  # logits; dynamic vs static cache differ by about 0.25 in fp16 on this model


def available():
    try:
        import torch
        return torch.cuda.is_available() and Path(MODEL).is_dir()
    except Exception:
        return False


@unittest.skipUnless(available(), "needs CUDA and the local model")
class GraphMatchesDynamic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from pipeline.graph_adapter import GraphAdapter
        from pipeline.model_adapter import TransformersAdapter
        cls.dynamic = TransformersAdapter(MODEL, quantization="nf4")
        cls.graph = GraphAdapter(MODEL, quantization="nf4")

    def close(self, ids):
        a, b = self.dynamic.scores(ids), self.graph.scores(ids)
        self.assertLess(float(np.abs(a - b).max()), TOLERANCE)
        top = np.sort(a)[-2:]
        if top[1] - top[0] > 1.0:  # skip near-ties, where a 0.25 difference may legitimately flip the pick
            self.assertEqual(int(a.argmax()), int(b.argmax()))

    def test_decode_rewind_and_new_task(self):
        for adapter in (self.dynamic, self.graph):
            adapter.set_context(adapter.chat_prefix("Request: copy a file"))
        ids = self.dynamic.encode("name: copy a file\n")
        tail = self.dynamic.tokenizer.encode("ansible.builtin.copy:\n  src: a.txt\n  dest: /tmp/a.txt\n",
                                             add_special_tokens=False)
        sequence = ids + tail
        self.close(ids)                       # prefill
        for end in range(len(ids) + 1, len(sequence) + 1):
            self.close(sequence[:end])        # one token at a time: the graph path
        self.close(sequence[:len(ids) + 3] + [tail[3]])           # rewind, then diverge
        self.close(sequence[:len(ids) + 3] + [tail[3], tail[4]])  # and continue
        self.close(ids[:-2] + sequence[-5:])                      # rewind past several tokens at once
        self.assertGreater(self.graph.stats.graph_replays, 5)

    def test_new_task_after_reset_is_not_contaminated_by_the_previous_one(self):
        first = self.dynamic.tokenizer.encode(self.dynamic.chat_prefix("Request: delete a file") + "name: x\nfile:\n  path: /a\n",
                                              add_special_tokens=False)
        for adapter in (self.dynamic, self.graph):
            adapter.set_context("")
        self.graph.scores(first[:-3]); self.graph.scores(first[:-2]); self.graph.scores(first[:-1]); self.graph.scores(first)
        for adapter in (self.dynamic, self.graph):
            adapter.reset()
        second = self.dynamic.tokenizer.encode(self.dynamic.chat_prefix("Request: start nginx") + "name: y\n",
                                               add_special_tokens=False)
        self.close(second)
        self.close(second + [second[-1]])

    def test_long_sequences_are_refused_not_corrupted(self):
        with self.assertRaises(ValueError):
            self.graph.scores(list(range(self.graph.graph_length + 1)))


if __name__ == "__main__":
    unittest.main()
