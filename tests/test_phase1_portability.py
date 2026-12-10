import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline.config import ROOT, current, resolve, using
from pipeline.full_doccgen import run_pipeline
from pipeline.local_probe import MockRetriever, ScriptedBackend, probe
from retrieval.colbert_retriever import ColBERTRetriever
from retrieval.documents import Documents, build_manifest, index_rows
from scripts.bind_passages import build_binding

FIX = ROOT / "tests/fixtures/portability"


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.cfg = resolve(FIX / "mock.json", env={})

    def test_precedence(self):
        named = self.base / "run.json"
        named.write_text('{"device":"gpu","context_length":1024,"docs_root":"nested/docs"}', encoding="utf-8")
        cfg = resolve(named, {"context_length": 512}, {"DOCCGEN_CONTEXT_LENGTH": "256", "DOCCGEN_DEVICE": "cpu"})
        self.assertEqual((cfg.context_length, cfg.device, cfg.docs_root), (512, "cpu", self.base / "nested/docs"))
        self.assertEqual(resolve(named, env={}).device, "gpu")
        self.assertEqual(resolve(env={}).docs_root, ROOT / "docs")

    def test_real_bm25_candidates_resolve_on_disk(self):
        from pipeline.select_module_candidates import get_ranked_candidates
        with using(replace(self.cfg, retriever="bm25")):
            rows = get_ranked_candidates("ping", k=2)
        self.assertEqual({row["pid"] for row in rows}, {91, 12})
        for row in rows:
            self.assertEqual(Path(row["path"]).stem, row["doc_id"])

    def test_two_sources_can_declare_the_same_module(self):
        original = self.cfg.docs_root / "ansible.builtin.ping.json"
        shutil.copy(original, self.base / original.name)
        shutil.copy(original, self.base / "alias.json")
        common = {"module": "ansible.builtin.ping", "chunk": 0, "text": "ping"}
        result = build_manifest(self.base, [dict(common, source=original.name, pid=32),
                                            dict(common, source="alias.json", pid=101)])
        self.assertEqual(list(result["documents"]), ["ansible.builtin.ping", "alias"])
        self.assertEqual([p["pid"] for p in result["passages"]], [32, 101])

    def test_bad_config(self):
        for settings in [{"context_length": 0}, {"device": "unknown"}, {"typo": 1}, {"decoder_profile": "typo"}]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                resolve(overrides=settings, env={})

    def test_missing_real_weights_and_tokenizer(self):
        cfg = replace(self.cfg, backend="llama_cpp", model_path=self.base / "missing")
        with using(cfg), self.assertRaisesRegex(FileNotFoundError, "model_path"):
            run_pipeline("ping")
        cfg.model_path.touch()
        with using(replace(cfg, tokenizer_path=self.base / "missing-tokenizer")), self.assertRaisesRegex(FileNotFoundError, "tokenizer_path"):
            run_pipeline("ping")

    def test_production_rejects_mock(self):
        with using(self.cfg), self.assertRaisesRegex(ValueError, "real inference backend"):
            run_pipeline("test")

    def test_manifest_relocates_and_checks_hashes(self):
        root = self.base / "new_docs"
        shutil.copytree(self.cfg.docs_root, root)
        docs = Documents(self.cfg.document_manifest, root)
        self.assertEqual(list(docs.by_pid), [91, 12])
        self.assertEqual(docs.by_pid[12]["source"], str(root / "ansible.builtin.debug.json"))
        (root / "ansible.builtin.debug.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            Documents(self.cfg.document_manifest, root)

    def test_manifest_rejects_duplicate_and_escaping_ids(self):
        row = {"source": "/old/server/ansible.builtin.ping.json", "pid": 7, "chunk": 0,
               "module": "ansible.builtin.ping", "text": "test passage"}
        with self.assertRaisesRegex(ValueError, "Duplicate external PID"):
            build_manifest(self.cfg.docs_root, [row, row])
        data = build_manifest(self.cfg.docs_root, [row])
        self.assertNotIn("/old/server", json.dumps(data))
        data["documents"][row["module"]]["path"] = "../outside"
        bad = self.base / "bad.json"
        bad.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "relative document path"):
            Documents(bad, self.cfg.docs_root)

    def test_manifest_command_preserves_existing_output(self):
        legacy = self.base / "original.json"
        legacy.write_text(json.dumps([{"source": "/old/path/ansible.builtin.ping.json", "pid": 91,
                                       "module": "ansible.builtin.ping", "chunk": 0, "text": "ping"}]), encoding="utf-8")
        output = self.base / "documents.json"
        cmd = [sys.executable, "-B", "-m", "retrieval.documents", "--legacy-map", str(legacy),
               "--docs-root", str(self.cfg.docs_root), "--output", str(output)]
        subprocess.run(cmd, cwd=ROOT, check=True)
        originals = (legacy.read_bytes(), output.read_bytes())
        retry = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(retry.returncode, 0)
        self.assertIn("FileExistsError", retry.stderr)
        self.assertEqual(originals, (legacy.read_bytes(), output.read_bytes()))

    def test_missing_manifest(self):
        with self.assertRaisesRegex(FileNotFoundError, "document_manifest"):
            Documents(self.base / "absent", self.base)

    def test_colbert_search_ids_are_explicit_and_verified(self):
        cfg = replace(self.cfg, index_root=self.base, passage_map=self.base / "bindings.json",
                      collection_path=self.base / "collection.tsv")
        folder = self.base / cfg.experiment / "indexes" / cfg.zero_index
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text("{}", encoding="utf-8")
        docs = Documents(cfg.document_manifest, cfg.docs_root)
        collection = {40: docs.by_pid[12]["text"], 3: docs.by_pid[91]["text"]}
        cfg.collection_path.write_text("\n".join(collection.values()), encoding="utf-8")
        evidence = [{"index_pid": 40, "pid": 12, "text": collection[40]},
                    {"index_pid": 3, "pid": 91, "text": collection[3]}]
        binding = build_binding(cfg, cfg.zero_index, evidence)
        cfg.passage_map.write_text(json.dumps({cfg.zero_index: binding}), encoding="utf-8")
        searcher = SimpleNamespace(collection=collection, search=lambda query, k: ([40, 3], [1, 2], [0.9, 0.8]))
        with using(cfg), patch("retrieval.colbert_retriever.open_searcher", return_value=searcher):
            ret = ColBERTRetriever()
            rows = ret.retrieve("debug")
            self.assertEqual([(x["index_pid"], x["pid"]) for x in rows], [(40, 12), (3, 91)])
            self.assertEqual(rows[0]["module"], "ansible.builtin.debug")
            collection[40] = "wrong passage"
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                ret.retrieve("debug")
            searcher.search = lambda query, k: ([999], [1], [0.5])
            with self.assertRaisesRegex(ValueError, "Unmapped search PID"):
                ret.retrieve("debug")
        (folder / "metadata.json").write_text('{"changed":true}', encoding="utf-8")
        with using(cfg), self.assertRaisesRegex(ValueError, "binding mismatch"):
            index_rows(cfg.zero_index)
        with self.assertRaisesRegex(ValueError, "Incomplete index evidence"):
            build_binding(cfg, cfg.zero_index, evidence[:1])

    def test_session_isolation_and_deterministic_probe(self):
        script = ScriptedBackend(["one", "two"], [[0, 4], [2, 1]])
        with using(self.cfg):
            first = probe("debug", MockRetriever([12]), script)
            self.assertEqual(first, probe("debug", MockRetriever([12]), script))
            self.assertEqual(first["scripted_tokens"], script.encode(["two", "one"]))
            self.assertIn("ansible.builtin.debug", first["grammar"])
            self.assertEqual((first["backend"], first["inference"]), ("mock", False))
            with using(replace(self.cfg, device="gpu")):
                self.assertEqual(current().device, "gpu")
            self.assertEqual(current(), self.cfg)

    def test_cli_from_other_directory(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("DOCCGEN_")} | {"PYTHONPATH": str(ROOT)}
        result = subprocess.run([sys.executable, "-B", "-m", "pipeline.local_probe",
                                 "--config", str(FIX / "mock.json"), "--query", "ping", "--pid", "91"],
                                cwd=self.base, env=env, capture_output=True, text=True, check=True)
        self.assertFalse(json.loads(result.stdout)["inference"])

    def test_imports_do_not_load_models(self):
        code = ("import sys; import pipeline.full_doccgen, retrieval.embedding_retriever; "
                "assert not {'llama_cpp','sentence_transformers','colbert'} & set(sys.modules)")
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
