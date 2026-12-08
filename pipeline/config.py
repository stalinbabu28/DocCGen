"""Resolved run configuration. JSON paths use the config file as their base."""
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from functools import lru_cache, wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    backend: str = "llama_cpp"
    model_path: Path = ROOT / "models/model.gguf"
    tokenizer_path: Path | None = None  # GGUF supplies its own tokenizer
    device: str = "cpu"
    dtype: str = "auto"
    context_length: int = 4096
    gpu_layers: int = 20
    docs_root: Path = ROOT / "docs"
    document_manifest: Path = ROOT / "resources/documents.json"
    passage_map: Path = ROOT / "resources/index-bindings.json"
    retriever: str = "colbert_zero"
    index_root: Path = ROOT / "colbert_data"
    experiment: str = "phase3_colbert"
    zero_index: str = "phase3_colbert_zero"
    ft_index: str = "phase3_colbert_ft"
    collection_path: Path = ROOT / "colbert_data/data/collection.tsv"
    checkpoint_path: Path | None = None  # otherwise use the selected index metadata
    embeddings_path: Path = ROOT / "ansible_embeddings.pkl"
    encoder_path: Path = ROOT / "models/embedding-encoder"
    dataset_path: Path = ROOT / "benchmark_all_repaired.jsonl"
    output_dir: Path = ROOT / "outputs"
    decoder_profile: str = "static"

    def validate_model(self):
        if self.backend != "llama_cpp":
            raise ValueError(f"Unsupported real inference backend: {self.backend}")
        required(self.model_path, "model_path")
        if self.tokenizer_path is not None:
            required(self.tokenizer_path, "tokenizer_path")
            raise ValueError("llama_cpp uses the tokenizer embedded in the GGUF")
        if self.dtype != "auto":
            raise ValueError("llama_cpp uses GGUF weight precision; use dtype=auto")


def required(path, setting, directory=False):
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"Missing {setting}: {path}")
    return path


ALIASES = {"model_path": "MODEL_PATH", "docs_root": "ANSIBLE_DOCS_DIR",
           "embeddings_path": "ANSIBLE_EMBEDDINGS_FILE", "retriever": "RETRIEVER_MODE",
           "index_root": "COLBERT_INDEX_ROOT", "experiment": "COLBERT_EXPERIMENT",
           "zero_index": "COLBERT_ZERO_INDEX_NAME", "ft_index": "COLBERT_FT_INDEX_NAME"}


def resolve(config_file=None, overrides=None, env=None, defaults=None):
    env = os.environ if env is None else env
    config_file = config_file or env.get("DOCCGEN_CONFIG")
    config_path = Path(config_file).resolve() if config_file else None
    named = json.loads(config_path.read_text(encoding="utf8")) if config_path else {}
    overrides = overrides or {}
    known = {f.name for f in fields(Config)}
    if not isinstance(named, dict) or (set(named) | set(overrides)) - known:
        raise ValueError("Unknown setting or invalid config object")
    result = {}
    for f in fields(Config):
        legacy = env.get(ALIASES.get(f.name, ""))
        if f.name == "device" and "USE_GPU" in env:
            legacy = "gpu" if env["USE_GPU"] == "1" else "cpu"
        if f.name == "decoder_profile":
            if env.get("USE_PHASE3_DECODER") == "1":
                legacy = "parser_state"
            elif env.get("USE_DYNAMIC_DECODER") == "1":
                legacy = "dynamic"
        value = overrides.get(f.name)
        if value is None:
            value = env.get("DOCCGEN_" + f.name.upper(), legacy)
        base = ROOT
        if value is None:
            value = named.get(f.name, (defaults or {}).get(f.name, f.default))
            if config_path:
                base = config_path.parent
        if f.type in (Path, Path | None):
            if value is None and f.default is None:
                result[f.name] = None
                continue
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{f.name} requires a filesystem path")
            value = (base / Path(value).expanduser()).resolve()
        elif f.type is int:
            if not isinstance(value, (int, str)) or isinstance(value, bool):
                raise ValueError(f"{f.name} requires an integer")
            value = int(value)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{f.name} requires a nonempty string")
        result[f.name] = value
    cfg = Config(**result)
    if cfg.backend not in {"llama_cpp", "mock"}:
        raise ValueError(f"Unsupported backend: {cfg.backend}")
    if cfg.device not in {"cpu", "gpu"} or cfg.context_length < 1 or cfg.gpu_layers < 0:
        raise ValueError("Invalid device, context_length or gpu_layers")
    if cfg.decoder_profile not in {"static", "dynamic", "parser_state"}:
        raise ValueError("Invalid decoder_profile")
    return cfg


def add_arguments(parser):
    parser.add_argument("--config", help="Named JSON configuration file")
    for f in fields(Config):
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name)


def from_args(args, defaults=None):
    return resolve(args.config, {f.name: getattr(args, f.name) for f in fields(Config)}, defaults=defaults)


_active = ContextVar("doccgen_config", default=None)


@lru_cache(maxsize=1)
def _default():
    return resolve()


def current():
    return _active.get() or _default()


_resources = ContextVar("doccgen_resources", default=None)


@contextmanager
def using(config):
    token = _active.set(config)
    cache_token = _resources.set({})
    try:
        yield config
    finally:
        _resources.reset(cache_token)
        _active.reset(token)


def resource_cache(fn):
    @wraps(fn)
    def call(*args):
        cache = _resources.get()
        if cache is None:
            cache = {}
            _resources.set(cache)
        key = (fn, args)
        if key not in cache:
            cache[key] = fn(*args)
        return cache[key]
    return call
