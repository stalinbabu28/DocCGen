from pipeline.config import current, resource_cache


@resource_cache
def get_llm():
    cfg = current()
    cfg.validate_model()
    from llama_cpp import Llama
    return Llama(model_path=str(cfg.model_path), n_ctx=cfg.context_length,
                 n_gpu_layers=cfg.gpu_layers if cfg.device == "gpu" else 0, verbose=True)
