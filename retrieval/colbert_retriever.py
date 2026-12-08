from pipeline.config import current, required, resource_cache
from retrieval.documents import checkpoint_for_index, index_rows, resolve_hit


@resource_cache
def open_searcher(experiment, index_name):
    cfg = current()
    if experiment != cfg.experiment:
        raise ValueError("Experiment differs from the configured passage binding")
    index_rows(index_name)
    checkpoint = checkpoint_for_index(cfg, index_name)
    required(checkpoint / "config.json", "ColBERT checkpoint config")
    collection = required(cfg.collection_path, "collection_path")
    from colbert import Searcher
    from colbert.infra import Run, RunConfig
    with Run().context(RunConfig(root=str(cfg.index_root), experiment=experiment, nranks=1)):
        return Searcher(index=index_name, checkpoint=str(checkpoint), collection=str(collection))


class ColBERTRetriever:
    def __init__(self, project_root=None, experiment=None, index_name=None):
        cfg = current()
        self.index_name = index_name or cfg.zero_index
        self.doc_by_pid = index_rows(self.index_name)
        self.searcher = open_searcher(experiment or cfg.experiment, self.index_name)

    def retrieve(self, query, top_k=5):
        result = self.searcher.search(query, k=top_k)
        if len(result) == 3:
            pids, ranks, scores = result
        else:
            pids, scores = result
            ranks = range(1, len(pids) + 1)
        rows = []
        for pid, rank, score in zip(pids, ranks, scores):
            key = int(pid)
            row = resolve_hit(self.doc_by_pid, self.searcher, self.index_name, key)
            rows.append(dict(row, index_pid=key, rank=int(rank), score=float(score)))
        return rows
