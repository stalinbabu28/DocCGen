#!/usr/bin/env python3
import argparse
from pathlib import Path

from pipeline.config import resolve, using
from retrieval.colbert_retriever import ColBERTRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--index-root", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--experiment")
    parser.add_argument("--passage-map", type=Path)
    parser.add_argument("--doc-map", type=Path, help="Portable document manifest")
    parser.add_argument("--query", action="append")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    cfg = resolve(args.config, {"index_root": args.index_root, "experiment": args.experiment,
                  "passage_map": args.passage_map, "document_manifest": args.doc_map})
    with using(cfg):
        retriever = ColBERTRetriever(index_name=args.name)
        for query in args.query or ["Copy a file to demo-dest", "Download demo-url to demo-dest",
                                    "Create a file at demo-path"]:
            for row in retriever.retrieve(query, args.k):
                print(row["rank"], row["index_pid"], row["module"], row["score"], row["source"])


if __name__ == "__main__":
    main()
