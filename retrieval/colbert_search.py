#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pipeline.config import add_arguments, from_args, using
from retrieval.colbert_retriever import ColBERTRetriever

def print_result(rank, pid, score, doc):
    print("=" * 100)
    print(f"Rank   : {rank}")
    print(f"PID    : {pid}")
    print(f"Score  : {score:.4f}")
    print(f"Module : {doc['module']}")
    print(f"Chunk  : {doc['chunk']}")
    print(f"Source : {doc['source']}")
    print("-" * 100)

    text = doc["text"]

    if len(text) > 1200:
        text = text[:1200] + "\n..."

    print(text)
    print()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        required=True,
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=5,
    )

    add_arguments(parser)
    args = parser.parse_args()
    with using(from_args(args)):
        for row in ColBERTRetriever().retrieve(args.query, args.topk):
            print_result(row["rank"], row["index_pid"], row["score"], row)


if __name__ == "__main__":
    main()
