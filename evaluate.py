"""Compare retrieval methods. python evaluate.py  (or: python evaluate.py bm25)"""
import csv, sys, tempfile
from pathlib import Path
from rag.store import KnowledgeBase

modes = sys.argv[1:] or ["dense", "bm25", "hybrid", "rerank"]
kb = KnowledgeBase(tempfile.mkdtemp(), use_dense=modes != ["bm25"])
for path in sorted(Path("data/documents").iterdir()):
    kb.add(path.name, path.read_bytes())
rows = list(csv.DictReader(open("data/evaluation_questions.csv", encoding="utf-8")))
for mode in modes:
    hit1 = hit5 = mrr = 0
    for row in rows:
        found = [c["filename"].split("_")[0] for c in kb.search(row["question"], mode, 5)[0]]
        rank = next((i for i, d in enumerate(found, 1) if d in row["source_document_ids"]), None)
        if rank:
            hit1 += rank == 1
            hit5 += 1
            mrr += 1 / rank
    n = len(rows)
    print(f"{mode:7} Hit@1={hit1/n:.2f}  Hit@5={hit5/n:.2f}  MRR={mrr/n:.2f}")
