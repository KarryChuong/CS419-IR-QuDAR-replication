"""Độ đo đánh giá truy xuất dùng chung cho Cranfield và BEIR.

Mỗi truy vấn q có danh sách trả về L (theo thứ hạng) và tập liên quan Rel(q) (gain > 0 trong qrels).

    P@k   = |L_k ∩ Rel| / k                      (chia cho k kể cả khi trả về ít hơn k, như trec_eval)
    R@k   = |L_k ∩ Rel| / |Rel|
    F1@k  = 2·P@k·R@k / (P@k + R@k)              (tính theo từng truy vấn rồi mới lấy trung bình)
    P/R/F1@all : như trên với L_k thay bằng toàn bộ danh sách chương trình trả về (k = |L|)
    AP    = (1/|Rel|) · Σ_{i: d_i ∈ Rel} P@i     (tài liệu liên quan không được trả về đóng góp 0)
    MAP   = trung bình AP trên mọi truy vấn có trong qrels
    R-Prec = P@|Rel|
    nDCG@k: gain tuyến tính theo mức liên quan, chiết khấu log2(i+1), như pytrec_eval/BEIR
    iP(r) : precision nội suy 11 điểm, iP(r) = max{P@i : R@i ≥ r}, r = 0.0, 0.1, …, 1.0

Truy vấn có trong qrels mà không có trong run được tính 0 ở mọi độ đo.
Chỉ dùng numpy.  Đã đối chiếu với pytrec_eval (map, P_k, recall_k, ndcg_cut_10, Rprec,
iprec_at_recall) trên Cranfield: khớp tới 1e-9 khi không có điểm bằng nhau.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RECALL_LEVELS = [round(0.1 * i, 1) for i in range(11)]


def load_qrels(path) -> dict[str, dict[str, int]]:
    """qrels BEIR (.tsv có dòng tiêu đề: query-id, corpus-id, score)."""
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            if line.strip():
                q, d, s = line.rstrip("\n").split("\t")[:3]
                qrels[q][d] = int(s)
    return dict(qrels)


def query_metrics(ranked: list[str], rels: dict[str, int], ks=(5, 10, 20), ndcg_k: int = 10) -> dict:
    relset = {d for d, g in rels.items() if g > 0}
    n_rel, n_ret = len(relset), len(ranked)
    hits = np.fromiter((d in relset for d in ranked), dtype=bool, count=n_ret)
    cum = np.cumsum(hits) if n_ret else np.zeros(0, dtype=int)
    ranks = np.arange(1, n_ret + 1)
    prec_at = cum / ranks if n_ret else np.zeros(0)

    def tp_at(k: int) -> int:
        return int(cum[min(k, n_ret) - 1]) if n_ret and k > 0 else 0

    def prf(tp: int, k: int):
        p = tp / k if k else 0.0
        r = tp / n_rel if n_rel else 0.0
        return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)

    m = {"n_rel": n_rel, "n_ret": n_ret}
    m["AP"] = float(prec_at[hits].sum() / n_rel) if n_rel else 0.0
    for k in ks:
        m[f"P@{k}"], m[f"R@{k}"], m[f"F1@{k}"] = prf(tp_at(k), k)
    m["P@all"], m["R@all"], m["F1@all"] = prf(tp_at(n_ret), n_ret)
    m["R-Prec"] = tp_at(n_rel) / n_rel if n_rel else 0.0

    gains = [rels.get(d, 0) if rels.get(d, 0) > 0 else 0 for d in ranked[:ndcg_k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted((g for g in rels.values() if g > 0), reverse=True)[:ndcg_k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    m[f"nDCG@{ndcg_k}"] = dcg / idcg if idcg else 0.0

    rec_at = cum / n_rel if n_rel and n_ret else np.zeros(0)
    for r in RECALL_LEVELS:
        mask = rec_at >= r - 1e-12
        m[f"iP@{r:.1f}"] = float(prec_at[mask].max()) if mask.any() else 0.0
    return m


def evaluate(run: dict[str, list], qrels: dict[str, dict[str, int]], ks=(5, 10, 20), ndcg_k: int = 10):
    """run: {qid: [doc_id, ...]} hoặc {qid: [(doc_id, score), ...]} đã xếp theo thứ hạng.

    Trả về (per_query, mean): per_query = {qid: {độ đo: giá trị}}, mean = trung bình macro.
    """
    per_query = {}
    for q in sorted(qrels, key=lambda x: (len(x), x)):
        ranked = [x[0] if isinstance(x, (list, tuple)) else x for x in run.get(q, [])]
        per_query[q] = query_metrics(ranked, qrels[q], ks, ndcg_k)
    keys = [k for k in next(iter(per_query.values())) if k not in ("n_rel", "n_ret")]
    mean = {k: float(np.mean([v[k] for v in per_query.values()])) for k in keys}
    mean["n_ret"] = float(np.mean([v["n_ret"] for v in per_query.values()]))
    mean["n_queries"] = len(per_query)
    return per_query, mean


MAIN_COLUMNS = ["MAP", "P@5", "R@5", "F1@5", "P@10", "R@10", "F1@10", "P@20", "R@20", "F1@20",
                "P@all", "R@all", "F1@all", "R-Prec", "nDCG@10", "n_ret"]


def write_tables(results: dict[str, tuple[dict, dict]], out_dir) -> None:
    """results = {tên phương pháp: (per_query, mean)} → metrics_mean.csv, metrics_per_query.csv, pr_curve.csv"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics_mean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + MAIN_COLUMNS)
        for name, (_, mean) in results.items():
            row = dict(mean, MAP=mean["AP"])
            w.writerow([name] + [f"{row[c]:.4f}" if c != "n_ret" else f"{row[c]:.1f}" for c in MAIN_COLUMNS])
    with open(out / "metrics_per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = None
        for name, (pq, _) in results.items():
            for q, m in pq.items():
                if cols is None:
                    cols = list(m)
                    w.writerow(["method", "qid"] + cols)
                w.writerow([name, q] + [f"{m[c]:.4f}" if isinstance(m[c], float) else m[c] for c in cols])
    with open(out / "pr_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"{r:.1f}" for r in RECALL_LEVELS])
        for name, (_, mean) in results.items():
            w.writerow([name] + [f"{mean[f'iP@{r:.1f}']:.4f}" for r in RECALL_LEVELS])


def print_table(results: dict[str, tuple[dict, dict]], cols=("MAP", "P@10", "R@10", "F1@10",
                                                               "P@all", "R@all", "F1@all", "nDCG@10")) -> None:
    width = max(len(n) for n in results) + 2
    print("method".ljust(width) + "".join(c.rjust(9) for c in cols) + "   n_ret")
    for name, (_, mean) in results.items():
        row = dict(mean, MAP=mean["AP"])
        print(name.ljust(width) + "".join(f"{row[c]:9.4f}" for c in cols) + f"{row['n_ret']:8.1f}")


def _open(path, mode):
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") else open(path, mode, encoding="utf-8")


def save_run(run: dict[str, list], path) -> None:
    """Lưu run {qid: [(doc_id, điểm), ...]}; đuôi .gz thì nén."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as f:
        json.dump({q: [[d, round(float(s), 6)] for d, s in lst] for q, lst in run.items()}, f)


def load_run(path) -> dict[str, list]:
    with _open(path, "r") as f:
        return json.load(f)
