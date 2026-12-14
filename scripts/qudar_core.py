"""Công thức của QuDAR dùng chung cho các script đánh giá ở Step 11–12
(cranfield_qudar_eval.py, cranfield_examples.py, beir_map_prf.py).

Chép nguyên từ các thực nghiệm trên BEIR, không viết lại:
  lưới trọng số     1.331 điểm (α, β1, β2) bước 0.1, w = ((1−α)(1−β1), α(1−β2), (1−α)β1, αβ2) theo thứ tự
                    OS, OD, ES, ED; COARSE = 216 điểm lưới thô dùng cho Model A/B (Step 6)
  QuDAR-confidence  softmax(margin top1 − top2 trên điểm đã chuẩn hóa / τ = 2)
  QuDAR-llm         softmax(điểm LLM / τ = 3); paper_order = thứ tự xáo trộn theo qid như llm_score.py --mode paper
  grid_metrics      Recall@10, nDCG@10, P@1 của nhiều bộ trọng số cùng lúc (= grid_sweep.query_metrics)
  đặc trưng         query_features, llm_features của Model A/B (= step6.py)
"""
from __future__ import annotations

import random

import numpy as np

SRC = ["OS", "OD", "ES", "ED"]
KEYS = [("sparse_docs", "sparse_scores", "sparse_scores_normalized"),
        ("dense_docs", "dense_scores", "dense_scores_normalized"),
        ("pgt_sparse_docs", "pgt_sparse_scores", "pgt_sparse_scores_normalized"),
        ("pgt_dense_docs", "pgt_dense_scores", "pgt_dense_scores_normalized")]
QWORDS = ("what", "how", "why", "when", "where", "who", "which", "is", "can", "does", "do", "should")


def make_grid(step=0.1):
    vals = np.round(np.arange(0, 1 + 1e-9, step), 4)
    grid = np.array([(a, b1, b2) for a in vals for b1 in vals for b2 in vals])
    a, b1, b2 = grid.T
    return grid, np.stack([(1 - a) * (1 - b1), a * (1 - b2), (1 - a) * b1, a * b2], axis=1)


GRID, GRID_W = make_grid()
COARSE = np.flatnonzero(np.all(np.isclose(np.round(GRID * 5) / 5, GRID), axis=1))   # 216 points, as Step 6


def to_weights(a, b1, b2):
    return np.array([(1 - a) * (1 - b1), a * (1 - b2), (1 - a) * b1, a * b2])


def softmax(x, tau):
    z = (np.asarray(x, float) - np.max(x)) / tau
    e = np.exp(z)
    return e / e.sum()


def confidence_weights(entry, topk=10, tau=2.0):
    margins = []
    for _, rk, nk in KEYS:
        s = np.asarray(entry.get(nk) or entry.get(rk) or [], float)[:topk]
        margins.append(0.0 if s.size == 0 else float(s[0]) if s.size == 1 else max(float(s[0] - s[1]), 0.0))
    return softmax(margins, tau)


def llm_weights(scores, tau=3.0):
    s = np.clip(np.asarray(scores, float), 0, None)
    return np.ones(4) / 4 if np.all(s == 0) else softmax(s, tau)


def paper_order(qid):
    order = ["OS", "OD", "ES", "ED"]
    random.Random(qid).shuffle(order)
    return order


def grid_metrics(entry, rel, weights, k=10):
    """scripts/grid_sweep.query_metrics: metrics of many weight vectors at once (G x 3)."""
    doc_index, rows, cols, vals = {}, [], [], []
    for col, (dk, _, nk) in enumerate(KEYS):
        for doc, score in zip(entry[dk], entry[nk]):
            rows.append(doc_index.setdefault(doc, len(doc_index)))
            cols.append(col)
            vals.append(score)
    S = np.zeros((len(doc_index), 4))
    np.add.at(S, (np.array(rows), np.array(cols)), np.array(vals, dtype=float))
    fused = S @ weights.T
    kk = min(k, fused.shape[0])
    top = np.argpartition(-fused, kk - 1, axis=0)[:kk]
    order = np.argsort(-np.take_along_axis(fused, top, axis=0), axis=0, kind="stable")
    top = np.take_along_axis(top, order, axis=0)
    gains = np.zeros(len(doc_index))
    for doc, g in rel.items():
        if g > 0 and doc in doc_index:
            gains[doc_index[doc]] = g
    n_rel = sum(1 for g in rel.values() if g > 0)
    out = np.zeros((weights.shape[0], 3))
    if n_rel == 0:
        return out
    tg = gains[top]
    disc = 1 / np.log2(np.arange(2, kk + 2))[:, None]
    ideal = np.sort([g for g in rel.values() if g > 0])[::-1][:k]
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum())
    out[:, 0] = (tg > 0).sum(axis=0) / n_rel
    out[:, 1] = (tg * disc).sum(axis=0) / idcg
    out[:, 2] = (tg[0] > 0).astype(float)
    return out


def query_features(entry, qtext, etext):
    """step6.query_features (55 features of Model A)."""
    f, tops = {}, []
    for name, (dk, rk, nk) in zip(SRC, KEYS):
        raw = np.asarray(entry[rk][:10], float)
        nrm = np.asarray(entry[nk][:10], float)
        tops.append(set(entry[dk][:10]))
        f[f"{name}_raw_top1"] = raw[0] if raw.size else 0.0
        f[f"{name}_raw_margin"] = (raw[0] - raw[1]) if raw.size > 1 else 0.0
        f[f"{name}_raw_ratio2"] = (raw[1] / raw[0]) if raw.size > 1 and raw[0] != 0 else 0.0
        f[f"{name}_raw_drop10"] = ((raw[0] - raw[-1]) / abs(raw[0])) if raw.size > 1 and raw[0] != 0 else 0.0
        f[f"{name}_raw_std10"] = float(raw.std()) if raw.size else 0.0
        f[f"{name}_norm_2"] = nrm[1] if nrm.size > 1 else 0.0
        f[f"{name}_norm_10"] = nrm[-1] if nrm.size else 0.0
        f[f"{name}_norm_mean10"] = float(nrm.mean()) if nrm.size else 0.0
    top1 = [entry[dk][0] if entry[dk] else None for dk, _, _ in KEYS]
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = tops[i], tops[j]
            f[f"jacc10_{SRC[i]}_{SRC[j]}"] = len(a & b) / max(len(a | b), 1)
            f[f"same_top1_{SRC[i]}_{SRC[j]}"] = float(top1[i] is not None and top1[i] == top1[j])
    f["union10_frac"] = len(set().union(*tops)) / 40.0
    for i, name in enumerate(SRC):
        f[f"{name}_top1_in_others"] = sum(top1[i] in tops[j] for j in range(4) if j != i) / 3.0
    toks = qtext.split()
    f["q_len"] = len(toks)
    f["e_len"] = len(etext.split())
    f["e_over_q"] = f["e_len"] / max(f["q_len"], 1)
    f["q_digit_frac"] = sum(any(c.isdigit() for c in t) for t in toks) / max(len(toks), 1)
    f["q_cap_frac"] = sum(t[:1].isupper() for t in toks[1:]) / max(len(toks) - 1, 1)
    f["q_is_question"] = float(qtext.strip().endswith("?") or (toks[0].lower() in QWORDS if toks else False))
    return f


def llm_features(scores, qid):
    order = paper_order(qid)
    f = {}
    for name in SRC:
        f[f"llm_{name}"] = float(scores[name]) if scores else np.nan
        f[f"llm_pos_{name}"] = float(order.index(name) + 1)
    return f
