"""Step 11c – Cranfield: MAP / P / R / F1 cho mọi mô hình và công thức xếp hạng, kèm kiểm định cặp.

Đầu vào là kết quả notebook 11b (giải nén step11b_cranfield.zip vào --kaggle):
    <kaggle>/runs/cranfield_test/retrieval_result.json(.gz), eval_results.csv
    <kaggle>/llm/llm_scores_paper_cranfield_test.csv, llm_eval.csv
    <kaggle>/grid/cranfield_test/summary.csv
    <kaggle>/expansions/expanded_queries_cranfield_test_expansion.json
và các mô hình đã huấn luyện trên BEIR (không huấn luyện lại, không dùng nhãn Cranfield):
    results/step6/model_{A,B}_both.txt, model_{A,B}_features.json, position_bias_train.json
    results/step6/static_train.json  (điểm Static-train chọn trên FiQA-train + HotpotQA-train)

Công thức lấy nguyên từ scripts/qudar_core.py (đã kiểm tra trùng với thực nghiệm BEIR):
min-max trên top-1000 của từng danh sách, trộn = tổng có trọng số; RRF k = 60; confidence τ = 2;
llm τ = 3; Model A/B = LightGBM dự đoán bề mặt nDCG trên 216 điểm lưới thô.

"Danh sách trả về" của một phương pháp = các tài liệu thực sự được ít nhất một danh sách có trọng số > 0
tìm thấy (với BM25: điểm > 0), xếp theo điểm trộn.  Thứ hạng giống hệt qudar; chỉ bỏ ở đuôi những tài
liệu BM25 trả về với điểm 0.  MAP tính trên toàn danh sách này (khác MAP@10 của qudar, vốn cắt ở 10).

Cách chạy (từ thư mục gốc repo, CPU, vài chục giây; môi trường cài theo requirements.txt):
    python scripts/cranfield_qudar_eval.py --kaggle results/step11_cranfield/kaggle --out results/step11_cranfield/qudar
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ir_metrics  # noqa: E402
from qudar_core import (COARSE, GRID, GRID_W, KEYS, SRC, confidence_weights, grid_metrics,  # noqa: E402
                        llm_features, llm_weights, paper_order, query_features)

SPARSE = {"sparse_docs", "pgt_sparse_docs"}

# (A, B): so sánh A − B.  Nhóm theo câu hỏi mà mỗi phép so sánh trả lời.
COMPARISONS = [
    ("Hai mô hình", "OD", "OS"),
    ("Hai công thức trên 2 mô hình", "BM25+Contriever CombSUM", "OS"),
    ("Hai công thức trên 2 mô hình", "BM25+Contriever RRF", "OS"),
    ("Hai công thức trên 2 mô hình", "BM25+Contriever CombSUM", "BM25+Contriever RRF"),
    ("Mở rộng truy vấn", "ES", "OS"),
    ("Mở rộng truy vấn", "ED", "OD"),
    ("QuDAR 4 danh sách", "QuDAR-simple (Equal)", "OS"),
    ("QuDAR 4 danh sách", "QuDAR-simple (RRF)", "QuDAR-simple (Equal)"),
    ("QuDAR 4 danh sách", "QuDAR-confidence", "QuDAR-simple (Equal)"),
    ("QuDAR 4 danh sách", "QuDAR-llm", "QuDAR-simple (Equal)"),
    ("QuDAR 4 danh sách", "QuDAR-llm-debiased", "QuDAR-llm"),
    ("Trọng số học/cố định", "Static-train", "QuDAR-simple (Equal)"),
    ("Trọng số học/cố định", "QuDAR-llm", "Static-train"),
    ("Trọng số học/cố định", "Model A", "Static-train"),
    ("Trọng số học/cố định", "Model B", "Static-train"),
]
TEST_METRICS = ["AP", "P@10", "R@10", "F1@10", "nDCG@10"]


def read_json(path: Path):
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8") as f:
                return json.load(f)
    raise SystemExit(f"Không thấy {path} (hoặc .gz)")


def retrieved(entry, w):
    """Tài liệu thật sự được tìm thấy bởi các danh sách có trọng số > 0 (BM25: điểm thô > 0)."""
    keep = set()
    for j, (dk, rk, _) in enumerate(KEYS):
        if w[j] <= 0:
            continue
        if dk in SPARSE:
            keep.update(d for d, s in zip(entry[dk], entry[rk]) if s > 0)
        else:
            keep.update(entry[dk])
    return keep


def rank_weighted(entry, w):
    """Tổng có trọng số của điểm đã chuẩn hóa (như qudar.fusion), trả về toàn bộ danh sách (không cắt top-k)."""
    acc = {}
    for j, (dk, _, nk) in enumerate(KEYS):
        if w[j] == 0:
            continue
        for d, s in zip(entry[dk], entry[nk]):
            acc[d] = acc.get(d, 0.0) + w[j] * float(s)
    keep = retrieved(entry, w)
    return [(d, s) for d, s in sorted(acc.items(), key=lambda x: -x[1]) if d in keep]


def rank_rrf(entry, lists=(0, 1, 2, 3), c=60):
    acc = {}
    for j in lists:
        for r, d in enumerate(entry[KEYS[j][0]], 1):
            acc[d] = acc.get(d, 0.0) + 1.0 / (c + r)
    w = np.zeros(4)
    w[list(lists)] = 1
    keep = retrieved(entry, w)
    return [(d, s) for d, s in sorted(acc.items(), key=lambda x: -x[1]) if d in keep]


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for i, k in enumerate(order):
        running = max(running, (len(pvals) - i) * pvals[k])
        adj[k] = min(1.0, running)
    return adj


def paired_tests(a, b, n_boot=10000, seed=0):
    """Như scripts/step6.paired_tests: bootstrap cặp theo truy vấn + t-test cặp."""
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    p_boot = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    p_t = float(stats.ttest_rel(a, b).pvalue) if np.any(d != 0) else 1.0
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), p_boot, p_t, \
        int((d > 0).sum()), int((d < 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", default="results/step11_cranfield/kaggle")
    ap.add_argument("--data", default="data/cranfield")
    ap.add_argument("--models", default="results/step6")
    ap.add_argument("--static-train", default="results/step6/static_train.json")
    ap.add_argument("--out", default="results/step11_cranfield/qudar")
    args = ap.parse_args()
    K, out = Path(args.kaggle), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rr = read_json(K / "runs" / "cranfield_test" / "retrieval_result.json")
    qrels = ir_metrics.load_qrels(Path(args.data) / "qrels" / "test.tsv")
    queries = {}
    for line in open(Path(args.data) / "queries.jsonl", encoding="utf-8"):
        r = json.loads(line)
        queries[r["_id"]] = r["text"]
    expansions = read_json(K / "expansions" / "expanded_queries_cranfield_test_expansion.json")
    llm = {}
    with open(K / "llm" / "llm_scores_paper_cranfield_test.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            llm[r["qid"]] = {"OS": float(r["original_sparse"]), "OD": float(r["original_dense"]),
                             "ES": float(r["expanded_sparse"]), "ED": float(r["expanded_dense"])}
    bias = {int(k): v for k, v in json.loads((Path(args.models) / "position_bias_train.json").read_text()).items()}
    static = np.array(json.loads(Path(args.static_train).read_text())["weights"], float)

    import lightgbm as lgb
    models = {}
    for tag in ("A", "B"):
        # Git trên Windows (core.autocrlf) đổi file .txt sang CRLF khi checkout; trình đọc model của
        # LightGBM hỏng với CRLF ("Model format error, expect a tree here") -> chuẩn hóa về LF trước khi nạp.
        text = (Path(args.models) / f"model_{tag}_both.txt").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        booster = lgb.Booster(model_str=text)
        models[tag] = (booster, json.loads((Path(args.models) / f"model_{tag}_features.json").read_text()))
        print(f"Model {tag}: {booster.num_trees()} cây")

    qids = [q for q in rr if q in qrels]
    print(f"Cranfield: {len(qids)} truy vấn có kết quả và qrels; Static-train w(OS,OD,ES,ED) = {static.tolist()}")

    # ---- trọng số của từng phương pháp theo từng truy vấn ----
    one_hot = {s: np.eye(4)[j] for j, s in enumerate(SRC)}
    weights = {m: {} for m in ["QuDAR-simple (Equal)", "QuDAR-confidence", "QuDAR-llm", "QuDAR-llm-debiased",
                               "Static-train", "Model A", "Model B", "Static UB (oracle nDCG@10)",
                               "Query-wise UB (oracle nDCG@10)", "BM25+Contriever CombSUM"]}
    G_all = {}
    for q in qids:
        e = rr[q]
        weights["QuDAR-simple (Equal)"][q] = np.full(4, 0.25)
        weights["BM25+Contriever CombSUM"][q] = np.array([0.5, 0.5, 0.0, 0.0])
        weights["QuDAR-confidence"][q] = confidence_weights(e)
        sc = llm.get(q)
        weights["QuDAR-llm"][q] = llm_weights([sc[s] for s in SRC]) if sc else np.full(4, 0.25)
        if sc:
            order = paper_order(q)
            weights["QuDAR-llm-debiased"][q] = llm_weights([sc[s] - bias[order.index(s) + 1] for s in SRC])
        else:
            weights["QuDAR-llm-debiased"][q] = np.full(4, 0.25)
        weights["Static-train"][q] = static
        feats = query_features(e, queries[q], expansions.get(q, ""))
        feats.update(llm_features(sc, q))
        for tag, (booster, cols) in models.items():
            x = np.array([[feats.get(c, np.nan) for c in cols]], np.float32)
            if np.isnan(x).any():
                raise SystemExit(f"Model {tag}: thiếu đặc trưng cho truy vấn {q}")
            rows = np.hstack([np.repeat(x, len(COARSE), 0), GRID[COARSE], GRID_W[COARSE]]).astype(np.float32)
            weights[f"Model {tag}"][q] = GRID_W[COARSE[int(np.argmax(booster.predict(rows)))]]
        G_all[q] = grid_metrics(e, qrels[q], GRID_W)            # 1331 x (Recall@10, nDCG@10, P@1), float64
        best = int(np.argmax(G_all[q][:, 1] * 1e3 + G_all[q][:, 0]))
        weights["Query-wise UB (oracle nDCG@10)"][q] = GRID_W[best]
    # Một bộ trọng số cố định tốt nhất trên chính tập test: max nDCG@10 trung bình, hòa thì Recall@10
    # (= cột "best (a, b1, b2)" của grid_sweep.py).  Dòng "Static UB" trong summary.csv lấy max riêng
    # từng độ đo trên lưới như qudar, nên chỉ nDCG@10 so được trực tiếp.
    per_point = np.mean([G_all[q] for q in qids], axis=0)
    g_static_ub = int(np.argmax(per_point[:, 1] * 1e3 + per_point[:, 0]))
    for q in qids:
        weights["Static UB (oracle nDCG@10)"][q] = GRID_W[g_static_ub]
    print(f"Static UB (chọn trên chính tập test): (α, β1, β2) = {GRID[g_static_ub].round(2).tolist()}")

    # ---- danh sách xếp hạng đầy đủ ----
    runs = {s: {q: rank_weighted(rr[q], one_hot[s]) for q in qids} for s in SRC}
    runs["BM25+Contriever RRF"] = {q: rank_rrf(rr[q], (0, 1)) for q in qids}
    runs["BM25+Contriever CombSUM"] = {q: rank_weighted(rr[q], weights["BM25+Contriever CombSUM"][q]) for q in qids}
    runs["QuDAR-simple (RRF)"] = {q: rank_rrf(rr[q]) for q in qids}
    for m in ["QuDAR-simple (Equal)", "QuDAR-confidence", "QuDAR-llm", "QuDAR-llm-debiased", "Static-train",
              "Model A", "Model B", "Static UB (oracle nDCG@10)", "Query-wise UB (oracle nDCG@10)"]:
        runs[m] = {q: rank_weighted(rr[q], weights[m][q]) for q in qids}

    results = {m: ir_metrics.evaluate(r, {q: qrels[q] for q in qids}, ks=(1, 5, 10, 20)) for m, r in runs.items()}
    ir_metrics.write_tables(results, out)

    # ---- đối chiếu với số liệu Kaggle (Recall@10, nDCG@10, P@1 làm tròn 4 chữ số) ----
    ref = {}
    with open(K / "runs" / "cranfield_test" / "eval_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[r["method"]] = r
    with open(K / "llm" / "llm_eval.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[r["method"]] = r
    with open(K / "grid" / "cranfield_test" / "summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["axis"].startswith("dual"):
                ref["dual " + r["method"]] = r
    pairs = {"OS": "os", "OD": "od", "ES": "es", "ED": "ed", "QuDAR-simple (RRF)": "qudar_simple_rrf",
             "QuDAR-simple (Equal)": "qudar_simple_equal", "QuDAR-confidence": "qudar_confidence",
             "QuDAR-llm": "qudar_llm", "Static UB (oracle nDCG@10)": "dual Static UB",
             "Query-wise UB (oracle nDCG@10)": "dual Query-wise UB"}
    worst, lines = 0.0, []
    for m, k in pairs.items():
        if k not in ref:
            lines.append(f"  {m:32s} (không có trong file Kaggle)")
            continue
        mine = results[m][1]
        cmp = [("nDCG@10", "nDCG@10")] if k == "dual Static UB" else \
            [("R@10", "Recall@10"), ("nDCG@10", "nDCG@10"), ("P@1", "Precision@1")]
        d = max(abs(mine[a] - float(ref[k][b])) for a, b in cmp)
        worst = max(worst, d)
        lines.append(f"  {m:32s} R@10 {mine['R@10']:.4f}/{float(ref[k]['Recall@10']):.4f}  "
                     f"nDCG@10 {mine['nDCG@10']:.4f}/{float(ref[k]['nDCG@10']):.4f}  "
                     f"P@1 {mine['P@1']:.4f}/{float(ref[k]['Precision@1']):.4f}  |diff| {d:.4f}"
                     + ("  (chỉ so nDCG@10)" if k == "dual Static UB" else ""))
    print("\n=== Đối chiếu với Kaggle (của mình / Kaggle) ===")
    print("\n".join(lines))
    print(f"  => sai khác lớn nhất {worst:.4f} " + ("(OK, chỉ do làm tròn 4 chữ số)" if worst <= 6e-4
                                                     else "(LỆCH – gửi lại bảng này cho Claude)"))
    (out / "parity.txt").write_text("\n".join(lines) + f"\nmax |diff| = {worst:.6f}\n", encoding="utf-8")

    # ---- kiểm định cặp + Holm trong từng độ đo ----
    sig_rows = []
    for metric in TEST_METRICS:
        rows = []
        for group, a, b in COMPARISONS:
            va = [results[a][0][q][metric] for q in qids]
            vb = [results[b][0][q][metric] for q in qids]
            diff, lo, hi, p_boot, p_t, win, loss = paired_tests(va, vb)
            rows.append(dict(metric="MAP" if metric == "AP" else metric, group=group, A=a, B=b,
                             mean_A=np.mean(va), mean_B=np.mean(vb), diff=diff, ci_lo=lo, ci_hi=hi,
                             wins=win, losses=loss, ties=len(qids) - win - loss, p_boot=p_boot, p_t=p_t))
        adj = holm(np.array([r["p_t"] for r in rows]))
        for r, h in zip(rows, adj):
            r["p_t_holm"] = h
            r["sig_0.05"] = "yes" if h < 0.05 else "no"
        sig_rows += rows
    with open(out / "significance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0]))
        w.writeheader()
        for r in sig_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---- trọng số đã chọn (cho phân tích trường hợp ở bước sau) ----
    with open(out / "chosen_weights.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "qid", "w_OS", "w_OD", "w_ES", "w_ED"])
        for m, per_q in weights.items():
            for q in qids:
                w.writerow([m, q] + [f"{x:.4f}" for x in per_q[q]])

    order = ["OS", "OD", "ES", "ED", "BM25+Contriever CombSUM", "BM25+Contriever RRF", "QuDAR-simple (RRF)",
             "QuDAR-simple (Equal)", "QuDAR-confidence", "QuDAR-llm", "QuDAR-llm-debiased", "Static-train",
             "Model A", "Model B", "Static UB (oracle nDCG@10)", "Query-wise UB (oracle nDCG@10)"]
    print(f"\n=== MAP / P / R / F1 trên {len(qids)} truy vấn Cranfield ===")
    ir_metrics.print_table({m: results[m] for m in order})
    print("\n=== Kiểm định cặp cho MAP (t-test cặp, hiệu chỉnh Holm trên", len(COMPARISONS), "phép so sánh) ===")
    for r in sig_rows:
        if r["metric"] == "MAP":
            print(f"  {r['A']:26s} − {r['B']:24s} {r['diff']:+.4f}  [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                  f"thắng/thua {r['wins']:3d}/{r['losses']:3d}  p_holm {r['p_t_holm']:.4f}  {r['sig_0.05']}")
    print(f"\nĐã ghi vào {out}: metrics_mean.csv, metrics_per_query.csv, pr_curve.csv, significance.csv, "
          f"chosen_weights.csv, parity.txt")


if __name__ == "__main__":
    main()
