"""Step 12 – MAP / P / R / F1 cho mọi phương pháp xếp hạng trên 4 bộ BEIR, từ các danh sách đã lưu (không truy xuất lại).

Cùng định nghĩa và cùng 15 phép kiểm định cặp như scripts/cranfield_qudar_eval.py.  Trọng số của từng phương pháp
lấy từ kết quả đã có trong repo, nên con số khớp các chương trước:
    confidence, Equal, RRF  : tính lại từ retrieval_result (công thức của qudar, qua demo/qudar_core.py)
    QuDAR-llm (+ debiased)  : results/step4_llm/test/llm_scores_paper_<name>.csv, results/step6/position_bias_train.json
    Static-train            : results/step8/manifest.json
    Model A / Model B       : results/step6/chosen_weights_<name>.csv
    Static UB / Query-wise UB: results/step3_grid/<name>/summary.csv và oracle_labels.csv
Chỉ retrieval_result.json của tập test là phải lấy từ dataset Kaggle qudar-runs.

Bộ nhớ: tính độ đo từng truy vấn ngay khi xếp hạng, không giữ danh sách đầy đủ (HotpotQA có 7.405 truy vấn).

Trên Kaggle (CPU, Internet On, gắn dataset qudar-runs và qudar-beir-data):
    python scripts/beir_map_prf.py --runs <thư mục chứa fiqa_test/retrieval_result.json ...> \
        --data-root <thư mục chứa fiqa/qrels/test.tsv ...> --out /kaggle/working/step12
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "demo"))
import ir_metrics  # noqa: E402
from cranfield_qudar_eval import COMPARISONS, TEST_METRICS, holm, paired_tests, rank_rrf, rank_weighted, read_json  # noqa: E402
from qudar_core import SRC, confidence_weights, llm_weights, paper_order, to_weights  # noqa: E402

NAMES = ["fiqa_test", "scidocs_test", "climate-fever_test", "hotpotqa_test"]
ORDER = ["OS", "OD", "ES", "ED", "BM25+Contriever CombSUM", "BM25+Contriever RRF", "QuDAR-simple (RRF)",
         "QuDAR-simple (Equal)", "QuDAR-confidence", "QuDAR-llm", "QuDAR-llm-debiased", "Static-train",
         "Model A", "Model B", "Static UB (oracle nDCG@10)", "Query-wise UB (oracle nDCG@10)"]
EXPORT_TOP = 20
EXPORT_METHODS = ["OS", "OD", "ES", "ED", "QuDAR-simple (Equal)", "QuDAR-simple (RRF)", "QuDAR-confidence",
                  "QuDAR-llm", "Static-train", "Model B", "Query-wise UB (oracle nDCG@10)"]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def weights_for(name, res):
    """{method: {qid: w}} hoặc {method: w cố định} cho các phương pháp không tính được từ riêng retrieval_result."""
    llm = {r["qid"]: {"OS": float(r["original_sparse"]), "OD": float(r["original_dense"]),
                      "ES": float(r["expanded_sparse"]), "ED": float(r["expanded_dense"])}
           for r in read_csv(res / "step4_llm" / "test" / f"llm_scores_paper_{name}.csv")}
    bias = {int(k): v for k, v in json.loads((res / "step6" / "position_bias_train.json").read_text()).items()}
    static = np.array(json.loads((res / "step8" / "manifest.json").read_text())["static_train"]["weights"], float)
    chosen = {r["qid"]: r for r in read_csv(res / "step6" / f"chosen_weights_{name}.csv")}
    oracle = {r["qid"]: np.array([float(r[k]) for k in ("w_OS", "w_OD", "w_ES", "w_ED")])
              for r in read_csv(res / "step3_grid" / name / "oracle_labels.csv")}
    sub = next(r for r in read_csv(res / "step3_grid" / name / "summary.csv")
               if r["axis"].startswith("dual") and r["method"] == "Static UB")
    a, b1, b2 = [float(x) for x in ast.literal_eval(sub["best (a, b1, b2)"].replace("np.float64", ""))]
    return llm, bias, static, chosen, oracle, to_weights(a, b1, b2), (a, b1, b2)


def evaluate_dataset(name, args, out):
    res = ROOT / "results"
    t0 = time.time()
    dataset = name.rsplit("_", 1)[0]
    qrels = ir_metrics.load_qrels(Path(args.data_root) / dataset / "qrels" / "test.tsv")
    llm, bias, static, chosen, oracle, w_sub, abc = weights_for(name, res)
    rr = read_json(Path(args.runs) / name / "retrieval_result.json")
    qids = [q for q in rr if q in qrels and any(g > 0 for g in qrels[q].values())]
    print(f"[{name}] {len(qids)} truy vấn; nạp retrieval_result {time.time() - t0:.0f}s; "
          f"Static UB (α, β1, β2) = {abc}", flush=True)
    per = {m: {} for m in ORDER}
    export = {}
    for n_done, q in enumerate(qids, 1):
        e = rr[q]
        sc = llm.get(q)
        W = {s: np.eye(4)[j] for j, s in enumerate(SRC)}
        W["BM25+Contriever CombSUM"] = np.array([.5, .5, 0, 0])
        W["QuDAR-simple (Equal)"] = np.full(4, .25)
        W["QuDAR-confidence"] = confidence_weights(e)
        W["QuDAR-llm"] = llm_weights([sc[s] for s in SRC]) if sc else np.full(4, .25)
        if sc:
            order = paper_order(q)
            W["QuDAR-llm-debiased"] = llm_weights([sc[s] - bias[order.index(s) + 1] for s in SRC])
        else:
            W["QuDAR-llm-debiased"] = np.full(4, .25)
        W["Static-train"] = static
        cw = chosen[q]
        W["Model A"] = to_weights(float(cw["A_alpha"]), float(cw["A_beta1"]), float(cw["A_beta2"]))
        W["Model B"] = to_weights(float(cw["B_alpha"]), float(cw["B_beta1"]), float(cw["B_beta2"]))
        W["Static UB (oracle nDCG@10)"] = w_sub
        W["Query-wise UB (oracle nDCG@10)"] = oracle[q]
        rel = {d: g for d, g in qrels[q].items()}
        for m in ORDER:
            if m == "BM25+Contriever RRF":
                ranking = rank_rrf(e, (0, 1))
            elif m == "QuDAR-simple (RRF)":
                ranking = rank_rrf(e)
            else:
                ranking = rank_weighted(e, W[m])
            ids = [d for d, _ in ranking]
            per[m][q] = ir_metrics.query_metrics(ids, rel, ks=(1, 5, 10, 20))
            if args.export and name == "fiqa_test" and m in EXPORT_METHODS:
                pos = {d: i + 1 for i, d in enumerate(ids)}
                export.setdefault(q, {})[m] = {"top": ids[:EXPORT_TOP], "w": [round(float(x), 4) for x in W.get(m, [])],
                                               "rel_ranks": {d: pos.get(d) for d, g in rel.items() if g > 0}}
        if n_done % 1000 == 0:
            print(f"  {n_done}/{len(qids)} ({time.time() - t0:.0f}s)", flush=True)
    del rr
    gc.collect()

    results = {}
    for m in ORDER:
        pq = per[m]
        keys = [k for k in next(iter(pq.values())) if k not in ("n_rel", "n_ret")]
        mean = {k: float(np.mean([v[k] for v in pq.values()])) for k in keys}
        mean["n_ret"] = float(np.mean([v["n_ret"] for v in pq.values()]))
        mean["n_queries"] = len(pq)
        results[m] = (pq, mean)
    d = out / name
    ir_metrics.write_tables(results, d)

    # đối chiếu với các con số đã báo cáo (Recall@10, nDCG@10, P@1)
    ref = {r["method"]: r for r in read_csv(res / "step2_runs" / name / "eval_results.csv")}
    ref.update({r["method"]: r for r in read_csv(res / "step4_llm" / "test" / "llm_eval.csv") if r["name"] == name})
    label = {"fiqa_test": "FiQA", "scidocs_test": "SciDocs", "climate-fever_test": "Climate-FEVER",
             "hotpotqa_test": "HotpotQA"}[name]
    for r in read_csv(res / "step6" / "table6_main.csv"):
        if r["dataset"] == label:
            ref["t6 " + r["method"]] = r
    pairs = {"OS": "os", "OD": "od", "ES": "es", "ED": "ed", "QuDAR-simple (RRF)": "qudar_simple_rrf",
             "QuDAR-simple (Equal)": "qudar_simple_equal", "QuDAR-confidence": "qudar_confidence",
             "QuDAR-llm": "qudar_llm", "Static-train": "t6 Static-train [both]", "Model A": "t6 Model A [both]",
             "Model B": "t6 Model B [both]", "Query-wise UB (oracle nDCG@10)": "t6 Query-wise UB (oracle)"}
    worst, lines = 0.0, []
    for m, k in pairs.items():
        if k not in ref:
            lines.append(f"  {m:32s} (không có số tham chiếu)")
            continue
        mine = results[m][1]
        diff = max(abs(mine["R@10"] - float(ref[k]["Recall@10"])), abs(mine["nDCG@10"] - float(ref[k]["nDCG@10"])),
                   abs(mine["P@1"] - float(ref[k]["Precision@1"])))
        worst = max(worst, diff)
        lines.append(f"  {m:32s} R@10 {mine['R@10']:.4f}/{float(ref[k]['Recall@10']):.4f}  "
                     f"nDCG@10 {mine['nDCG@10']:.4f}/{float(ref[k]['nDCG@10']):.4f}  |diff| {diff:.4f}")
    (d / "parity.txt").write_text("\n".join(lines) + f"\nmax |diff| = {worst:.6f}\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"  => [{name}] sai khác lớn nhất {worst:.4f} " + ("OK" if worst <= 1.5e-3 else "LỆCH – gửi lại cho Claude"),
          flush=True)

    sig_rows = []
    for metric in TEST_METRICS:
        rows = []
        for group, a, b in COMPARISONS:
            va = [per[a][q][metric] for q in qids]
            vb = [per[b][q][metric] for q in qids]
            diff, lo, hi, p_boot, p_t, win, loss = paired_tests(va, vb)
            rows.append(dict(metric="MAP" if metric == "AP" else metric, group=group, A=a, B=b,
                             mean_A=np.mean(va), mean_B=np.mean(vb), diff=diff, ci_lo=lo, ci_hi=hi, wins=win,
                             losses=loss, ties=len(qids) - win - loss, p_boot=p_boot, p_t=p_t))
        for r, h in zip(rows, holm(np.array([r["p_t"] for r in rows]))):
            r["p_t_holm"] = h
            r["sig_0.05"] = "yes" if h < 0.05 else "no"
        sig_rows += rows
    with open(d / "significance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0]))
        w.writeheader()
        for r in sig_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    if export:
        with open(d / "fiqa_test_cases.json", "w", encoding="utf-8") as f:
            json.dump(export, f)
    print(f"[{name}] xong trong {time.time() - t0:.0f}s", flush=True)
    return {m: results[m][1] for m in ORDER}, sig_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--out", default="results/step12_beir_map_prf")
    ap.add_argument("--no-export", dest="export", action="store_false")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, sig_all = [], []
    for name in args.names:
        means, sig = evaluate_dataset(name, args, out)
        for m in ORDER:
            summary.append({"dataset": name, "method": m, **{k: means[m][k] for k in
                                                              ("AP", "P@10", "R@10", "F1@10", "P@all", "R@all",
                                                               "F1@all", "nDCG@10", "n_ret")}})
        sig_all += [dict(r, dataset=name) for r in sig if r["metric"] == "MAP"]
    with open(out / "summary_MAP_P_R_F1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    cols = ["AP", "P@10", "R@10", "F1@10", "P@all", "R@all", "F1@all", "nDCG@10", "n_ret"]
    for name in args.names:
        print(f"\n=== {name}: MAP / P / R / F1 ===")
        print("method".ljust(32) + "".join(("MAP" if c == "AP" else c).rjust(9) for c in cols))
        for r in summary:
            if r["dataset"] == name:
                print(r["method"].ljust(32) + "".join(f"{r[c]:9.4f}" if c != "n_ret" else f"{r[c]:9.1f}" for c in cols))
    print("\n=== Kiểm định cặp cho MAP (Holm trên 15 phép so sánh trong mỗi bộ) ===")
    for r in sig_all:
        print(f"  {r['dataset']:19s} {r['A']:24s} − {r['B']:22s} {r['diff']:+.4f}  "
              f"thắng/thua {r['wins']:4d}/{r['losses']:4d}  p_holm {r['p_t_holm']:.4f}  {r['sig_0.05']}")
    print(f"\nĐã ghi vào {out}")


if __name__ == "__main__":
    main()
