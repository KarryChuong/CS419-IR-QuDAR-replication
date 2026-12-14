"""Step 11d – Ví dụ minh họa lấy từ dữ liệu thật của Cranfield (cho mục 2–5 của báo cáo và slide).

Sinh <out>/examples.md (đọc được ngay) và <out>/examples.json.  Mọi con số đều tính lại từ dữ liệu và
kết quả đã lưu, không có ví dụ tự đặt:
  2. Chọn term  : pipeline tách term trên một truy vấn thật; ví dụ stemming giúp (tự chọn: tài liệu liên
                  quan lên hạng nhiều nhất khi thêm stemming); giới hạn của stemming; tác dụng của stopword;
                  kiểm định cặp T1..T5 trên MAP.
  3. Mô hình    : BM25 tính tay từng term (idf, tf, độ dài) cho một cặp truy vấn–tài liệu, đối chiếu với
                  bm25s; điểm Contriever; chuẩn hóa min-max; trộn có trọng số (Equal, Static-train,
                  QuDAR-llm) và RRF cho cùng các tài liệu.
  4. Chỉ mục    : thống kê chỉ mục ngược, posting list của các term trong truy vấn, vết xử lý truy vấn
                  term-at-a-time (số tài liệu được chạm sau mỗi term), chỉ mục dense phẳng.
  5. Trường hợp : các truy vấn tốt/xấu (tự chọn theo chênh lệch AP) và các ca phân tích sâu (--cases).

Cách chạy (từ thư mục gốc repo, môi trường cài theo requirements.txt):
    python scripts/cranfield_examples.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import cranfield_qudar_eval as E  # noqa: E402
import ir_metrics  # noqa: E402
from cranfield_baselines import VARIANTS, tokenize  # noqa: E402
from qudar_core import SRC, llm_weights  # noqa: E402

K1, B = 1.5, 0.75
LIST_KEYS = {"OS": "sparse", "OD": "dense", "ES": "pgt_sparse", "ED": "pgt_dense"}


class Doc:
    pass


def fmt(x, n=4):
    return f"{x:.{n}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Index:
    """Chỉ mục ngược dựng tay (term -> [(doc, tf)]) cho một cách chọn term – dùng để giải thích từng bước."""

    def __init__(self, ids, texts, cfg):
        self.ids, self.cfg = ids, cfg
        self.doc_tokens = tokenize(texts, cfg)
        self.N = len(ids)
        self.dl = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.dl) / self.N
        self.postings = collections.defaultdict(list)
        for i, toks in enumerate(self.doc_tokens):
            for t, f in sorted(collections.Counter(toks).items()):
                self.postings[t].append((i, f))
        self.pos = {d: i for i, d in enumerate(ids)}

    def idf(self, t):
        df = len(self.postings.get(t, []))
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def q_tokens(self, text):
        return tokenize([text], self.cfg)[0]

    def search(self, text, trace=False):
        """Term-at-a-time: duyệt posting của từng term trong truy vấn, cộng dồn điểm vào bộ tích lũy."""
        acc, steps = collections.defaultdict(float), []
        for t in self.q_tokens(text):
            plist = self.postings.get(t, [])
            idf = self.idf(t) if plist else 0.0
            for i, f in plist:
                acc[i] += idf * f / (f + K1 * (1 - B + B * self.dl[i] / self.avgdl))
            steps.append((t, len(plist), len(acc)))
        ranked = sorted(acc.items(), key=lambda x: -x[1])
        return (ranked, steps) if trace else ranked

    def explain(self, text, doc):
        i = self.pos[doc]
        tf = collections.Counter(self.doc_tokens[i])
        rows, total = [], 0.0
        for t in self.q_tokens(text):
            df = len(self.postings.get(t, []))
            idf = self.idf(t) if df else 0.0
            f = tf.get(t, 0)
            norm = K1 * (1 - B + B * self.dl[i] / self.avgdl)
            s = idf * f / (f + norm) if f else 0.0
            total += s
            rows.append(dict(term=t, df=df, idf=idf, tf=f, norm=norm, score=s))
        return rows, total


def load_all(args):
    data, res = Path(args.data), Path(args.results)
    corpus = [json.loads(l) for l in open(data / "corpus.jsonl", encoding="utf-8")]
    ids = [d["_id"] for d in corpus]
    texts = [(" ".join(p for p in [d.get("title"), d.get("text")] if p)).strip() for d in corpus]
    queries = {}
    for l in open(data / "queries.jsonl", encoding="utf-8"):
        r = json.loads(l)
        queries[r["_id"]] = r["text"]
    qrels = ir_metrics.load_qrels(data / "qrels" / "test.tsv")
    raw = collections.defaultdict(dict)
    with open(data / "qrels" / "test_raw.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            q, d, l = line.split()
            raw[q][d] = int(l)
    k = res / "kaggle"
    rr = E.read_json(k / "runs" / "cranfield_test" / "retrieval_result.json")
    exp = E.read_json(k / "expansions" / "expanded_queries_cranfield_test_expansion.json")
    llm = {}
    with open(k / "llm" / "llm_scores_paper_cranfield_test.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            llm[r["qid"]] = {"OS": float(r["original_sparse"]), "OD": float(r["original_dense"]),
                             "ES": float(r["expanded_sparse"]), "ED": float(r["expanded_dense"])}
    W = collections.defaultdict(dict)
    with open(res / "qudar" / "chosen_weights.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            W[r["method"]][r["qid"]] = np.array([float(r[c]) for c in ("w_OS", "w_OD", "w_ES", "w_ED")])
    pq = collections.defaultdict(dict)
    with open(res / "qudar" / "metrics_per_query.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pq[r["method"]][r["qid"]] = {k2: float(v) for k2, v in r.items() if k2 not in ("method", "qid")}
    pq11a = collections.defaultdict(dict)
    with open(res / "metrics_per_query.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pq11a[r["method"]][r["qid"]] = float(r["AP"])
    stats = json.loads((res / "run_stats.json").read_text(encoding="utf-8"))
    return ids, texts, queries, qrels, raw, rr, exp, llm, W, pq, pq11a, stats


def list_ranks(entry):
    out = {}
    for name, key in LIST_KEYS.items():
        docs = [d for d, s in zip(entry[f"{key}_docs"], entry[f"{key}_scores"]) if s > 0 or "dense" in key]
        out[name] = {d: i + 1 for i, d in enumerate(docs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cranfield")
    ap.add_argument("--results", default="results/step11_cranfield")
    ap.add_argument("--out", default="results/step11_cranfield/examples")
    ap.add_argument("--bm25-query", default="17", help="truy vấn dùng cho ví dụ BM25 / trộn / chỉ mục")
    ap.add_argument("--bm25-docs", nargs=2, default=["106", "1108"], help="tài liệu liên quan + tài liệu BM25 xếp nhất")
    ap.add_argument("--cases", nargs="+", default=["17", "153", "119", "36", "13"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids, texts, Q, qrels, raw, rr, exp, llm, W, pq, pq11a, stats = load_all(args)
    T = dict(zip(ids, texts))
    title = lambda d: T[d].split(" . ")[0]  # noqa: E731
    rel = lambda q, d: qrels[q].get(d, 0) > 0  # noqa: E731
    md, js = ["# Ví dụ minh họa từ dữ liệu Cranfield (sinh bởi scripts/cranfield_examples.py)\n"], {}
    idx = {name: Index(ids, texts, cfg) for name, cfg in VARIANTS.items()}
    main_idx = idx["T5_regex+stop+stem"]
    q0, (d_rel, d_top) = args.bm25_query, args.bm25_docs

    # ============================== 2. CHỌN TERM ==============================
    md.append("## 2. Chọn term\n")
    md.append(f"### 2.1 Pipeline tách term trên truy vấn {q0}\n\n> {Q[q0]}\n")
    rows = []
    for name, ix in idx.items():
        toks = ix.q_tokens(Q[q0])
        rows.append([name, len(toks), " ".join(toks)])
    md.append(md_table(["Cách", "Số term", "Các term"], rows))
    import bm25s.stopwords as bsw
    sw = sorted(getattr(bsw, "STOPWORDS_EN", []))
    md.append(f"\nDanh sách stopword 'en' của bm25s ({len(sw)} từ, trùng danh sách mặc định của Lucene): {', '.join(sw)}.")
    kept = [t for t in idx["T3_regex+stop"].q_tokens(Q[q0]) if t in ("can", "about", "how", "should", "what", "which")]
    md.append(f"Các từ để hỏi/trợ động từ còn lại sau khi bỏ stopword: {', '.join(kept) or '(không)'}.\n")
    js["term_pipeline"] = {"qid": q0, "rows": rows, "stopwords": sw}

    # 2.2 stemming helps: largest rank gain of a relevant doc from T3 (no stem) to T5 (stem), landing in top 5
    best = None
    for q in Q:
        r3 = {ids[i]: k + 1 for k, (i, _) in enumerate(idx["T3_regex+stop"].search(Q[q]))}
        r5 = {ids[i]: k + 1 for k, (i, _) in enumerate(main_idx.search(Q[q]))}
        for d, g in qrels[q].items():
            if g > 0 and r5.get(d, 9999) <= 5:
                gain = r3.get(d, 1400) - r5[d]
                if best is None or gain > best[0]:
                    best = (gain, q, d, r3.get(d), r5[d])
    gain, qs, ds, r3, r5 = best
    i5, i3 = main_idx.pos[ds], idx["T3_regex+stop"].pos[ds]
    q_un = idx["T3_regex+stop"].q_tokens(Q[qs])
    q_st = main_idx.q_tokens(Q[qs])
    d_un = set(idx["T3_regex+stop"].doc_tokens[i3])
    d_st = set(main_idx.doc_tokens[i5])
    newly = []
    for wq, sq in zip(q_un, q_st):
        if sq in d_st and wq not in d_un:
            forms = sorted({w for w, s in zip(idx["T3_regex+stop"].doc_tokens[i3], main_idx.doc_tokens[i5]) if s == sq})
            newly.append(f"'{wq}' (truy vấn) ~ {', '.join(repr(f) for f in forms)} (tài liệu) → '{sq}'")
    md.append(f"### 2.2 Stemming giúp khớp: truy vấn {qs}, tài liệu liên quan {ds}\n\n> Q{qs}: {Q[qs]}\n>\n"
              f"> D{ds}: {title(ds)}\n\nHạng của D{ds}: {r3} khi không stemming (T3) → **{r5}** khi có stemming (T5). "
              f"Các cặp chỉ khớp được nhờ stemming:\n" + "\n".join(f"- {x}" for x in newly) + "\n")
    js["stemming_helps"] = {"qid": qs, "doc": ds, "rank_T3": r3, "rank_T5": r5, "pairs": newly}

    # 2.3 stemming limit (query 153 by default if present)
    for q, d in [("153", "1083")]:
        if q in Q and d in T:
            qt, dt = main_idx.q_tokens(Q[q]), set(main_idx.doc_tokens[main_idx.pos[d]])
            common = sorted(set(qt) & dt)
            md.append(f"### 2.3 Giới hạn của stemming: truy vấn {q}, tài liệu liên quan {d}\n\n> Q{q}: {Q[q]}\n>\n"
                      f"> D{d}: {T[d][:300]} ...\n\nTerm của truy vấn sau T5: {', '.join(qt)}. Term chung với D{d}: "
                      f"{', '.join(common) or '**không có**'}. Snowball đưa 'solved' về 'solv' nhưng 'solutions' về "
                      f"'solut', nên hai dạng không khớp; D{d} có điểm BM25 = 0 và không nằm trong danh sách OS. "
                      f"Contriever xếp D{d} ở hạng {list_ranks(rr[q])['OD'].get(d)}.\n")

    # 2.4 stopwords: posting lengths and candidate counts
    t2 = idx["T2_regex"]
    top_df = sorted(((len(p), t) for t, p in t2.postings.items()), reverse=True)[:8]
    md.append("### 2.4 Tác dụng của bỏ stopword\n\nCác term có posting list dài nhất khi *không* bỏ stopword (T2): "
              + ", ".join(f"'{t}' ({n} tài liệu)" for n, t in top_df) + ".\n")
    rows = []
    for name in VARIANTS:
        s = stats[f"BM25-{name}"]
        n_ret = np.mean([len(idx[name].search(Q[q])) for q in Q])
        rows.append([name, s["vocab"], s["postings"], fmt(s["avg_doc_terms"], 1), fmt(s["avg_query_terms"], 2),
                     fmt(n_ret, 1), fmt(np.mean(list(pq11a[f"BM25-{name}"].values())))])
    md.append(md_table(["Cách", "Số term (từ vựng)", "Tổng posting", "Term/tài liệu", "Term/truy vấn",
                        "Tài liệu được chạm/truy vấn (điểm > 0, chưa cắt top-1000)", "MAP"], rows))
    # 2.5 paired tests between variants on MAP
    pairs = [("T5_regex+stop+stem", "T1_split"), ("T2_regex", "T1_split"), ("T3_regex+stop", "T2_regex"),
             ("T4_regex+stem", "T2_regex"), ("T5_regex+stop+stem", "T4_regex+stem"),
             ("T5_regex+stop+stem", "T3_regex+stop")]
    qs_all = sorted(Q, key=int)
    tests = []
    for a, b in pairs:
        va = [pq11a[f"BM25-{a}"][q] for q in qs_all]
        vb = [pq11a[f"BM25-{b}"][q] for q in qs_all]
        tests.append((a, b) + E.paired_tests(va, vb))
    adj = E.holm(np.array([t[6] for t in tests]))
    md.append("\nKiểm định cặp trên AP (225 truy vấn; t-test cặp, Holm trên 6 phép so sánh):\n")
    md.append(md_table(["A − B", "ΔMAP", "KTC 95% (bootstrap)", "Thắng/thua", "p (Holm)"],
                       [[f"{a} − {b}", f"{d:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"{w}/{l}", fmt(p)]
                        for (a, b, d, lo, hi, pb, pt, w, l), p in zip(tests, adj)]))
    js["term_tests"] = [dict(A=a, B=b, diff=d, ci=[lo, hi], wins=w, losses=l, p_holm=float(p))
                        for (a, b, d, lo, hi, pb, pt, w, l), p in zip(tests, adj)]

    # ============================== 3. MÔ HÌNH + CÔNG THỨC ==============================
    e0 = rr[q0]
    md.append(f"\n## 3. Mô hình và công thức xếp hạng: truy vấn {q0}\n\n> Q{q0}: {Q[q0]}\n")
    md.append(f"- D{d_rel} ({'liên quan, mức Cleverdon ' + str(raw[q0][d_rel]) if rel(q0, d_rel) else 'không liên quan'}): {title(d_rel)}")
    md.append(f"- D{d_top} ({'liên quan' if rel(q0, d_top) else 'không liên quan'}): {title(d_top)}\n")
    md.append(f"N = {main_idx.N} tài liệu, avgdl = {main_idx.avgdl:.2f} term (sau T5), k1 = {K1}, b = {B}.  "
              "idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5));  điểm term = idf · tf / (tf + k1·(1 − b + b·|d|/avgdl)).\n")
    bm = {}
    for d in (d_rel, d_top):
        rows_e, total = main_idx.explain(Q[q0], d)
        i = e0["sparse_docs"].index(d) if d in e0["sparse_docs"] else None
        ref = e0["sparse_scores"][i] if i is not None else 0.0
        bm[d] = dict(total=total, bm25s=ref, rank=i + 1 if i is not None else None, dl=main_idx.dl[main_idx.pos[d]])
        md.append(f"**D{d}** (|d| = {bm[d]['dl']} term):\n")
        md.append(md_table(["term", "df", "idf", "tf", "k1·(1−b+b·|d|/avgdl)", "điểm"],
                           [[r["term"], r["df"], fmt(r["idf"], 3), r["tf"], fmt(r["norm"], 3), fmt(r["score"], 3)]
                            for r in rows_e]))
        md.append(f"\nTổng = **{total:.4f}** (bm25s: {ref:.4f}), hạng BM25 = {bm[d]['rank']}.\n")
    js["bm25_explain"] = {"qid": q0, "docs": bm}
    # normalisation + dense + fusion
    rows = []
    norm = {}
    for name, key in LIST_KEYS.items():
        sc = np.array(e0[f"{key}_scores"])
        docs = e0[f"{key}_docs"]
        r = []
        for d in (d_rel, d_top):
            if d in docs:
                i = docs.index(d)
                norm[(name, d)] = e0[f"{key}_scores_normalized"][i]
                r += [fmt(sc[i]), fmt(norm[(name, d)]), i + 1]
            else:
                norm[(name, d)] = 0.0
                r += ["–", "0", "–"]
        rows.append([name, fmt(sc.max()), fmt(sc.min())] + r)
    md.append("Điểm thô, chuẩn hóa min-max trên top-1000 của từng danh sách ((s − min)/(max − min)), và hạng:\n")
    md.append(md_table(["Danh sách", "max", "min", f"D{d_rel} thô", f"D{d_rel} chuẩn hóa", f"D{d_rel} hạng",
                        f"D{d_top} thô", f"D{d_top} chuẩn hóa", f"D{d_top} hạng"], rows))
    sc = llm.get(q0)
    w_llm = llm_weights([sc[s] for s in SRC]) if sc else np.full(4, .25)
    md.append(f"\nĐiểm LLM (0–5) cho top-1 của OS/OD/ES/ED: {', '.join(f'{s} {int(sc[s])}' for s in SRC)} → "
              f"QuDAR-llm w = softmax(điểm/3) = ({', '.join(fmt(x, 3) for x in w_llm)}).\n")
    rows = []
    for mname, w in [("Equal", np.full(4, .25)), ("Static-train", W["Static-train"][q0]), ("QuDAR-llm", w_llm),
                     ("BM25+Contriever CombSUM", np.array([.5, .5, 0, 0]))]:
        ranking = E.rank_weighted(e0, w)
        rk = {d: i + 1 for i, (d, _) in enumerate(ranking)}
        fs = {d: sum(w[j] * norm[(s, d)] for j, s in enumerate(SRC)) for d in (d_rel, d_top)}
        rows.append([mname, "(" + ", ".join(fmt(x, 2) for x in w) + ")", fmt(fs[d_rel]), rk.get(d_rel),
                     fmt(fs[d_top]), rk.get(d_top), fmt(pq[{'Equal': 'QuDAR-simple (Equal)'}.get(mname, mname)][q0]['AP'])])
    rk_lists = list_ranks(e0)
    rrf_rank = {d: i + 1 for i, (d, _) in enumerate(E.rank_rrf(e0))}
    rrf_full = {}
    for d in (d_rel, d_top):
        parts = []
        for name, key in LIST_KEYS.items():
            docs = e0[f"{key}_docs"]
            if d in docs:
                parts.append(1 / (60 + docs.index(d) + 1))
        rrf_full[d] = sum(parts)
    rows.append(["RRF (4 danh sách)", "1/(60 + hạng)", fmt(rrf_full[d_rel]), rrf_rank.get(d_rel), fmt(rrf_full[d_top]),
                 rrf_rank.get(d_top), fmt(pq["QuDAR-simple (RRF)"][q0]["AP"])])
    md.append(md_table(["Công thức", "w (OS, OD, ES, ED)", f"điểm D{d_rel}", f"hạng D{d_rel}", f"điểm D{d_top}",
                        f"hạng D{d_top}", "AP của truy vấn"], rows))
    md.append(f"\nAP của từng danh sách đơn: " + ", ".join(f"{s} {fmt(pq[s][q0]['AP'])}" for s in SRC) + ".\n")

    # ============================== 4. CHỈ MỤC + XỬ LÝ TRUY VẤN ==============================
    md.append("## 4. Lập chỉ mục và xử lý truy vấn\n")
    n_post = sum(len(p) for p in main_idx.postings.values())
    top_df5 = sorted(((len(p), t) for t, p in main_idx.postings.items()), reverse=True)[:8]
    md.append(f"Chỉ mục ngược (T5): {main_idx.N} tài liệu, {len(main_idx.postings)} term, {n_post} posting "
              f"(trung bình {n_post / len(main_idx.postings):.1f} tài liệu/term), avgdl {main_idx.avgdl:.1f}. "
              f"Thời gian dựng bằng bm25s: {stats['BM25-T5_regex+stop+stem']['index_s']} s cho cả 1.400 tài liệu. "
              "Posting dài nhất: " + ", ".join(f"'{t}' ({n})" for n, t in top_df5) + ".\n")
    md.append(f"Posting list (docid:tf, 8 phần tử đầu) của các term trong truy vấn {q0}:\n")
    rows = []
    for t in dict.fromkeys(main_idx.q_tokens(Q[q0])):
        p = main_idx.postings.get(t, [])
        rows.append([t, len(p), fmt(main_idx.idf(t), 3) if p else "–",
                     " ".join(f"{ids[i]}:{f}" for i, f in p[:8]) + (" …" if len(p) > 8 else "")])
    md.append(md_table(["term", "df", "idf", "posting"], rows))
    ranked, steps = main_idx.search(Q[q0], trace=True)
    md.append(f"\nVết xử lý truy vấn term-at-a-time cho Q{q0} (số tài liệu trong bộ tích lũy sau mỗi term):\n")
    md.append("Term lặp lại trong truy vấn được cộng điểm thêm một lần nữa (như bm25s), nhưng không chạm thêm tài liệu mới.\n")
    md.append(md_table(["#", "term", "độ dài posting", "tài liệu đã chạm"],
                       [[k + 1, t, n, acc] for k, (t, n, acc) in enumerate(steps)]))
    md.append(f"\nKết quả: {len(ranked)} tài liệu có điểm > 0 (trên {main_idx.N}); top-5: "
              + ", ".join(f"D{ids[i]} {s:.3f}{' ✓' if rel(q0, ids[i]) else ''}" for i, s in ranked[:5]) + ".\n")
    r2, st2 = idx["T2_regex"].search(Q[q0], trace=True)
    md.append(f"Cùng truy vấn với T2 (không bỏ stopword): {len(st2)} term, chạm {len(r2)} tài liệu.\n")
    ct = stats.get("Contriever", {})
    md.append(f"Chỉ mục dense phẳng: ma trận {main_idx.N} × 768 (fp16 ≈ {main_idx.N * 768 * 2 / 1e6:.2f} MB); mỗi "
              f"truy vấn cần {main_idx.N} tích vô hướng. Encode corpus bằng Contriever: {ct.get('index_s', '?')} s trên "
              f"{ct.get('device', '?')} (Step 11a).\n")

    # ============================== 5. TRƯỜNG HỢP TỐT / XẤU ==============================
    md.append("## 5. Trường hợp tốt và xấu\n")
    qs_all = sorted(Q, key=int)
    for a, b in [("Static-train", "OS"), ("QuDAR-llm", "QuDAR-simple (Equal)"), ("ES", "OS")]:
        d = sorted(((pq[a][q]["AP"] - pq[b][q]["AP"], q) for q in qs_all))
        win = sum(x > 1e-9 for x, _ in d)
        loss = sum(x < -1e-9 for x, _ in d)
        md.append(f"**{a} so với {b}**: tốt hơn ở {win} truy vấn, kém hơn ở {loss}, bằng ở {len(d) - win - loss}. "
                  "Tăng nhiều nhất: " + ", ".join(f"Q{q} ({x:+.3f})" for x, q in d[::-1][:5])
                  + ". Giảm nhiều nhất: " + ", ".join(f"Q{q} ({x:+.3f})" for x, q in d[:5]) + ".\n")
    fail = [q for q in qs_all if max(pq[m][q]["AP"] for m in ("OS", "OD", "ES", "ED", "Static-train", "QuDAR-llm",
                                                                "Model B")) < 0.05]
    md.append(f"Truy vấn mà mọi phương pháp đều có AP < 0.05: {len(fail)} ({', '.join('Q' + q for q in fail)}).\n")
    js["fail_all"] = fail

    methods = ["OS", "OD", "ES", "ED", "QuDAR-simple (Equal)", "QuDAR-simple (RRF)", "QuDAR-llm", "Static-train",
               "Model B"]
    for q in args.cases:
        e = rr[q]
        lr = list_ranks(e)
        fused = {m: {d: i + 1 for i, (d, _) in enumerate(
            E.rank_rrf(e) if m == "QuDAR-simple (RRF)" else E.rank_weighted(e, W[m][q]))}
            for m in ("QuDAR-simple (RRF)", "QuDAR-llm", "Static-train", "Model B", "QuDAR-simple (Equal)")}
        ranks = {**lr, **fused}
        md.append(f"### Q{q}: {Q[q]}\n")
        md.append(f"Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _{exp.get(q, '')[:300]}…_\n")
        sc = llm.get(q, {})
        md.append("Điểm LLM cho top-1: " + ", ".join(f"{s} {int(sc[s])}" for s in SRC if s in sc)
                  + "; w QuDAR-llm = (" + ", ".join(fmt(x, 3) for x in W["QuDAR-llm"][q]) + ").\n")
        md.append(md_table(["", *methods], [["AP", *[fmt(pq[m][q]["AP"]) for m in methods]]]))
        judged = sorted(raw[q].items(), key=lambda x: (x[1] if x[1] > 0 else 9, x[0]))
        rows = [[f"D{d}", lv, *[ranks[m].get(d, "–") for m in methods], title(d)[:90]] for d, lv in judged]
        md.append("\nCác tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không "
                  "liên quan) và hạng của chúng:\n")
        md.append(md_table(["Tài liệu", "Mức", *methods, "Tiêu đề"], rows))
        tops = []
        for m in ("OS", "OD", "ES"):
            top = sorted(ranks[m], key=ranks[m].get)[:3]
            tops.append(f"{m}: " + ", ".join(f"D{d}{' ✓' if rel(q, d) else ''} ({title(d)[:60]})" for d in top))
        md.append("\nTop-3: \n" + "\n".join(f"- {t}" for t in tops) + "\n")

    (out / "examples.md").write_text("\n".join(md), encoding="utf-8")
    (out / "examples.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"Đã ghi {out / 'examples.md'} ({sum(len(x) for x in md)} ký tự) và examples.json")


if __name__ == "__main__":
    main()
