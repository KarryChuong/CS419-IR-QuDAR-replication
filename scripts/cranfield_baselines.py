"""Step 11a – Cranfield: các mô hình nền và bảng MAP / P / R / F1.

Chạy hai mô hình của đồ án trên Cranfield với truy vấn gốc (chưa mở rộng):
  * BM25 (bm25s, method="lucene", k1=1.5, b=0.75) – đúng cấu hình đã dùng cho BEIR (danh sách OS)
  * Contriever (facebook/contriever, tiền tố "query: "/"passage: ", mean pooling, chuẩn hóa L2,
    vector fp16 như DenseIndexer) – danh sách OD

và 5 cách chọn term cho BM25 (cùng công thức chấm điểm, chỉ khác bước tách term), làm bằng chứng
cho mục "Chọn term":
  T1 split        lower().split()  – cách của mã gốc QuDAR (rank_bm25), giữ cả dấu câu
  T2 regex        biểu thức chính quy \\w\\w+ của bm25s, không bỏ stopword, không stemming
  T3 regex+stop   T2 + bỏ stopword tiếng Anh
  T4 regex+stem   T2 + Snowball stemming (PyStemmer)
  T5 regex+stop+stem  = cấu hình chính của đồ án

Danh sách trả về của BM25 = các tài liệu có điểm > 0 (chứa ít nhất một term của truy vấn), tối đa
--top-k; của Contriever = top --top-k theo tích vô hướng.  Độ đo: xem scripts/ir_metrics.py.

Cách chạy (từ thư mục gốc repo, môi trường cài theo requirements.txt):
    python scripts/cranfield_baselines.py --data data/cranfield --out results/step11_cranfield
    (thêm --skip-dense nếu chỉ muốn chạy BM25)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ir_metrics  # noqa: E402

VARIANTS = {
    "T1_split": dict(kind="split"),
    "T2_regex": dict(kind="regex", stopwords=None, stem=False),
    "T3_regex+stop": dict(kind="regex", stopwords="en", stem=False),
    "T4_regex+stem": dict(kind="regex", stopwords=None, stem=True),
    "T5_regex+stop+stem": dict(kind="regex", stopwords="en", stem=True),
}
MAIN_BM25 = "T5_regex+stop+stem"


def load_data(data_dir: Path):
    corpus = [json.loads(l) for l in open(data_dir / "corpus.jsonl", encoding="utf-8")]
    ids = [d["_id"] for d in corpus]
    texts = [(" ".join(p for p in [d.get("title"), d.get("text")] if p)).strip() for d in corpus]
    queries = {}
    for l in open(data_dir / "queries.jsonl", encoding="utf-8"):
        r = json.loads(l)
        queries[r["_id"]] = r["text"]
    qrels = ir_metrics.load_qrels(data_dir / "qrels" / "test.tsv")
    return ids, texts, queries, qrels


def tokenize(texts: list[str], cfg: dict) -> list[list[str]]:
    if cfg["kind"] == "split":
        return [t.lower().split() for t in texts]
    import bm25s
    import Stemmer
    stemmer = Stemmer.Stemmer("english") if cfg["stem"] else None
    return bm25s.tokenize(texts, stopwords=cfg["stopwords"], stemmer=stemmer, return_ids=False, show_progress=False)


def run_bm25(ids, texts, queries, cfg, top_k):
    import bm25s
    t0 = time.time()
    doc_tokens = tokenize(texts, cfg)
    retriever = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    retriever.index(doc_tokens, show_progress=False)
    t_index = time.time() - t0

    qids = list(queries)
    t0 = time.time()
    q_tokens = tokenize([queries[q] for q in qids], cfg)
    docs, scores = retriever.retrieve(q_tokens, k=min(top_k, len(ids)), show_progress=False,
                                      backend_selection="numpy")
    run = {}
    for row, q in enumerate(qids):
        keep = scores[row] > 0
        run[q] = [(ids[i], float(s)) for i, s in zip(docs[row][keep], scores[row][keep])]
    t_query = time.time() - t0
    vocab = len(retriever.vocab_dict) - (1 if "" in retriever.vocab_dict else 0)
    n_postings = int(sum(len(set(t)) for t in doc_tokens))
    stats = {"index_s": round(t_index, 3), "query_s": round(t_query, 3), "vocab": vocab,
             "postings": n_postings, "avg_doc_terms": round(float(np.mean([len(t) for t in doc_tokens])), 1),
             "avg_query_terms": round(float(np.mean([len(t) for t in q_tokens])), 2)}
    return run, stats


def run_contriever(ids, texts, queries, top_k, model_name, device, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    def encode(batch_texts, prefix):
        out = []
        for i in range(0, len(batch_texts), batch_size):
            chunk = [prefix + t for t in batch_texts[i:i + batch_size]]
            enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                v = torch.nn.functional.normalize(v, p=2, dim=1)
            out.append(v.float().cpu().numpy().astype(np.float16))
            done = min(i + batch_size, len(batch_texts))
            print(f"\r  encode {prefix.strip()} {done}/{len(batch_texts)}", end="", flush=True)
        print()
        return np.concatenate(out).astype(np.float32)

    t0 = time.time()
    doc_emb = encode(texts, "passage: ")
    t_index = time.time() - t0
    qids = list(queries)
    t0 = time.time()
    q_emb = encode([queries[q] for q in qids], "query: ")
    sims = q_emb @ doc_emb.T
    run = {}
    k = min(top_k, len(ids))
    for row, q in enumerate(qids):
        top = np.argsort(-sims[row], kind="stable")[:k]
        run[q] = [(ids[i], float(sims[row, i])) for i in top]
    t_query = time.time() - t0
    stats = {"index_s": round(t_index, 2), "query_s": round(t_query, 2), "device": device,
             "dim": int(doc_emb.shape[1]), "model": model_name}
    return run, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cranfield")
    ap.add_argument("--out", default="results/step11_cranfield")
    ap.add_argument("--top-k", type=int, default=1000)
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--model", default="facebook/contriever")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids, texts, queries, qrels = load_data(data)
    print(f"Cranfield: {len(ids)} tài liệu, {len(queries)} truy vấn, "
          f"{sum(len(v) for v in qrels.values())} dòng qrels")

    results, stats = {}, {}
    print("\n[BM25] 5 cách chọn term")
    for name, cfg in VARIANTS.items():
        run, st = run_bm25(ids, texts, queries, cfg, args.top_k)
        results[f"BM25-{name}"] = ir_metrics.evaluate(run, qrels)
        stats[f"BM25-{name}"] = st
        if name == MAIN_BM25:
            ir_metrics.save_run(run, out / "runs" / "OS_bm25.json.gz")
        print(f"  {name:22s} MAP={results[f'BM25-{name}'][1]['AP']:.4f}  vocab={st['vocab']}  "
              f"index={st['index_s']}s  query={st['query_s']}s")

    if not args.skip_dense:
        print("\n[Contriever] encode corpus + truy vấn")
        run, st = run_contriever(ids, texts, queries, args.top_k, args.model, args.device, args.batch_size)
        results["Contriever"] = ir_metrics.evaluate(run, qrels)
        stats["Contriever"] = st
        ir_metrics.save_run(run, out / "runs" / "OD_contriever.json.gz")
        print(f"  encode corpus {st['index_s']}s trên {st['device']}, truy vấn {st['query_s']}s")

    ir_metrics.write_tables(results, out)
    (out / "run_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Trung bình trên", len(qrels), "truy vấn ===")
    ir_metrics.print_table(results)
    print(f"\nĐã ghi: {out / 'metrics_mean.csv'}, metrics_per_query.csv, pr_curve.csv, run_stats.json, runs/")


if __name__ == "__main__":
    main()
