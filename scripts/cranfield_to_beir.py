"""Chuyển bộ Cranfield (bản lớp CS419) sang định dạng BEIR.

Cấu trúc nguồn:
    <src>/Cranfield/<docid>.txt      1.400 tài liệu, mỗi file một tài liệu (đã viết thường,
                                     dấu câu tách bằng khoảng trắng; câu đầu là tiêu đề)
    <src>/TEST/query.txt             225 dòng "qid<TAB>câu truy vấn" (qid 1..225)
    <src>/TEST/RES/<qid>.txt         qrels: "qid docid<TAB>mức"

Mức liên quan theo Cleverdon: 1 = trả lời trọn vẹn, 2 = liên quan cao, 3 = hữu ích làm nền,
4 = ít quan tâm, -1 = không liên quan. Như các thử nghiệm Cranfield gốc, mức 1–4 được coi là
liên quan. Trong qrels BEIR, gain = 5 - mức (1→4, ..., 4→1) để nDCG phân bậc đúng chiều;
-1 → 0. Các độ đo nhị phân (MAP, P, R, F1) coi gain ≥ 1 là liên quan.

Đầu ra (<out>):
    corpus.jsonl, queries.jsonl, qrels/test.tsv (định dạng BEIR)
    qrels/test_raw.tsv   giữ nguyên mức gốc của Cleverdon để tra cứu
    stats.json           thống kê kiểm tra

Chỉ dùng thư viện chuẩn.  Cách chạy:
    python scripts/cranfield_to_beir.py --src "D:/All_Dataset/Information_Retrieval/Cranfield" --out data/cranfield
"""
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\ufeff", "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    (out / "qrels").mkdir(parents=True, exist_ok=True)

    # --- tài liệu -------------------------------------------------------------------------
    doc_files = sorted((src / "Cranfield").glob("*.txt"), key=lambda p: int(p.stem))
    docs, empty = [], []
    for p in doc_files:
        text = clean(p.read_text(encoding="utf-8", errors="replace"))
        if not text:
            empty.append(p.stem)
        # Câu đầu tiên (trước " . ") là tiêu đề; giữ nguyên toàn văn trong "text" để BM25 và
        # Contriever thấy cùng một nội dung, "title" chỉ dùng khi hiển thị ví dụ.
        title = text.split(" . ", 1)[0] if " . " in text else ""
        docs.append({"_id": p.stem, "title": title, "text": text})
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            # BEIR ghép title + text khi đánh chỉ mục; để title rỗng trong corpus
            # tránh lặp tiêu đề hai lần (text đã chứa tiêu đề).
            f.write(json.dumps({"_id": d["_id"], "title": "", "text": d["text"]}, ensure_ascii=False) + "\n")
    with open(out / "titles.json", "w", encoding="utf-8") as f:
        json.dump({d["_id"]: d["title"] for d in docs}, f, ensure_ascii=False)
    doc_ids = {d["_id"] for d in docs}

    # --- truy vấn -------------------------------------------------------------------------
    queries = {}
    for line in (src / "TEST" / "query.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        qid, text = line.split("\t", 1)
        queries[qid.strip()] = clean(text)
    with open(out / "queries.jsonl", "w", encoding="utf-8") as f:
        for qid in sorted(queries, key=int):
            f.write(json.dumps({"_id": qid, "text": queries[qid]}, ensure_ascii=False) + "\n")

    # --- qrels ----------------------------------------------------------------------------
    raw = defaultdict(dict)
    problems = []
    for p in sorted((src / "TEST" / "RES").glob("*.txt"), key=lambda p: int(p.stem)):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) == 2:
                # Bản lớp có đúng một dòng thiếu mức: "40 85". Cặp này có trong qrels gốc (tổng
                # 1.837 dòng khớp ir_datasets) nên vẫn coi là liên quan; gán mức thấp nhất (4),
                # theo quy tắc Cleverdon nhận mức thấp hơn khi đánh giá không rõ ràng.
                problems.append(f"{p.name}: '{line.strip()}' thiếu mức, gán mức 4")
                parts.append("4")
            qid, did, lvl = parts[0], parts[1], int(parts[2])
            if qid != p.stem:
                problems.append(f"{p.name}: qid {qid} khác tên file")
            if did not in doc_ids:
                problems.append(f"{p.name}: docid {did} không có trong corpus")
            if did in raw[qid] and raw[qid][did] != lvl:
                problems.append(f"{p.name}: docid {did} lặp với mức khác nhau")
            raw[qid][did] = lvl

    with open(out / "qrels" / "test_raw.tsv", "w", encoding="utf-8") as fr, \
         open(out / "qrels" / "test.tsv", "w", encoding="utf-8") as fb:
        fr.write("query-id\tcorpus-id\tcleverdon-level\n")
        fb.write("query-id\tcorpus-id\tscore\n")
        for qid in sorted(raw, key=int):
            for did, lvl in raw[qid].items():
                fr.write(f"{qid}\t{did}\t{lvl}\n")
                gain = 5 - lvl if 1 <= lvl <= 4 else 0
                fb.write(f"{qid}\t{did}\t{gain}\n")

    # --- thống kê kiểm tra -----------------------------------------------------------------
    n_rel = [sum(1 for l in raw[q].values() if 1 <= l <= 4) for q in queries]
    levels = Counter(l for q in raw for l in raw[q].values())
    doc_len = [len(d["text"].split()) for d in docs]
    q_len = [len(t.split()) for t in queries.values()]
    stats = {
        "n_docs": len(docs),
        "empty_docs": empty,
        "n_queries": len(queries),
        "queries_without_qrels": sorted(set(queries) - set(raw), key=int),
        "qrels_without_query": sorted(set(raw) - set(queries), key=int),
        "n_judgements": sum(levels.values()),
        "levels": {str(k): v for k, v in sorted(levels.items())},
        "relevant_per_query": {"mean": round(statistics.mean(n_rel), 2), "min": min(n_rel),
                               "median": statistics.median(n_rel), "max": max(n_rel)},
        "doc_len_tokens": {"mean": round(statistics.mean(doc_len), 1), "max": max(doc_len)},
        "query_len_tokens": {"mean": round(statistics.mean(q_len), 1), "min": min(q_len),
                             "max": max(q_len)},
        "problems": problems,
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
