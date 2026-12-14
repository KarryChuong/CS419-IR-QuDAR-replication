#import "lib.typ": *
// 1. Cấu hình giao diện và typography
#show: report.with(
  theme: "academic",
  draft: false,
)
#set heading(supplement: [Mục])

// 2. Trang bìa
#report-cover(
  course-name: "Truy xuất thông tin",
  course-id: "CS419.R11", 
  title: block(width: 92%, {
    set par(justify: false, first-line-indent: 0pt)
    set text(size: 15pt)
    align(center)[Nghiên cứu và đánh giá phương pháp \ kết hợp điểm xếp hạng \ thích ứng theo truy vấn QuDAR \ trong truy xuất tài liệu]
  }),
  instructor: "TS. Nguyễn Trọng Chỉnh",
  group-name: "Nhóm CTB",
  members: (
    ("Bùi Huy Chương", "24520230"),
    ("Nguyễn Thái Bảo", "24520173"),
    ("Phạm Duy Tân", "24521584"),
  ),
  date: "Thành phố Hồ Chí Minh, Tháng 12, năm 2026",
  // Resolve the asset relative to main.typ, independent of the compile root.
  logo: read("assets/LOGO_UIT.PNG", encoding: none),
)

// 3. Phần mở đầu (Frontmatter)
#pagebreak()
#outline()

#list-of-tables()
#list-of-figures()
#list-of-abbreviations((
  IR: ("Information Retrieval", "Truy xuất thông tin"),
  BM25: ("Best Matching 25", "Hàm xếp hạng xác suất BM25"),
  LLM: ("Large Language Model", "Mô hình ngôn ngữ lớn"),
  RAG: ("Retrieval-Augmented Generation", "Sinh văn bản có tăng cường truy xuất"),
  QuDAR: ("Query-Wise Dual-Perspective Adaptive Retrieval", "Truy xuất thích ứng hai góc nhìn theo từng câu truy vấn"),
  DAT: ("Dynamic Alpha Tuning", "Điều chỉnh động hệ số alpha"),
  RRF: ("Reciprocal Rank Fusion", "Trộn theo nghịch đảo thứ hạng"),
  OS: ("Original query, Sparse retriever", "BM25 với câu truy vấn gốc"),
  OD: ("Original query, Dense retriever", "Contriever với câu truy vấn gốc"),
  ES: ("Expanded query, Sparse retriever", "BM25 với câu truy vấn mở rộng"),
  ED: ("Expanded query, Dense retriever", "Contriever với câu truy vấn mở rộng"),
  UB: ("Upper Bound", "Cận trên"),
  nDCG: ("normalized Discounted Cumulative Gain", "Độ lợi tích lũy chiết khấu chuẩn hóa"),
  BEIR: ("Benchmarking IR", "Bộ dữ liệu chuẩn đánh giá truy xuất"),
  FAISS: ("Facebook AI Similarity Search", "Thư viện tìm kiếm vector tương tự"),
  MAP: ("Mean Average Precision", "Trung bình của độ chính xác trung bình"),
  AP: ("Average Precision", "Độ chính xác trung bình của một câu truy vấn"),
  "P, R, F1": ("Precision, Recall, F1-score", "Độ chính xác, độ phủ, trung bình điều hòa của P và R"),
  CombSUM: ("Combination by Sum", "Trộn bằng tổng điểm (có trọng số)"),
  TAAT: ("Term-at-a-time", "Xử lý câu truy vấn lần lượt theo từng term"),
  IDF: ("Inverse Document Frequency", "Tần suất tài liệu nghịch đảo"),
  BIM: ("Binary Independence Model", "Mô hình độc lập nhị phân"),
))

#pagebreak()
#heading(level: 1, numbering: none)[MỞ ĐẦU]

Một hệ truy xuất thông tin hiện đại thường không dựa vào một bộ truy xuất duy nhất. Bộ truy xuất thưa (sparse) như BM25 mạnh ở việc khớp chính xác từ khóa, còn bộ truy xuất dày (dense) dựa trên mạng nơ-ron mạnh ở việc khớp ngữ nghĩa. Câu truy vấn cũng có thể được mở rộng bằng mô hình ngôn ngữ lớn (LLM) để bổ sung ngữ cảnh. Kết hợp các nguồn này cho ra nhiều danh sách kết quả, và câu hỏi đặt ra là: *nên kết hợp điểm của các danh sách theo công thức nào, với trọng số nào, để có thứ hạng cuối cùng tốt nhất?*

Đồ án thuộc bài toán *"Chọn công thức tính giá trị xếp hạng tốt nhất"*, với đề tài *"Nghiên cứu và đánh giá phương pháp kết hợp điểm xếp hạng thích ứng theo truy vấn QuDAR trong truy xuất tài liệu"*. QuDAR @kim2026qudar (ACL 2026) trộn bốn danh sách kết quả (BM25 hoặc Contriever, với câu truy vấn gốc hoặc câu truy vấn mở rộng) bằng trọng số được chọn riêng cho từng câu truy vấn. Đồ án chạy lại pipeline mã nguồn mở của chính các tác giả trên bốn bộ dữ liệu của bài báo, bổ sung những phần còn thiếu để chạy được trên corpus hàng triệu tài liệu, đối chiếu với bài báo, rồi đánh giá toàn bộ các mô hình và công thức xếp hạng trên bộ ngữ liệu chuẩn Cranfield @cleverdon1967 theo MAP, P, R và F1.

*Nội dung tập trung.* Trong năm nội dung của đồ án, nhóm tập trung vào hai nội dung. *Nội dung 3 (mô hình và công thức xếp hạng) là nội dung tập trung chính*: đồ án so sánh hai mô hình biểu diễn (mô hình xác suất BM25 và mô hình vector dày Contriever) và hai công thức kết hợp điểm (tổng điểm có trọng số CombSUM và trộn theo thứ hạng RRF), cùng các chiến lược chọn trọng số tĩnh và thích ứng theo truy vấn, trên năm bộ dữ liệu và có kiểm định thống kê. *Nội dung 2 (chọn term) cũng được tập trung*: đồ án so sánh năm cách chọn term cho BM25 trên Cranfield có kiểm định thống kê, và đối chiếu cách của mã nguồn gốc với cách của đồ án trên FiQA, SciDocs. Nội dung 4 (lập chỉ mục, xử lý câu truy vấn) được trình bày ở mức cơ bản: chỉ mục ngược cho BM25, với đủ thuật toán và ví dụ trên dữ liệu thật, không đi sâu so sánh các loại chỉ mục. @tab:content-map cho biết mỗi nội dung được trình bày ở đâu.

#figure(
  text(size: 9.5pt, table(
    columns: (3.6cm, 1fr, 4.4cm),
    align: (left, left, left),
    table.header([*Nội dung*], [*Trình bày*], [*Vị trí*]),
    [1. Giới thiệu], [Bài toán, bài báo QuDAR, mục tiêu và phạm vi], [Chương 1],
    [2. Chọn term (*tập trung*)], [Tách từ bằng regex, bỏ stopword, stemming Snowball; lý do chọn; ví dụ trên Cranfield; so sánh 5 cách chọn term có kiểm định; đối chiếu với cách của mã nguồn gốc trên FiQA, SciDocs], [@sec:terms, @sec:cran-terms, @sec:bm25],
    [3. Mô hình + công thức xếp hạng (*tập trung chính*)], [BM25 (nguồn gốc xác suất) và Contriever; CombSUM và RRF; chiến lược chọn trọng số của QuDAR và các mở rộng; ví dụ tính bằng số thật; so sánh trên 5 bộ dữ liệu có kiểm định], [@sec:bm25-theory, @sec:dense-theory, @sec:fusion-theory; Chương 3; @sec:cranfield, @sec:beir],
    [4. Lập chỉ mục + xử lý câu truy vấn], [Chỉ mục ngược cho BM25: thuật toán dựng chỉ mục và xử lý câu truy vấn term-at-a-time; ví dụ posting list thật. Phía dense dùng chỉ mục phẳng (tìm kiếm vét cạn)], [@sec:index-theory, @sec:impl-index],
    [5. Đánh giá + diễn giải], [MAP, P, R, F1 trên Cranfield và bốn bộ BEIR; diễn giải trường hợp tốt và xấu trên FiQA và Cranfield], [Chương 5 (@sec:cranfield, @sec:beir, @sec:cases)],
  )),
  caption: [Năm nội dung của đồ án và vị trí trình bày],
) <tab:content-map>

*Cấu trúc báo cáo.* Chương 1 giới thiệu bài toán và bài báo QuDAR. Chương 2 trình bày cơ sở lý thuyết: chọn term, hai mô hình truy xuất và nguồn gốc công thức xếp hạng, thuật toán lập chỉ mục và xử lý câu truy vấn, các công thức trộn điểm và các độ đo đánh giá. Chương 3 trình bày phương pháp chính của đề tài, QuDAR, cùng các mở rộng của nhóm. Chương 4 mô tả cài đặt chương trình. Chương 5 trình bày thử nghiệm, kết quả MAP/P/R/F1 và diễn giải các trường hợp đúng, sai. Chương 6 trình bày các hướng mở rộng và đánh giá RAG. Chương 7 kết luận và nêu hướng phát triển.

Toàn bộ mã nguồn, notebook, log và kết quả của đồ án được công bố tại GitHub `KarryChuong/CS419-IR-QuDAR-replication`, nhánh `cs419-course-project`.

#pagebreak()
#heading(level: 1, numbering: none)[THÀNH VIÊN VÀ PHÂN CÔNG]
#set text(font: "New Computer Modern")
#figure(
  {
  set par(justify: false, first-line-indent: 0pt)
  set text(size: 10pt)
  table(
    columns: (2.9cm, 1.9cm, 3.2cm, 1fr),
    align: (left, center, left, left),
    table.header([*Họ và tên*], [*MSSV*], [*Phụ trách*], [*Công việc*]),
    [Bùi Huy Chương], [24520230], [Xếp hạng và đánh giá],
    [Tìm hiểu bài báo và mã nguồn QuDAR, lập kế hoạch. Quét lưới 1.331 bộ trọng số và các phương pháp trộn (CombSUM, RRF, QuDAR-confidence). Thí nghiệm mở rộng: Static-train, mô hình học trọng số (Model A/B, Direct, Gated). Chạy QuDAR trên Cranfield; tính MAP, P, R, F1 và kiểm định thống kê trên năm bộ dữ liệu; phân tích trường hợp tốt, xấu. Viết Mở đầu, chương 1, 3, 5 và tổng hợp báo cáo.],
    [Nguyễn Thái Bảo], [24520173], [LLM: mở rộng câu truy vấn, chấm điểm, RAG],
    [Sinh câu truy vấn mở rộng bằng LLaMA 3.1-8B (vLLM) cho bốn bộ BEIR và Cranfield. Chấm điểm top-1 bằng gpt-4o-mini (QuDAR-llm, DAT); thí nghiệm thứ tự đoạn văn, đo và khử thiên lệch vị trí. Lập bảng so sánh với bài báo và vẽ các hình. Đánh giá RAG với Qwen. Làm slide, dàn trang báo cáo Typst, viết chương 6, 7.],
    [Phạm Duy Tân], [24521584], [Dữ liệu, chọn term, chỉ mục, truy xuất],
    [Tải BEIR, chuyển Cranfield sang định dạng BEIR, tạo dataset Kaggle. Thay rank_bm25 bằng bm25s, so sánh năm cách chọn term, encode Contriever thành shard. Chạy bốn danh sách OS/OD/ES/ED, xử lý lỗi RAM/GPU, kiểm tra shard; chẩn đoán độ lệch BM25 và dense so với bài báo. Trích ví dụ minh họa từ dữ liệu thật (posting list, phép tính BM25). Viết chương 2, 4.],
  )
  },
  caption: [Thành viên và phân công công việc],
)

// 4. Nội dung các chương (Mainmatter)
#pagebreak()
#set page(numbering: "1")
#counter(page).update(1)
#include "chapters/01.typ"

#pagebreak()
#include "chapters/02.typ"

#pagebreak()
#include "chapters/03.typ"

#pagebreak()
#include "chapters/04.typ"

#pagebreak()
#include "chapters/05.typ"

#pagebreak()
#include "chapters/06.typ"

#pagebreak()
#include "chapters/07.typ"

// 5. Kết bài & Tài liệu tham khảo (Backmatter)
#pagebreak()
#bibliography(
  "ref.bib",
  title: "TÀI LIỆU THAM KHẢO",
  style: "ieee",
  full: false,
)
