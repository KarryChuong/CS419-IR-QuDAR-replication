= THỬ NGHIỆM VÀ ĐÁNH GIÁ

Chương này trình bày các thử nghiệm của đồ án: thiết lập chung, kết quả trên Cranfield, kết quả trên bốn bộ BEIR (đối chiếu với bài báo và đánh giá theo MAP, P, R, F1), những điểm mã nguồn khác bài báo, phân tích trọng số tối ưu, và diễn giải các trường hợp tốt, xấu.

== Thiết lập thử nghiệm <sec:setup>

*Dữ liệu.* Năm bộ dữ liệu ở @tab:datasets: bốn bộ BEIR của bài báo (tập test) và Cranfield (225 câu truy vấn).

*Phương pháp.* Mười sáu phương pháp xếp hạng, chia thành năm nhóm:
- bốn danh sách đơn OS, OD, ES, ED;
- hai mô hình BM25 và Contriever (câu gốc) kết hợp bằng hai công thức: CombSUM với trọng số 0.5/0.5, và RRF;
- các chiến lược của QuDAR trên bốn danh sách: Equal, RRF, QuDAR-confidence, QuDAR-llm, QuDAR-llm khử lệch;
- trọng số cố định và học được: Static-train, Model A, Model B (học trên FiQA và HotpotQA, áp dụng nguyên trạng cho các bộ khác);
- hai oracle: Static UB và Query-wise UB, chọn theo nDCG\@10 trên chính tập kiểm tra. Ở các bảng MAP, P, R, F1 của chương này, Static UB là _một_ bộ trọng số duy nhất (điểm lưới có nDCG\@10 trung bình cao nhất). Bảng so với bài báo (@tab:main) lại theo cách của bài báo: lấy giá trị lớn nhất của _từng_ độ đo trên lưới, các giá trị có thể đến từ những điểm lưới khác nhau, nên Recall\@10 của Static UB ở đó có thể cao hơn một chút (FiQA: 0.3631 so với 0.360).

*Độ đo.* Bắt buộc: MAP, P, R, F1, tính cả trên toàn bộ danh sách trả về (\@all) và tại $k = 5, 10, 20$ (@sec:eval-theory). Bổ sung: R-Precision, nDCG\@10, đường precision–recall nội suy 11 điểm. Danh sách trả về của một phương pháp gồm mọi tài liệu thực sự được các danh sách thành phần tìm thấy (với BM25: điểm lớn hơn 0), xếp theo điểm trộn. Khi hai tài liệu bằng điểm, đồ án giữ thứ tự xuất hiện trong các danh sách (OS, OD, ES, ED); `pytrec_eval` phá hòa theo mã tài liệu nên có thể lệch tối đa 0.0015 ở Equal và RRF (@sec:impl-check).

*Kiểm định.* Mười lăm phép so sánh cặp cố định trước (@tab:sig-all), với paired t-test và bootstrap; p-value được hiệu chỉnh Holm trong từng bộ dữ liệu và từng độ đo. Dấu \* đánh dấu chênh lệch có ý nghĩa (p sau Holm nhỏ hơn 0.05). Các bảng làm tròn 3 chữ số.

== Kết quả trên Cranfield <sec:cranfield>

=== Chọn term <sec:cran-terms>

@tab:cran-terms so sánh năm cách chọn term cho BM25 (cùng công thức xếp hạng, chỉ khác bước chọn term; xem @tab:ex-pipeline). @tab:cran-terms-sig kiểm định các chênh lệch.

#figure(
  text(size: 8.5pt, table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto),
  align: (left, center, center, center, center, center, center, center),
  table.header([*Cách chọn term*], [*Số term*], [*Số posting*], [*Tài liệu chạm/truy vấn*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*]),
  [T1: tách theo khoảng trắng], [10.769], [126.930], [1.398], [0.241], [0.195], [0.320], [0.220],
  [T2: regex], [7.436], [119.259], [1.362], [0.272], [0.218], [0.367], [0.247],
  [T3: regex + stopword], [7.404], [99.112], [822], [0.273], [0.220], [0.370], [0.249],
  [T4: regex + stemming], [4.722], [112.951], [1.371], [0.297], [0.231], [0.392], [0.262],
  [*T5: regex + stopword + stemming*], [*4.692*], [*92.947*], [*970*], [*0.301*], [*0.235*], [*0.397*], [*0.266*],
)),
  caption: [Năm cách chọn term cho BM25 trên Cranfield. "Tài liệu chạm" là số tài liệu có điểm lớn hơn 0 trung bình mỗi câu truy vấn],
) <tab:cran-terms>

#figure(
  text(size: 9pt, table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, center, center, center, center),
  table.header([*So sánh*], [*ΔMAP*], [*KTC 95% (bootstrap)*], [*Thắng/thua*], [*p (Holm)*]),
  [T5 − T1], [+0.0599], [[+0.0397; +0.0812]], [145/76], [< 0.001 \*],
  [T2 − T1], [+0.0305], [[+0.0150; +0.0482]], [111/102], [0.002 \*],
  [T3 − T2], [+0.0016], [[−0.0034; +0.0067]], [106/96], [0.550],
  [T4 − T2], [+0.0251], [[+0.0111; +0.0395]], [129/85], [0.002 \*],
  [T5 − T4], [+0.0042], [[+0.0001; +0.0088]], [111/90], [0.124],
  [T5 − T3], [+0.0278], [[+0.0140; +0.0426]], [132/80], [< 0.001 \*],
)),
  caption: [Kiểm định cặp giữa các cách chọn term trên AP (225 câu truy vấn, Holm trên 6 so sánh)],
) <tab:cran-terms-sig>

- *Tách bằng regex (T1 → T2)* tăng MAP 0.031 (có ý nghĩa). Tách theo khoảng trắng biến dấu câu thành term và giữ nguyên các dạng có gạch nối như "three-dimensional"; regex loại những term này, từ vựng giảm từ 10.769 xuống 7.436.
- *Stemming (T2 → T4)* là thành phần đóng góp chính: MAP +0.025, có ý nghĩa, tốt hơn ở 129 câu truy vấn và kém hơn ở 85. Từ vựng gọn thêm 37%.
- *Bỏ stopword (T2 → T3)* chỉ đổi MAP +0.002, không có ý nghĩa. Lợi ích nằm ở hiệu năng: số posting giảm 17% (119.259 → 99.112), và số tài liệu phải chấm điểm mỗi câu truy vấn giảm 40% (1.362 → 822).
- *Cấu hình của đồ án (T5)* hơn cách tách của mã nguồn gốc (T1) 0.060 MAP: P\@10 tăng từ 0.195 lên 0.235, tức trung bình thêm 0,4 tài liệu liên quan trong 10 kết quả đầu mỗi câu truy vấn.

=== Hai mô hình và hai công thức kết hợp

@tab:cran-main là kết quả đầy đủ của 16 phương pháp. Bốn dòng đầu và hai dòng tiếp theo trả lời câu hỏi trọng tâm của đồ án.

*BM25 so với Contriever.* BM25 đạt MAP 0.301, Contriever 0.196: chênh 0.105, khoảng tin cậy 95% là [−0.132; −0.078], Contriever chỉ tốt hơn ở 54/225 câu truy vấn và kém hơn ở 170 (@tab:cran-sig). Ở 10 kết quả đầu, BM25 tìm được trung bình 2,35 tài liệu liên quan (P\@10 = 0.235), Contriever 1,50. Cranfield gồm tóm tắt khí động học đầy thuật ngữ chính xác ("boundary layer", "hypersonic", "Mach number"), nên khớp đúng từ có lợi thế lớn; Contriever học trên văn bản phổ thông và chưa từng thấy miền này. Nhưng R\@all của BM25 chỉ là 0.952: *74 trong 1.612 cặp (câu truy vấn, tài liệu liên quan)*, thuộc 44 câu truy vấn, không chung term nào với câu truy vấn và không bao giờ được BM25 trả về (ví dụ câu truy vấn 153 ở @sec:terms). Contriever chấm điểm mọi tài liệu nên vẫn có thể tìm thấy chúng.

*CombSUM so với RRF trên hai mô hình.* Trộn BM25 và Contriever theo tỷ lệ 0.5/0.5 bằng CombSUM cho MAP 0.300, bằng RRF cho 0.296; BM25 một mình là 0.301. Không chênh lệch nào có ý nghĩa, và số câu tốt hơn/kém hơn gần cân bằng (CombSUM so với BM25: 113/107). Khi trộn ngang hàng với một mô hình yếu hơn hẳn, phần lợi ở các câu lệch từ vựng bị bù trừ bởi nhiễu ở các câu khác. Vấn đề nằm ở trọng số chứ không ở bản thân việc trộn: chỉ cần 70% BM25 + 30% Contriever (điểm tốt nhất trên trục BM25–Contriever của lưới), Recall\@10 đã tăng từ 0.397 lên 0.418. Đây là lập luận dẫn tới việc chọn trọng số cẩn thận, và tới QuDAR.

=== Toàn bộ 16 phương pháp

#figure(
  text(size: 8pt, table(
  columns: (auto,) + (1fr,) * 9,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*], [*P\@all*], [*R\@all*], [*F1\@all*], [*nDCG*], [*|L|*]),
  [OS (BM25)], [0.301], [0.235], [0.397], [0.266], [0.008], [0.952], [0.016], [0.365], [892],
  [OD (Contriever)], [0.196], [0.150], [0.257], [0.172], [0.007], [0.979], [0.014], [0.235], [1.000],
  [ES (BM25, mở rộng)], [0.255], [0.189], [0.321], [0.215], [0.007], [0.982], [0.014], [0.290], [1.000],
  [ED (Contriever, mở rộng)], [0.204], [0.162], [0.272], [0.184], [0.007], [0.983], [0.014], [0.245], [1.000],
  table.hline(stroke: 0.4pt),
  [BM25 + Contriever, CombSUM], [0.300], [0.233], [0.399], [0.266], [0.006], [0.997], [0.012], [0.362], [1.221],
  [BM25 + Contriever, RRF], [0.296], [0.224], [0.384], [0.257], [0.006], [0.997], [0.012], [0.354], [1.221],
  table.hline(stroke: 0.4pt),
  [RRF (4 danh sách)], [0.304], [0.242], [0.412], [0.276], [0.005], [1.000], [0.011], [0.361], [1.339],
  [Equal (4 danh sách)], [0.319], [0.247], [0.411], [0.279], [0.005], [1.000], [0.011], [0.369], [1.339],
  [QuDAR-confidence], [0.319], [0.248], [0.415], [0.281], [0.005], [1.000], [0.011], [0.371], [1.339],
  [QuDAR-llm], [0.326], [0.251], [0.423], [0.285], [0.005], [1.000], [0.011], [0.382], [1.339],
  [QuDAR-llm khử lệch], [0.324], [0.250], [0.419], [0.283], [0.005], [1.000], [0.011], [0.380], [1.339],
  table.hline(stroke: 0.4pt),
  [Static-train], [0.329], [0.251], [0.420], [0.284], [0.005], [1.000], [0.011], [0.383], [1.339],
  [Model A], [0.328], [0.248], [0.418], [0.281], [0.005], [1.000], [0.011], [0.379], [1.313],
  [Model B], [0.326], [0.250], [0.425], [0.284], [0.006], [0.998], [0.011], [0.388], [1.260],
  table.hline(stroke: 0.4pt),
  [Static UB (oracle)], [0.334], [0.252], [0.429], [0.287], [0.005], [1.000], [0.011], [0.392], [1.339],
  [Query-wise UB (oracle)], [0.422], [0.313], [0.526], [0.355], [0.006], [0.984], [0.012], [0.528], [1.216],
)),
  caption: [MAP, P, R, F1 trên Cranfield (225 câu truy vấn). \@all: trên toàn bộ danh sách trả về; nDCG: nDCG\@10; $|L|$: độ dài trung bình của danh sách],
) <tab:cran-main>

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 7,
  align: (left, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*P\@5*], [*R\@5*], [*F1\@5*], [*P\@20*], [*R\@20*], [*F1\@20*], [*R-Prec*]),
  [OS (BM25)], [0.316], [0.292], [0.271], [0.154], [0.494], [0.217], [0.303],
  [OD (Contriever)], [0.198], [0.170], [0.166], [0.106], [0.345], [0.150], [0.182],
  [BM25 + Contriever, CombSUM], [0.308], [0.278], [0.261], [0.157], [0.505], [0.221], [0.285],
  [BM25 + Contriever, RRF], [0.286], [0.258], [0.244], [0.153], [0.495], [0.216], [0.270],
  [RRF (4 danh sách)], [0.291], [0.264], [0.247], [0.165], [0.532], [0.232], [0.285],
  [Equal (4 danh sách)], [0.318], [0.291], [0.272], [0.166], [0.531], [0.234], [0.308],
  [QuDAR-llm], [0.331], [0.296], [0.280], [0.167], [0.534], [0.235], [0.321],
  [Static-train], [0.332], [0.301], [0.282], [0.169], [0.537], [0.237], [0.326],
  [Model B], [0.340], [0.312], [0.292], [0.165], [0.534], [0.233], [0.320],
  [Query-wise UB (oracle)], [0.418], [0.378], [0.358], [0.178], [0.580], [0.252], [0.414],
)),
  caption: [P, R, F1 tại 5 và 20 kết quả đầu, và R-Precision trên Cranfield],
) <tab:cran-k>

#figure(
  image("../assets/figures/fig_cranfield_pr.png", width: 92%),
  caption: [Đường precision–recall nội suy 11 điểm trên Cranfield],
) <fig:cran-pr>

#figure(
  text(size: 8.5pt, table(
  columns: (auto, auto, auto, auto, auto, auto),
  align: (left, center, center, center, center, center),
  table.header([*A − B*], [*ΔMAP*], [*KTC 95% của ΔMAP*], [*Thắng/thua*], [*p (Holm)*], [*ΔF1\@10*]),
  [_Hai mô hình_], [], [], [], [], [],
  [OD (Contriever) − OS (BM25)], [−0.1053 \*], [[−0.1324; −0.0779]], [54/170], [< 0.001], [−0.0943 \*],
  [_Hai công thức trên 2 mô hình_], [], [], [], [], [],
  [BM25 + Contriever, CombSUM − OS (BM25)], [−0.0011], [[−0.0173; +0.0147]], [113/107], [1.000], [−0.0005],
  [BM25 + Contriever, RRF − OS (BM25)], [−0.0051], [[−0.0247; +0.0143]], [105/115], [1.000], [−0.0095],
  [BM25 + Contriever, CombSUM − BM25 + Contriever, RRF], [+0.0040], [[−0.0059; +0.0135]], [115/105], [1.000], [+0.0090],
  [_Mở rộng truy vấn_], [], [], [], [], [],
  [ES (BM25, mở rộng) − OS (BM25)], [−0.0463 \*], [[−0.0716; −0.0222]], [91/131], [0.003], [−0.0509 \*],
  [ED (Contriever, mở rộng) − OD (Contriever)], [+0.0078], [[−0.0139; +0.0286]], [128/96], [1.000], [+0.0124],
  [_QuDAR 4 danh sách_], [], [], [], [], [],
  [Equal (4 danh sách) − OS (BM25)], [+0.0173], [[+0.0004; +0.0338]], [127/93], [0.418], [+0.0129],
  [RRF (4 danh sách) − Equal (4 danh sách)], [−0.0144 \*], [[−0.0235; −0.0058]], [94/122], [0.021], [−0.0034],
  [QuDAR-confidence − Equal (4 danh sách)], [+0.0009], [[−0.0006; +0.0029]], [104/76], [1.000], [+0.0018],
  [QuDAR-llm − Equal (4 danh sách)], [+0.0078], [[+0.0013; +0.0146]], [117/82], [0.246], [+0.0058],
  [QuDAR-llm khử lệch − QuDAR-llm], [−0.0022], [[−0.0060; +0.0011]], [90/112], [1.000], [−0.0015],
  [_Trọng số học/cố định_], [], [], [], [], [],
  [Static-train − Equal (4 danh sách)], [+0.0104 \*], [[+0.0042; +0.0174]], [130/79], [0.026], [+0.0048],
  [QuDAR-llm − Static-train], [−0.0025], [[−0.0117; +0.0055]], [107/105], [1.000], [+0.0010],
  [Model A − Static-train], [−0.0014], [[−0.0116; +0.0084]], [106/109], [1.000], [−0.0026],
  [Model B − Static-train], [−0.0026], [[−0.0137; +0.0078]], [102/113], [1.000], [+0.0007],
)),
  caption: [Kiểm định cặp trên Cranfield: chênh lệch MAP (kèm khoảng tin cậy, số câu thắng/thua) và chênh lệch F1\@10; \* có ý nghĩa sau hiệu chỉnh Holm trên 15 so sánh],
) <tab:cran-sig>

Các nhận xét chính:

- *Trộn bốn danh sách có lợi.* Equal đạt MAP 0.319, hơn BM25 0.017. Khoảng tin cậy bootstrap vừa đủ loại số 0, nhưng sau hiệu chỉnh Holm thì chưa đủ bằng chứng. Mở rộng câu truy vấn có hại cho BM25 khi đứng một mình (ES kém OS 0.046 MAP, có ý nghĩa) nhưng vẫn có ích khi là thành phần phụ: trọng số cố định tốt nhất trên tập kiểm tra (Static UB, $alpha = 0.2$, $beta_1 = 0.3$, $beta_2 = 0.3$) vẫn dành 24% cho ES.
- *CombSUM tốt hơn RRF khi trộn bốn danh sách.* RRF kém Equal 0.014 MAP, có ý nghĩa (tốt hơn ở 94, kém hơn ở 122 câu). Recall\@10 của hai công thức gần như bằng nhau (0.412), tức RRF tìm được cùng số tài liệu đúng trong top-10 nhưng *xếp* chúng kém hơn (nDCG\@10 0.361 so với 0.369). RRF bỏ độ lớn của điểm, nên hạng 1 của ES, vốn hay bị trôi chủ đề, nặng ngang hạng 1 của OS.
- *Trọng số cố định tốt ngang trọng số thích ứng.* Static-train đạt MAP 0.329, cao nhất trong các phương pháp không dùng nhãn Cranfield, hơn Equal 0.010 (có ý nghĩa). QuDAR-confidence (0.319), QuDAR-llm (0.326), Model A (0.328) và Model B (0.326) đều không khác biệt có ý nghĩa so với Equal hoặc Static-train. Trọng số của Static-train được chọn trên FiQA và HotpotQA, chưa từng thấy Cranfield, nhưng chỉ kém trọng số cố định tốt nhất chọn bằng nhãn Cranfield (Static UB, 0.334) 0.005.
- *Dư địa lớn chưa khai thác được.* Query-wise UB đạt MAP 0.423, cao hơn Static-train 0.094. Nếu chọn được trọng số đúng cho từng câu, P\@10 sẽ tăng từ 0.251 lên 0.313. Các luật và mô hình hiện có không dự đoán được trọng số này.
- *P, R, F1 trên toàn bộ kết quả.* Các phương pháp trộn trả về khoảng 1.339/1.400 tài liệu, nên R\@all = 1.000 nhưng P\@all chỉ 0.005 (xấp xỉ 7,16 tài liệu liên quan chia cho 1.339) và F1\@all khoảng 0.011 với mọi phương pháp. Các độ đo \@all không phân biệt được chất lượng xếp hạng vì danh sách trả về gần như là cả corpus; MAP và các độ đo \@k mới phản ánh thứ hạng.
- *Đường P-R* (@fig:cran-pr) cho thấy các phương pháp trộn chủ yếu hơn BM25 ở mức recall trung bình và cao (0.5–1.0): ở recall 0.6, Static-train đạt precision 0.276 so với 0.244 của BM25. Contriever thấp hơn ở mọi mức.

== Kết quả trên bốn bộ BEIR <sec:beir>

=== Tái hiện so với bài báo

@tab:main so sánh Recall\@10 của đồ án với bài báo.

#figure(
  text(size: 9pt, table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    table.header([*Phương pháp*], [*FiQA*], [*SciDocs*], [*Climate-FEVER*], [*HotpotQA*]),
    [OS], [0.3178 / 0.3135], [0.1653 / 0.1655], [0.1733 / 0.1750], [0.5995 / 0.6039],
    [OD], [0.1492 / 0.1649], [0.0950 / 0.1112], [0.0999 / 0.1235], [0.3849 / 0.4011],
    [ES], [0.2047 / 0.2085], [0.1459 / 0.1497], [0.2576 / 0.2598], [0.4047 / 0.4151],
    [ED], [0.1261 / 0.1835], [0.1361 / 0.1487], [0.1234 / 0.1960], [0.4526 / 0.4838],
    [DAT], [0.2894 / 0.2842], [0.1624 / 0.1614], [0.1679 / 0.1699], [0.6009 / 0.5781],
    [Static UB], [0.3631 / 0.3715], [0.1925 / 0.1917], [0.2929 / 0.2972], [0.7041 / 0.7110],
    [QuDAR-simple (RRF)], [0.3145 / 0.3219], [0.1877 / 0.1893], [0.2422 / 0.2411], [0.6700 / 0.6741],
    [QuDAR-simple (Equal)], [0.3333 / 0.3402], [0.1901 / 0.1906], [0.2504 / 0.2464], [0.6828 / 0.6924],
    [QuDAR-confidence], [0.3354 / 0.3438], [0.1907 / 0.1920], [0.2507 / 0.2473], [0.6853 / 0.6962],
    [QuDAR-llm], [0.3281 / 0.3639], [0.1899 / 0.1920], [0.2567 / 0.2583], [0.6704 / 0.6883],
    [Query-wise UB], [0.4944 / 0.5011], [0.2749 / 0.2745], [0.3734 / 0.3859], [0.7708 / 0.7891],
  )),
  caption: [Recall\@10 trên tập test, dạng *đồ án / bài báo*],
) <tab:main>

Ba nhận xét:

- *Các phương pháp trộn và các cận trên khớp bài báo.* RRF, Equal, QuDAR-confidence, Static UB và Query-wise UB lệch bài báo trong khoảng ±3% (lớn nhất 3,2%) trên cả bốn bộ.
- *Độ lệch tập trung ở bộ truy xuất dense.* OD thấp hơn bài báo 4–19%, ED thấp hơn tới 31% (FiQA) và 37% (Climate-FEVER). Dù vậy, kết quả sau khi trộn vẫn khớp: trộn có trọng số tự giảm ảnh hưởng của danh sách yếu. Ví dụ trên Climate-FEVER, QuDAR-confidence đạt 0.2507 so với 0.2473 của bài báo trong khi ED chỉ đạt 0.1234 so với 0.1960.
- *QuDAR-llm lệch nhiều nhất trên FiQA* (0.3281 so với 0.3639). Nguyên nhân được phân tích ở @sec:llm-order.

Cận trên theo câu truy vấn cao hơn trọng số tĩnh tốt nhất 9–43% (Recall\@10), xác nhận động lực chính của bài báo: chọn trọng số riêng cho từng câu truy vấn có dư địa cải thiện lớn.



=== MAP, P, R, F1

@tab:beir-fiqa đến @tab:beir-hotpotqa đánh giá 16 phương pháp trên bốn bộ BEIR theo các độ đo bắt buộc, tính lại từ các danh sách đã lưu (`beir_map_prf.py`).

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 8,
  align: (left, center, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*], [*P\@all*], [*R\@all*], [*F1\@all*], [*|L|*]),
  [OS (BM25)], [0.206], [0.070], [0.318], [0.107], [0.002], [0.772], [0.004], [998],
  [OD (Contriever)], [0.094], [0.035], [0.149], [0.053], [0.002], [0.637], [0.003], [1.000],
  [ES (BM25, mở rộng)], [0.118], [0.043], [0.205], [0.067], [0.002], [0.720], [0.004], [1.000],
  [ED (Contriever, mở rộng)], [0.076], [0.030], [0.126], [0.045], [0.002], [0.632], [0.003], [1.000],
  table.hline(stroke: 0.4pt),
  [BM25 + Contriever, CombSUM], [0.192], [0.068], [0.304], [0.103], [0.001], [0.852], [0.002], [1.832],
  [BM25 + Contriever, RRF], [0.180], [0.065], [0.283], [0.099], [0.001], [0.852], [0.002], [1.832],
  table.hline(stroke: 0.4pt),
  [RRF (4 danh sách)], [0.194], [0.069], [0.315], [0.106], [0.001], [0.911], [0.002], [2.945],
  [Equal (4 danh sách)], [0.204], [0.073], [0.333], [0.111], [0.001], [0.911], [0.002], [2.945],
  [QuDAR-confidence], [0.205], [0.073], [0.335], [0.112], [0.001], [0.911], [0.002], [2.945],
  [QuDAR-llm], [0.209], [0.071], [0.328], [0.109], [0.001], [0.911], [0.002], [2.945],
  [QuDAR-llm khử lệch], [0.212], [0.073], [0.335], [0.111], [0.001], [0.911], [0.002], [2.945],
  table.hline(stroke: 0.4pt),
  [Static-train], [0.226], [0.079], [0.356], [0.120], [0.001], [0.911], [0.002], [2.945],
  [Model A], [0.231], [0.079], [0.352], [0.120], [0.001], [0.905], [0.002], [2.777],
  [Model B], [0.238], [0.077], [0.351], [0.118], [0.001], [0.896], [0.002], [2.562],
  table.hline(stroke: 0.4pt),
  [Static UB (oracle)], [0.235], [0.080], [0.360], [0.121], [0.001], [0.911], [0.002], [2.945],
  [Query-wise UB (oracle)], [0.359], [0.112], [0.494], [0.170], [0.001], [0.905], [0.002], [2.720],
)),
  caption: [MAP, P, R, F1 trên FiQA (648 câu truy vấn)],
) <tab:beir-fiqa>

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 8,
  align: (left, center, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*], [*P\@all*], [*R\@all*], [*F1\@all*], [*|L|*]),
  [OS (BM25)], [0.110], [0.082], [0.165], [0.109], [0.003], [0.575], [0.006], [996],
  [OD (Contriever)], [0.061], [0.047], [0.095], [0.063], [0.003], [0.546], [0.005], [1.000],
  [ES (BM25, mở rộng)], [0.092], [0.072], [0.146], [0.096], [0.003], [0.600], [0.006], [1.000],
  [ED (Contriever, mở rộng)], [0.088], [0.067], [0.136], [0.090], [0.003], [0.600], [0.006], [1.000],
  table.hline(stroke: 0.4pt),
  [BM25 + Contriever, CombSUM], [0.112], [0.083], [0.168], [0.111], [0.002], [0.673], [0.004], [1.746],
  [BM25 + Contriever, RRF], [0.108], [0.082], [0.167], [0.110], [0.002], [0.673], [0.004], [1.746],
  table.hline(stroke: 0.4pt),
  [RRF (4 danh sách)], [0.123], [0.092], [0.188], [0.124], [0.001], [0.772], [0.003], [2.700],
  [Equal (4 danh sách)], [0.128], [0.094], [0.190], [0.125], [0.001], [0.772], [0.003], [2.700],
  [QuDAR-confidence], [0.128], [0.094], [0.191], [0.126], [0.001], [0.772], [0.003], [2.700],
  [QuDAR-llm], [0.129], [0.094], [0.190], [0.125], [0.001], [0.772], [0.003], [2.700],
  [QuDAR-llm khử lệch], [0.129], [0.094], [0.190], [0.126], [0.001], [0.772], [0.003], [2.700],
  table.hline(stroke: 0.4pt),
  [Static-train], [0.129], [0.095], [0.192], [0.127], [0.001], [0.772], [0.003], [2.700],
  [Model A], [0.124], [0.091], [0.185], [0.122], [0.002], [0.755], [0.003], [2.477],
  [Model B], [0.124], [0.092], [0.186], [0.123], [0.002], [0.738], [0.003], [2.275],
  table.hline(stroke: 0.4pt),
  [Static UB (oracle)], [0.130], [0.095], [0.192], [0.127], [0.001], [0.772], [0.003], [2.700],
  [Query-wise UB (oracle)], [0.190], [0.136], [0.275], [0.182], [0.002], [0.757], [0.003], [2.424],
)),
  caption: [MAP, P, R, F1 trên SciDocs (1.000 câu truy vấn)],
) <tab:beir-scidocs>

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 8,
  align: (left, center, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*], [*P\@all*], [*R\@all*], [*F1\@all*], [*|L|*]),
  [OS (BM25)], [0.104], [0.043], [0.173], [0.066], [0.002], [0.578], [0.003], [1.000],
  [OD (Contriever)], [0.050], [0.023], [0.100], [0.036], [0.001], [0.460], [0.003], [1.000],
  [ES (BM25, mở rộng)], [0.154], [0.066], [0.258], [0.102], [0.002], [0.680], [0.004], [1.000],
  [ED (Contriever, mở rộng)], [0.072], [0.031], [0.123], [0.048], [0.001], [0.424], [0.002], [1.000],
  table.hline(stroke: 0.4pt),
  [BM25 + Contriever, CombSUM], [0.118], [0.046], [0.185], [0.071], [0.001], [0.671], [0.002], [1.898],
  [BM25 + Contriever, RRF], [0.116], [0.047], [0.187], [0.072], [0.001], [0.671], [0.002], [1.898],
  table.hline(stroke: 0.4pt),
  [RRF (4 danh sách)], [0.148], [0.061], [0.242], [0.095], [0.001], [0.809], [0.002], [3.306],
  [Equal (4 danh sách)], [0.157], [0.064], [0.250], [0.098], [0.001], [0.809], [0.002], [3.306],
  [QuDAR-confidence], [0.156], [0.064], [0.251], [0.098], [0.001], [0.809], [0.002], [3.306],
  [QuDAR-llm], [0.159], [0.065], [0.257], [0.101], [0.001], [0.809], [0.002], [3.306],
  [QuDAR-llm khử lệch], [0.158], [0.066], [0.257], [0.101], [0.001], [0.809], [0.002], [3.306],
  table.hline(stroke: 0.4pt),
  [Static-train], [0.154], [0.063], [0.247], [0.097], [0.001], [0.809], [0.002], [3.306],
  [Model A], [0.144], [0.056], [0.221], [0.086], [0.001], [0.789], [0.002], [3.075],
  [Model B], [0.144], [0.058], [0.231], [0.090], [0.001], [0.790], [0.002], [2.906],
  table.hline(stroke: 0.4pt),
  [Static UB (oracle)], [0.179], [0.074], [0.291], [0.114], [0.001], [0.799], [0.002], [2.636],
  [Query-wise UB (oracle)], [0.266], [0.099], [0.373], [0.152], [0.001], [0.800], [0.002], [3.003],
)),
  caption: [MAP, P, R, F1 trên Climate-FEVER (1.535 câu truy vấn)],
) <tab:beir-cf>

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 8,
  align: (left, center, center, center, center, center, center, center, center),
  table.header([*Phương pháp*], [*MAP*], [*P\@10*], [*R\@10*], [*F1\@10*], [*P\@all*], [*R\@all*], [*F1\@all*], [*|L|*]),
  [OS (BM25)], [0.487], [0.120], [0.599], [0.200], [0.002], [0.861], [0.003], [1.000],
  [OD (Contriever)], [0.269], [0.077], [0.385], [0.128], [0.002], [0.757], [0.003], [1.000],
  [ES (BM25, mở rộng)], [0.292], [0.081], [0.405], [0.135], [0.001], [0.719], [0.003], [1.000],
  [ED (Contriever, mở rộng)], [0.346], [0.090], [0.453], [0.151], [0.002], [0.727], [0.003], [1.000],
  table.hline(stroke: 0.4pt),
  [BM25 + Contriever, CombSUM], [0.494], [0.122], [0.610], [0.203], [0.001], [0.887], [0.002], [1.911],
  [BM25 + Contriever, RRF], [0.479], [0.124], [0.619], [0.206], [0.001], [0.887], [0.002], [1.911],
  table.hline(stroke: 0.4pt),
  [RRF (4 danh sách)], [0.524], [0.134], [0.670], [0.223], [0.001], [0.931], [0.001], [3.479],
  [Equal (4 danh sách)], [0.551], [0.137], [0.683], [0.228], [0.001], [0.931], [0.001], [3.479],
  [QuDAR-confidence], [0.556], [0.137], [0.685], [0.228], [0.001], [0.931], [0.001], [3.479],
  [QuDAR-llm], [0.558], [0.134], [0.670], [0.224], [0.001], [0.931], [0.001], [3.479],
  [QuDAR-llm khử lệch], [0.559], [0.134], [0.671], [0.224], [0.001], [0.931], [0.001], [3.479],
  table.hline(stroke: 0.4pt),
  [Static-train], [0.580], [0.141], [0.704], [0.235], [0.001], [0.931], [0.001], [3.479],
  [Model A], [0.579], [0.139], [0.696], [0.232], [0.001], [0.926], [0.001], [3.183],
  [Model B], [0.586], [0.140], [0.699], [0.233], [0.001], [0.925], [0.001], [3.094],
  table.hline(stroke: 0.4pt),
  [Static UB (oracle)], [0.582], [0.141], [0.704], [0.235], [0.001], [0.931], [0.001], [3.479],
  [Query-wise UB (oracle)], [0.696], [0.154], [0.771], [0.257], [0.001], [0.930], [0.001], [3.319],
)),
  caption: [MAP, P, R, F1 trên HotpotQA (7.405 câu truy vấn)],
) <tab:beir-hotpotqa>

- *FiQA.* BM25 đạt MAP 0.206, gần bằng Equal (0.204) và QuDAR-llm (0.209). Static-train (0.226) và các mô hình học (Model B 0.238) rõ ràng tốt hơn: Static-train hơn Equal 0.022 và hơn QuDAR-llm 0.017, đều có ý nghĩa; Model B hơn Static-train 0.012 nhưng không có ý nghĩa. FiQA chỉ có trung bình 2,63 tài liệu liên quan mỗi câu truy vấn, nên P\@10 tối đa thực tế rất thấp (0.079 với Static-train).
- *SciDocs.* Equal hơn BM25 0.018 (có ý nghĩa), nhưng mọi cách chọn trọng số sau đó gần như bằng nhau (0.128–0.129). Model A/B kém Static-train 0.005, có ý nghĩa: đây là bộ zero-shot.
- *Climate-FEVER.* Mở rộng câu truy vấn giúp BM25 rất mạnh (ES 0.154 so với OS 0.104): các câu phát biểu ngắn về khí hậu được LLM bổ sung kiến thức nền gần với cách viết của Wikipedia. QuDAR-llm (0.159) là phương pháp không dùng nhãn tốt nhất nhưng không hơn Static-train có ý nghĩa; Model A/B kém Static-train 0.010, có ý nghĩa.
- *HotpotQA.* Trộn có lợi lớn nhất: Equal hơn BM25 0.064. Static-train (0.580) hơn QuDAR-llm 0.022; Model B (0.586) hơn Static-train 0.006, đều có ý nghĩa nhờ 7.405 câu truy vấn. Static-train gần như chạm Static UB (0.582).
- *\@all.* Danh sách trộn dài khoảng 2.300–3.500 tài liệu, nên P\@all chỉ 0.0005–0.002 trên mọi bộ; R\@all của các phương pháp trộn (0.74–0.93) cao hơn BM25 (0.58–0.86) vì hợp của bốn danh sách bao được nhiều tài liệu liên quan hơn.

=== Tổng hợp kiểm định trên năm bộ dữ liệu

@tab:sig-all gom chênh lệch MAP của 15 phép so sánh trên cả năm bộ dữ liệu. Đây là bằng chứng chính cho nội dung trọng tâm.

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) + (1fr,) * 5,
  align: (left, center, center, center, center, center),
  table.header([*A − B*], [*Cranfield*], [*FiQA*], [*SciDocs*], [*Climate-FEVER*], [*HotpotQA*]),
  [_Hai mô hình_], [], [], [], [], [],
  [OD (Contriever) − OS (BM25)], [−0.105 \*], [−0.112 \*], [−0.049 \*], [−0.054 \*], [−0.218 \*],
  [_Hai công thức trên 2 mô hình_], [], [], [], [], [],
  [BM25 + Contriever, CombSUM − OS (BM25)], [−0.001], [−0.014], [+0.002], [+0.015 \*], [+0.008 \*],
  [BM25 + Contriever, RRF − OS (BM25)], [−0.005], [−0.026 \*], [−0.002], [+0.013 \*], [−0.008 \*],
  [BM25 + Contriever, CombSUM − BM25 + Contriever, RRF], [+0.004], [+0.012 \*], [+0.004 \*], [+0.002], [+0.015 \*],
  [_Mở rộng truy vấn_], [], [], [], [], [],
  [ES (BM25, mở rộng) − OS (BM25)], [−0.046 \*], [−0.087 \*], [−0.018 \*], [+0.051 \*], [−0.195 \*],
  [ED (Contriever, mở rộng) − OD (Contriever)], [+0.008], [−0.018], [+0.028 \*], [+0.022 \*], [+0.077 \*],
  [_QuDAR 4 danh sách_], [], [], [], [], [],
  [Equal (4 danh sách) − OS (BM25)], [+0.017], [−0.002], [+0.018 \*], [+0.053 \*], [+0.064 \*],
  [RRF (4 danh sách) − Equal (4 danh sách)], [−0.014 \*], [−0.010 \*], [−0.005 \*], [−0.009 \*], [−0.027 \*],
  [QuDAR-confidence − Equal (4 danh sách)], [+0.001], [+0.001], [+0.000], [−0.001], [+0.005 \*],
  [QuDAR-llm − Equal (4 danh sách)], [+0.008], [+0.005], [+0.001], [+0.002], [+0.007 \*],
  [QuDAR-llm khử lệch − QuDAR-llm], [−0.002], [+0.003], [+0.000], [−0.001], [+0.002 \*],
  [_Trọng số học/cố định_], [], [], [], [], [],
  [Static-train − Equal (4 danh sách)], [+0.010 \*], [+0.022 \*], [+0.001], [−0.003], [+0.029 \*],
  [QuDAR-llm − Static-train], [−0.003], [−0.017 \*], [−0.000], [+0.005], [−0.022 \*],
  [Model A − Static-train], [−0.001], [+0.005], [−0.004 \*], [−0.010 \*], [−0.001],
  [Model B − Static-train], [−0.003], [+0.012], [−0.005 \*], [−0.010 \*], [+0.006 \*],
)),
  caption: [Chênh lệch MAP (A − B) của 15 phép so sánh trên năm bộ dữ liệu; \* có ý nghĩa sau hiệu chỉnh Holm],
) <tab:sig-all>

+ *Hai mô hình.* Contriever (không giám sát) kém BM25 có ý nghĩa ở *cả năm* bộ, từ 0.049 (SciDocs) đến 0.218 (HotpotQA).
+ *Hai công thức.* CombSUM không kém RRF ở bộ nào. Trên hai mô hình, CombSUM hơn RRF có ý nghĩa ở 3/5 bộ; trên bốn danh sách, RRF kém Equal có ý nghĩa ở *cả năm* bộ (0.005–0.027). Giữ độ lớn của điểm có lợi hơn chỉ dùng thứ hạng, một kết luận nhất quán trên mọi miền dữ liệu.
+ *Trộn hai mô hình 50/50* không ổn định: có lợi ở Climate-FEVER và HotpotQA, có hại ở FiQA (RRF), không khác biệt ở Cranfield và SciDocs. Trọng số ngang hàng không hợp với mọi corpus.
+ *Mở rộng câu truy vấn* hại BM25 ở 4/5 bộ nhưng giúp mạnh ở Climate-FEVER; giúp Contriever có ý nghĩa ở 3/5 bộ.
+ *Luật thích ứng của QuDAR.* QuDAR-confidence và QuDAR-llm chỉ hơn Equal có ý nghĩa ở HotpotQA, và mức hơn nhỏ (0.005 và 0.007).
+ *Static-train* hơn Equal có ý nghĩa ở FiQA, HotpotQA (cùng miền với tập train) và Cranfield, và không kém có ý nghĩa ở hai bộ còn lại. QuDAR-llm kém Static-train có ý nghĩa ở FiQA và HotpotQA, không hơn có ý nghĩa ở bộ nào.
+ *Học trọng số theo câu truy vấn* chỉ hơn Static-train có ý nghĩa ở HotpotQA (Model B, +0.006), và kém có ý nghĩa ở hai bộ zero-shot SciDocs và Climate-FEVER.

== Những điểm mã nguồn khác bài báo

=== BM25 <sec:bm25>

Mã nguồn gốc dùng `rank_bm25` với tách từ bằng `split()`, không bỏ stopword và không bỏ dấu câu, nên `"cheque?"` và `"cheque"` thành hai từ khác nhau. @tab:bm25 cho thấy cấu hình này thấp hơn bài báo khoảng 30%, còn bm25s mặc định khớp gần như tuyệt đối (trùng P\@1 trên FiQA và nDCG\@10 trên SciDocs). Repo của tác giả cũng khai báo thư viện PyStemmer, vốn là stemmer mà bm25s khuyên dùng; nhiều khả năng thí nghiệm của bài báo đã chạy bằng bm25s.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, center, center),
    table.header([*Cấu hình*], [*FiQA*], [*SciDocs*]),
    [`rank_bm25` (mã nguồn gốc)], [0.2156 / 0.1678 / 0.1481], [0.1412 / 0.1390 / 0.1750],
    [bm25s Lucene + stopword (đồ án dùng)], [*0.3178 / 0.2514 / 0.2299*], [*0.1653 / 0.1578 / 0.1830*],
    [bm25s Lucene, không stopword], [0.3173 / 0.2517 / 0.2315], [0.1637 / 0.1561 / 0.1780],
    [Bài báo], [0.3135 / 0.2500 / 0.2299], [0.1655 / 0.1578 / 0.1810],
  ),
  caption: [BM25 với câu truy vấn gốc (OS), dạng Recall\@10 / nDCG\@10 / P\@1],
) <tab:bm25>

=== Tiền tố của Contriever

Bộ mã hóa của tác giả thêm `query: ` và `passage: `, vốn là quy ước của mô hình E5 chứ không phải của Contriever. Trên FiQA, bỏ tiền tố cho OD đạt 0.1525 / 0.1241 / 0.1235 so với 0.1492 / 0.1188 / 0.1096 khi có tiền tố và 0.1649 / 0.1299 / 0.1173 của bài báo. Không cấu hình nào khớp hẳn bài báo, nên đồ án giữ cách của tác giả (hai corpus lớn đã được encode theo cách này).

=== Cách encode câu truy vấn mở rộng cho dense

ED trên FiQA thấp hơn bài báo 31% trong khi ES (cùng nội dung, qua BM25) chỉ lệch 2%. Đồ án thử bốn cách encode (@tab:ed).

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, center, center),
    table.header([*Cách encode*], [*FiQA*], [*SciDocs*]),
    [A: `passage: ` + mở rộng (mã nguồn gốc)], [0.1261 / 0.0939 / 0.0741], [0.1361 / 0.1283 / 0.1460],
    [B: `query: ` + mở rộng], [0.1753 / 0.1198 / 0.0772], [0.1496 / 0.1428 / 0.1710],
    [C: `passage: ` + câu hỏi + mở rộng], [0.1512 / 0.1180 / 0.1049], [0.1403 / 0.1333 / 0.1540],
    [D: `query: ` + câu hỏi + mở rộng], [0.2036 / 0.1532 / 0.1281], [0.1573 / 0.1469 / 0.1640],
    [Bài báo], [0.1835 / 0.1363 / 0.1049], [0.1487 / 0.1390 / 0.1570],
  ),
  caption: [Bốn cách encode câu truy vấn mở rộng cho ED, dạng Recall\@10 / nDCG\@10 / P\@1],
) <tab:ed>

Vì OD của đồ án vốn chỉ bằng khoảng 0,90 lần bài báo ở FiQA và 0,85 lần ở SciDocs, cách encode đúng phải cho ED với cùng tỷ lệ. Không cách nào nhất quán trên cả hai bộ, nên đồ án giữ cách A. Ở HotpotQA, ED chỉ lệch 6%, tương đương OD, nên khoảng hụt lớn ở FiQA và Climate-FEVER nhiều khả năng đến từ nội dung câu truy vấn mở rộng (dense nhạy với văn phong hơn BM25) chứ không phải từ cách encode.

=== QuDAR-llm: thứ tự đoạn văn và prompt <sec:llm-order>

Phụ lục D của bài báo mô tả bốn đoạn văn top-1 được *xáo trộn ngẫu nhiên* rồi chấm bằng Prompt 1 (thang điểm đầy đủ, trả về mảng JSON). Mã nguồn lại luôn đưa theo *thứ tự cố định* ES, OS, ED, OD với một prompt rút gọn. Đồ án chạy theo bài báo (xáo trộn với seed là mã câu truy vấn) cho kết quả chính, rồi làm ablation 2×2 (prompt × thứ tự) trên cả bốn bộ (@tab:ablation; HotpotQA dùng 1.500 câu truy vấn đầu).

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    table.header([*Bộ dữ liệu*], [*Prompt bài báo, xáo trộn*], [*Prompt bài báo, cố định*], [*Prompt mã nguồn, xáo trộn*], [*Prompt mã nguồn, cố định*]),
    [FiQA], [0.3281], [0.3423], [0.3386], [*0.3522*],
    [SciDocs], [0.1899], [0.1906], [*0.1920*], [0.1889],
    [Climate-FEVER], [0.2567], [0.2552], [*0.2609*], [0.2591],
    [HotpotQA], [0.6737], [0.6823], [*0.6927*], [0.6883],
  ),
  caption: [Ablation QuDAR-llm (Recall\@10)],
) <tab:ablation>

- Thứ tự cố định có lợi có ý nghĩa thống kê ở FiQA (cả hai prompt) và HotpotQA (prompt bài báo), không có ý nghĩa ở Climate-FEVER, và kém hơn ở SciDocs (prompt mã nguồn). Hiệu ứng phụ thuộc bộ dữ liệu.
- Prompt của mã nguồn tốt hơn prompt bài báo có ý nghĩa ở 5/8 ô theo nDCG\@10. Cách diễn đạt prompt ảnh hưởng nhất quán hơn thứ tự đoạn văn.
- Trên FiQA, cấu hình theo mã nguồn (0.3522) gần bài báo (0.3639) nhất, gợi ý bài báo có thể đã chạy theo mã nguồn công bố.

=== Thiên lệch vị trí của LLM chấm điểm <sec:position-bias>

Khi xáo trộn, mỗi danh sách xuất hiện đều ở mọi vị trí, nên có thể đo điểm trung bình gpt-4o-mini cho theo vị trí đoạn văn trong prompt (@tab:position).

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    table.header([*Run*], [*Vị trí 1*], [*Vị trí 2*], [*Vị trí 3*], [*Vị trí 4*]),
    [FiQA test], [3.52], [3.09], [2.74], [2.10],
    [SciDocs test], [3.98], [3.68], [3.20], [2.49],
    [Climate-FEVER test], [2.87], [2.65], [2.51], [2.07],
    [HotpotQA test], [3.12], [2.56], [2.48], [2.27],
  ),
  caption: [Điểm trung bình gpt-4o-mini cho theo vị trí đoạn văn (thang 0–5)],
) <tab:position>

Đoạn văn đứng đầu được chấm cao hơn đoạn đứng cuối 0,8–1,5 điểm, ở cả 6 run (4 tập test và 2 tập train). Thiên lệch vị trí khi dùng LLM làm giám khảo đã được ghi nhận trong các nghiên cứu trước @zheng2023judging; ở đây nó ảnh hưởng trực tiếp tới trọng số trộn. Khi xáo trộn, thiên lệch này thành nhiễu trong trọng số. Khi cố định, hai đoạn BM25 luôn đứng đầu và OD luôn đứng cuối; ở FiQA, BM25 lại là tín hiệu mạnh nhất nên thứ tự cố định vô tình có lợi. Đây là lời giải thích hợp lý nhất cho kết quả QuDAR-llm cao trên FiQA của bài báo.

#figure(
  image("../assets/figures/fig6_position_bias.png", width: 90%),
  caption: [Thiên lệch vị trí của gpt-4o-mini trên các run],
) <fig:position>

=== DAT

Repo của tác giả không có DAT. Đồ án dựng lại prompt theo mô tả trong bài DAT @hsu2025dat. Kết quả khớp bài báo trong khoảng ±4% (@tab:main).



== Phân tích trọng số tối ưu

@fig:static và @fig:ub tái hiện Figure 2–4b của bài báo: chỉ số khi quét trọng số tĩnh theo từng trục, và khoảng cách giữa trọng số tĩnh với cận trên theo câu truy vấn.

#figure(
  image("../assets/figures/fig2_3_static_sweeps.png", width: 100%),
  caption: [Recall\@10 khi quét trọng số tĩnh (tái hiện Figure 2–3)],
) <fig:static>

#figure(
  image("../assets/figures/fig4b_upper_bounds.png", width: 90%),
  caption: [Static UB so với Query-wise UB (tái hiện Figure 4b)],
) <fig:ub>

@fig:opthist và @fig:heatmap cho thấy trọng số tối ưu phân tán rộng giữa các câu truy vấn. Vì Recall\@10 và nDCG\@10 chỉ nhận ít giá trị rời rạc, nhiều trọng số cho cùng một điểm; nếu ép chọn một giá trị (ví dụ gần 0.5) sẽ tạo đỉnh giả trên biểu đồ. Đồ án chia đều phần đếm của mỗi câu truy vấn cho mọi trọng số tối ưu, và bỏ các câu mà mọi trọng số cho cùng điểm.

#figure(
  image("../assets/figures/fig4a_optimal_hist.png", width: 90%),
  caption: [Phân bố trọng số tối ưu theo câu truy vấn (tái hiện Figure 4a)],
) <fig:opthist>

#figure(
  image("../assets/figures/fig5_optimal_heatmap.png", width: 90%),
  caption: [Heatmap trọng số tối ưu (tái hiện Figure 5)],
) <fig:heatmap>


== Diễn giải các trường hợp tốt và xấu <sec:cases>

Phần này xét từng câu truy vấn để hiểu *vì sao* một phương pháp đúng hay sai. Trên FiQA, ngữ liệu chính của đề tài, Static-train tốt hơn BM25 (AP) ở 370 câu truy vấn, kém hơn ở 221, bằng ở 57; QuDAR-llm tốt hơn Equal ở 250 câu và kém hơn ở 290. Trên Cranfield, Static-train tốt hơn BM25 ở 141 câu, kém hơn ở 77. Các trường hợp dưới đây được chọn theo mức tăng hoặc giảm AP lớn nhất giữa các phương pháp, và theo các kiểu lỗi đại diện.

=== Trên FiQA <sec:cases-fiqa>

@tab:fiqa-cases cho hạng của tài liệu liên quan trong từng danh sách và từng phương pháp, và @tab:fiqa-cases-ap cho AP của câu truy vấn.

#figure(
  text(size: 8.5pt, table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left) + (center,) * 8,
    table.header([*Câu*], [*Tài liệu*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
    [9824], [D574777], [11], [4], [49], [12], [1], [1], [1], [1],
    [1819], [D250285], [–], [1], [474], [4], [1], [1], [5], [1],
    [1230], [D191649], [423], [–], [1], [42], [23], [1], [42], [6],
    [3357], [D209974], [1], [–], [54], [196], [7], [6], [4], [5],
    [2891], [D31117], [1], [4], [–], [–], [3], [2], [1], [1],
    [34], [D599545], [–], [544], [–], [825], [1.340], [1.216], [1.515], [1.535],
  )),
  caption: [Hạng của tài liệu liên quan trong các trường hợp FiQA ("–": không có trong top-1000 của danh sách)],
) <tab:fiqa-cases>

#figure(
  text(size: 8.5pt, table(
    columns: (auto,) + (1fr,) * 8,
    align: (left,) + (center,) * 8,
    table.header([*Câu*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
    [9824], [0.091], [0.250], [0.020], [0.083], [*1.000*], [*1.000*], [*1.000*], [*1.000*],
    [1819], [0.000], [0.172], [0.001], [0.052], [0.174], [0.173], [0.038], [0.170],
    [1230], [0.002], [0.000], [*1.000*], [0.024], [0.043], [*1.000*], [0.024], [0.167],
    [3357], [*1.000*], [0.000], [0.018], [0.005], [0.143], [0.167], [0.250], [0.200],
    [2891], [*1.000*], [0.250], [0.000], [0.000], [0.333], [0.500], [*1.000*], [*1.000*],
    [34], [0.000], [0.002], [0.000], [0.001], [0.001], [0.001], [0.001], [0.001],
  )),
  caption: [AP của các trường hợp FiQA],
) <tab:fiqa-cases-ap>

*Tốt – trộn nhờ đồng thuận (câu 9824).* _"Where can end-of-day data be downloaded for corporate bonds?"_ Không danh sách nào xếp tài liệu liên quan lên đầu (hạng 11, 4, 49, 12), nhưng nó nằm khá cao ở cả bốn danh sách, trong khi các tài liệu đứng đầu mỗi danh sách lại khác nhau. Khi cộng điểm, tài liệu được nhiều danh sách cùng ủng hộ vượt lên hạng 1 với mọi công thức trộn: AP tăng từ 0.091 (BM25) lên 1.000. Đây đúng là cơ chế đã thấy ở ví dụ Cranfield (@sec:qudar-example).

*Tốt – mô hình dày cứu lỗi lệch từ vựng (câu 1819).* _"Found an old un-cashed paycheck. How long is it good for? What to do if it's expired?"_ Các tài liệu liên quan dùng những từ như "check", "cheque", "stale check", "escheatment" thay vì "paycheck"; BM25 chỉ trả về một trong sáu tài liệu (ở hạng 896), không tìm thấy tài liệu 250285 (_"The typical rule in the US is 180 days..."_) trong top-1000 và xếp đầu một đoạn về trò chơi Monopoly. Contriever xếp nó hạng 1. gpt-4o-mini chấm top-1 của OD 5 điểm và của OS 0 điểm, nên QuDAR-llm dồn 55% trọng số cho OD và giữ tài liệu ở hạng 1. Static-train vẫn dành 42% cho OS, nên tài liệu tụt xuống hạng 5 (AP 0.038 so với 0.173): một trường hợp trọng số thích ứng thắng trọng số cố định.

*Tốt – chọn đúng câu mở rộng (câu 1230).* _"How does Walmart account their expired food"_. Tài liệu liên quan nói chung về cách một doanh nghiệp hạch toán hàng hỏng ("items that are wasted... unsellable", "spoiled food items") và không nêu tên Walmart. Câu mở rộng của LLaMA ("inventory management system... perishable items") dùng đúng vốn từ đó, nên ES xếp tài liệu hạng 1 trong khi BM25 xếp hạng 423. gpt-4o-mini chấm top-1 của ES 5 điểm, ba danh sách còn lại 0–1 điểm, nên QuDAR-llm dành 61% trọng số cho ES và đạt AP 1.000; Equal và Static-train chỉ đạt 0.043 và 0.024.

*Xấu – trộn làm hỏng một kết quả đúng của BM25 (câu 3357).* _"Why big clients want the contractor to be incorporated before giving them work"_. BM25 xếp tài liệu liên quan (về rủi ro bị coi là nhân viên và phải đóng thuế) ở hạng 1, nhưng Contriever không có nó trong top-1000, còn ES và ED xếp nó hạng 54 và 196. Mọi công thức trộn đều kéo các tài liệu "gần chủ đề" của danh sách dày lên trên, và tài liệu đúng tụt xuống hạng 4–7 (AP 1.000 → 0.143–0.250). gpt-4o-mini còn chấm top-1 của ED 5 điểm dù tài liệu đó không liên quan, nên QuDAR-llm dồn 46% trọng số cho ED.

*Xấu – câu mở rộng trôi chủ đề (câu 2891).* _"May I claim money earned but not received in 2012"_. Câu hỏi về thuế (khai thu nhập chưa nhận), nhưng LLaMA viết về "unclaimed income... unclaimed assets from previous employment"; ES và ED không còn tài liệu liên quan trong top-1000 (AP 0). Static-train và Model B, vốn giữ trọng số lớn cho OS, giữ được hạng 1; Equal và QuDAR-llm tụt xuống hạng 3 và 2.

*Thất bại với mọi phương pháp (câu 34).* _"401k Transfer After Business Closure"_ chỉ có một tài liệu liên quan (_"You should probably consult an attorney. However, if the owner was a corporation/LLC and it has been officially dissolved..."_), không chứa "401k" hay "transfer"; tài liệu này nằm ngoài top-500 của mọi danh sách. FiQA có trung bình 2,63 tài liệu liên quan mỗi câu, và 199/648 câu truy vấn có AP dưới 0.05 với mọi phương pháp. Nhãn thưa như vậy khiến nhiều câu "thất bại" có thể chỉ là câu trả lời đúng khác chưa được gán nhãn; điều này không kiểm chứng được nếu không gán nhãn lại.

=== Trên Cranfield <sec:cases-cran>

*Tốt – câu 17* đã phân tích ở @sec:bm25-theory và @sec:qudar-example: BM25 bị tài liệu dài khớp nhiều term chung chung đánh lừa, còn ba danh sách kia đồng thuận đưa tài liệu đúng lên hạng 1 (AP 0.081 → khoảng 0.52).

*Lệch từ vựng – câu 153* _"how should the navier-stokes difference equations be solved"_. Tài liệu liên quan 1083 không chung term nào với câu truy vấn (giới hạn của stemming, @sec:terms): BM25 không trả về nó, Contriever xếp hạng 11. Nhưng trộn chưa cứu được vì các danh sách khác xếp nó thấp: sau khi trộn, nó ở hạng 28–47 (Model B: hạng 12). Đáng chú ý là mọi phương pháp đều xếp đầu tài liệu 1063 _"on obtaining solutions to the navier stokes equations with high speed digital computers"_, tài liệu được chuyên gia đánh giá −1 (không liên quan).

#figure(
  grid(columns: 1fr, row-gutter: 6pt, text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([**], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*RRF*], [*llm*], [*Static-tr.*], [*Model B*]),
  [AP], [0.3146], [0.1738], [0.0790], [0.1146], [0.2758], [0.2657], [0.3071], [0.2884], [0.2240],
)), text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([*Tài liệu*], [*Mức*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
  [D1078], [3], [19], [8], [41], [313], [21], [10], [16], [8],
  [D1083], [3], [–], [11], [159], [34], [31], [44], [47], [12],
  [D1084], [3], [268], [40], [280], [139], [75], [77], [84], [31],
  [D1085], [3], [2], [13], [19], [2], [2], [2], [2], [6],
  [D1080], [4], [95], [80], [454], [118], [100], [121], [76], [90],
  [D1081], [4], [4], [6], [26], [102], [7], [4], [6], [5],
  [D1082], [4], [3], [363], [6], [30], [4], [6], [4], [69],
  [D1063], [-1], [1], [1], [1], [9], [1], [1], [1], [1],
))),
  caption: [Câu truy vấn 153 của Cranfield: AP và hạng của các tài liệu đã được đánh giá (mức 1–4: liên quan; −1: không liên quan)],
) <tab:case-153>

*Xấu – câu mở rộng trôi chủ đề và LLM chấm sai (câu 119)*: _"what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure"_. BM25 xếp tài liệu liên quan duy nhất (D926, về postbuckling của vỏ trụ dưới áp suất thủy tĩnh) ở hạng 1, AP 1.000. Câu mở rộng nhấn vào "manufacturing processes or material imperfections", kéo ES về các tài liệu oằn khác, như D928 về oằn trụ mỏng dưới tải dọc trục (ES: AP 0.077). gpt-4o-mini lại chấm top-1 của ES 5 điểm và của OS chỉ 2 điểm, nên QuDAR-llm dồn 38,5% trọng số cho ES; tài liệu đúng tụt xuống hạng 3. Static-train giữ được hạng 1. Thêm nữa, tài liệu 897 _"some results on buckling and postbuckling of cylindrical shells"_ bị đánh giá −1 nhưng được hầu hết các phương pháp trộn xếp hạng 1–2.

#figure(
  grid(columns: 1fr, row-gutter: 6pt, text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([**], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*RRF*], [*llm*], [*Static-tr.*], [*Model B*]),
  [AP], [1.0000], [0.0233], [0.0769], [0.3333], [0.5000], [0.2500], [0.3333], [1.0000], [0.5000],
)), text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([*Tài liệu*], [*Mức*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
  [D926], [4], [1], [43], [13], [3], [2], [3], [1], [2],
  [D897], [-1], [4], [5], [6], [7], [1], [1], [2], [5],
))),
  caption: [Câu truy vấn 119 của Cranfield],
) <tab:case-119>

*Xấu – trộn làm loãng kết quả tốt của BM25 (câu 36)*: _"has anyone investigated relaxation effects on gaseous heat transfer to a suddenly heated wall"_. BM25 xếp D168 (mức 3) ở hạng 1, còn D169 (mức 2, _"on the sudden contact between a hot gas and a cold solid"_) ở hạng 97; ES và ED lại tìm được D169 ở hạng 2. Trộn đưa D169 lên nhưng đẩy D168 xuống hạng 4–6, và tổng thể AP giảm từ 0.510 (BM25) xuống 0.202 (Static-train). Model B (AP 0.520) giữ được D168 ở hạng 1 vì dự đoán trọng số nghiêng về OS. Một trường hợp cho thấy lợi ích của chọn trọng số theo câu truy vấn khi dự đoán đúng.

#figure(
  grid(columns: 1fr, row-gutter: 6pt, text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([**], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*RRF*], [*llm*], [*Static-tr.*], [*Model B*]),
  [AP], [0.5103], [0.1145], [0.2976], [0.2530], [0.2917], [0.2262], [0.2500], [0.2019], [0.5200],
)), text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([*Tài liệu*], [*Mức*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
  [D169], [2], [97], [69], [2], [2], [4], [8], [13], [50],
  [D168], [3], [1], [5], [21], [329], [6], [4], [4], [1],
  [D518], [-1], [11], [32], [9], [153], [13], [7], [12], [7],
))),
  caption: [Câu truy vấn 36 của Cranfield],
) <tab:case-36>

*Thất bại do bản chất của đánh giá liên quan (câu 13)*: _"what is the basic mechanism of the transonic aileron buzz"_. Mọi phương pháp đều xếp đầu tài liệu 496 _"a theory of transonic aileron buzz, neglecting viscous effects"_, nhưng chính tài liệu này bị chuyên gia đánh giá −1. Bốn tài liệu liên quan nói về tương tác giữa sóng xung kích và lớp biên (_"some instabilities arising from the interaction between shock waves and boundary layer"_) và không chứa "aileron" hay "buzz": theo người đặt câu hỏi, cơ chế của hiện tượng nằm ở hiệu ứng nhớt mà tài liệu 496 bỏ qua. Khớp từ hay khớp nghĩa đều không suy luận được điều này. Cranfield có 10 câu truy vấn mà mọi phương pháp đều có AP dưới 0.05.

#figure(
  grid(columns: 1fr, row-gutter: 6pt, text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([**], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*RRF*], [*llm*], [*Static-tr.*], [*Model B*]),
  [AP], [0.0000], [0.0081], [0.0417], [0.0478], [0.0282], [0.0330], [0.0227], [0.0217], [0.0104],
)), text(size: 8pt, table(
  columns: (auto,) * 10,
  align: (left, center, center, center, center, center, center, center, center, center),
  table.header([*Tài liệu*], [*Mức*], [*OS*], [*OD*], [*ES*], [*ED*], [*Equal*], [*llm*], [*Static-tr.*], [*Model B*]),
  [D265], [2], [–], [70], [20], [21], [24], [26], [35], [165],
  [D64], [2], [–], [564], [172], [34], [153], [262], [169], [283],
  [D311], [4], [–], [296], [25], [59], [55], [69], [76], [169],
  [D65], [4], [–], [657], [205], [118], [265], [333], [282], [306],
  [D496], [-1], [1], [1], [1], [2], [1], [1], [1], [1],
))),
  caption: [Câu truy vấn 13 của Cranfield],
) <tab:case-13>

=== Nhận xét chung

Các trường hợp trên cho thấy bốn cơ chế quyết định kết quả:

+ *Đồng thuận giữa các danh sách* là nguồn lợi chính của việc trộn (FiQA 9824, Cranfield 17): tài liệu được nhiều góc nhìn cùng xếp khá cao thắng tài liệu chỉ một góc nhìn xếp cao.
+ *Lệch từ vựng* là chỗ mô hình dày và câu mở rộng bổ sung cho BM25 (FiQA 1819, 1230; Cranfield 153), nhưng chỉ cứu được nếu trọng số đủ lớn cho đúng danh sách. Đây là trường hợp trọng số thích ứng (QuDAR-llm) thắng trọng số cố định.
+ *Trộn cũng làm loãng* một BM25 đã đúng (FiQA 3357, Cranfield 36), và câu mở rộng có thể trôi chủ đề (FiQA 2891, Cranfield 119). LLM chấm điểm không phát hiện được: trong cả hai trường hợp nó chấm 5 điểm cho một danh sách sai. Vì các lỗi này, trung bình trên cả tập, trọng số thích ứng không hơn trọng số cố định tốt.
+ *Giới hạn của chính phép đánh giá*: tài liệu gần chủ đề nhưng bị chuyên gia đánh giá không liên quan (Cranfield 13, 119, 153), và nhãn thưa (FiQA 34). Một phần "lỗi" của hệ thống là lỗi theo định nghĩa liên quan của người đặt câu hỏi, không phải của mô hình.

== Tổng kết chương

- *Mô hình:* BM25 (mô hình xác suất, chọn term T5) vượt Contriever (vector dày, không giám sát) có ý nghĩa trên cả năm bộ dữ liệu, nhưng Contriever tìm được những tài liệu mà BM25 bỏ sót vì lệch từ vựng.
- *Công thức:* CombSUM có trọng số tốt hơn RRF một cách nhất quán; kết hợp hai mô hình chỉ có lợi khi trọng số phù hợp với corpus.
- *Trọng số:* một trọng số cố định chọn trên dữ liệu có nhãn (Static-train) là phương pháp mạnh và ổn định nhất; luật thích ứng của QuDAR và mô hình học trọng số chỉ hơn ở một số bộ và kém ở các bộ zero-shot. Khoảng cách tới Query-wise UB (0.094 MAP trên Cranfield, 0.12–0.13 trên FiQA và HotpotQA) vẫn là dư địa lớn nhất.
