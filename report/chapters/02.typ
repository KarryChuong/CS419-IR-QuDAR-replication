= CƠ SỞ LÝ THUYẾT

Chương này trình bày nền tảng của từng khâu trong hệ truy xuất: cách chọn term, hai mô hình truy xuất và nguồn gốc công thức xếp hạng của chúng, thuật toán lập chỉ mục và xử lý câu truy vấn, các công thức kết hợp điểm, và cách đánh giá. Mỗi phần đi kèm ví dụ lấy từ dữ liệu thật của đồ án (bộ Cranfield, chạy bằng chính mã nguồn của đồ án; script `cranfield_examples.py` sinh lại toàn bộ con số).

== Quy trình của một hệ truy xuất thông tin

Một hệ truy xuất thông tin gồm sáu khâu. Hai khâu đầu chạy *offline* một lần cho cả corpus; bốn khâu sau chạy *online* cho mỗi câu truy vấn (@fig:pipeline).

#let stage(title, body) = rect(
  width: 100%,
  inset: 6pt,
  radius: 4pt,
  stroke: 0.6pt,
)[#align(center)[#text(weight: "bold", size: 9pt)[#title] \ #text(size: 8pt)[#body]]]

#figure(
  grid(
    columns: (1fr, auto, 1fr, auto, 1fr),
    column-gutter: 4pt,
    row-gutter: 8pt,
    align: horizon,
    stage[1\. Tài liệu][corpus BEIR / Cranfield, ghép tiêu đề + nội dung], [→],
    stage[2\. Phân tích tài liệu][tách từ, stopword, stemming / WordPiece], [→],
    stage[3\. Lập chỉ mục][chỉ mục ngược BM25 / ma trận vector],
    [], [], [], [], align(center)[↓ #text(size: 8pt)[(offline)]],
    stage[6\. Xếp hạng][chuẩn hóa, gán trọng số, trộn 4 danh sách], [←],
    stage[5\. Truy xuất chỉ mục][4 danh sách top-1000: OS, OD, ES, ED], [←],
    stage[4\. Phân tích câu truy vấn][tách từ, mở rộng bằng LLM, encode],
  ),
  caption: [Sáu khâu của hệ truy xuất trong đồ án; khâu xếp hạng là trọng tâm],
) <fig:pipeline>

== Chọn term <sec:terms>

Với mô hình dựa trên từ khóa như BM25, mỗi tài liệu và câu truy vấn phải được biến thành một tập *term*: đơn vị được đánh chỉ mục và được so khớp. Cách chọn term quyết định hai tài liệu có "chung từ" với câu truy vấn hay không, nên ảnh hưởng trực tiếp đến cả độ chính xác lẫn kích thước chỉ mục @manning2008ir. Đồ án dùng ba bước, đúng cấu hình bm25s mặc định mà bài báo QuDAR dùng:

+ *Chuẩn hóa và tách từ bằng biểu thức chính quy.* Văn bản được chuyển về chữ thường rồi tách bằng biểu thức `\w\w+`: chỉ giữ chuỗi chữ/số dài từ hai ký tự. Dấu câu và ký tự đơn bị loại. Lý do: nếu tách theo khoảng trắng như mã nguồn gốc, dấu chấm, dấu phẩy thành term riêng, và `"cheque?"` khác `"cheque"`.
+ *Bỏ stopword.* Bỏ 33 từ chức năng trong danh sách mặc định của Lucene (a, an, and, are, as, at, be, but, by, for, if, in, into, is, it, no, not, of, on, or, such, that, the, their, then, there, these, they, this, to, was, will, with). Lý do: các từ này xuất hiện ở gần như mọi tài liệu (trên Cranfield, "of" có trong 1.394/1.400 tài liệu, "the" trong 1.391), nên IDF gần bằng 0 và không phân biệt được tài liệu, nhưng lại chiếm nhiều posting nhất và kéo gần như cả corpus vào tập ứng viên.
+ *Stemming bằng Snowball.* Đưa các biến thể hình thái về cùng một gốc bằng thuật toán Snowball tiếng Anh, bản cải tiến của thuật toán Porter @porter1980 (ví dụ "theories", "theory" → "theori"). Lý do: câu truy vấn và tài liệu thường dùng cùng một khái niệm ở dạng khác nhau (số ít/số nhiều, danh từ/tính từ); stemming giúp chúng khớp nhau và tăng độ phủ.

@tab:ex-pipeline minh họa năm cách chọn term mà đồ án so sánh (T1–T5) trên câu truy vấn 17 của Cranfield. T5 là cấu hình của đồ án.

#figure(
  text(size: 8.5pt, table(
  columns: (auto, auto, 1fr),
  align: (left, center, left),
  table.header([*Cách*], [*Số term*], [*Các term*]),
  [T1: khoảng trắng], [21], [can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem .],
  [T2: regex], [19], [can the three dimensional problem of transverse potential flow about body of revolution be reduced to two dimensional problem],
  [T3: + stopword], [14], [can three dimensional problem transverse potential flow about body revolution reduced two dimensional problem],
  [T4: regex + stemming], [19], [can the three dimension problem of transvers potenti flow about bodi of revolut be reduc to two dimension problem],
  [*T5: + stopword + stemming*], [14], [can three dimension problem transvers potenti flow about bodi revolut reduc two dimension problem],
)),
  caption: [Năm cách chọn term trên câu truy vấn 17 của Cranfield],
) <tab:ex-pipeline>

Danh sách stopword của Lucene ngắn, nên các từ để hỏi như "can", "about", "how", "should" vẫn được giữ. Chúng hiếm trong tóm tắt khoa học nên có IDF khá cao, và có thể cộng điểm cho tài liệu không liên quan (xem ví dụ ở @sec:bm25-theory).

*Stemming giúp khớp.* Với câu truy vấn 202 _"how accurate are existing analytical theories in estimating pressure distributions on cones at incidence, at hypersonic speeds"_, tài liệu liên quan 1309 _"hypersonic flows past a yawed circular cone and other pointed bodies"_ đứng hạng 289 khi chỉ bỏ stopword (T3), và lên *hạng 4* khi thêm stemming (T5). Năm cặp chỉ khớp được nhờ stemming: existing/exists → exist, analytical/analytic → analyt, theories/theory → theori, cones/cone → cone, speeds/speed → speed.

*Giới hạn của stemming.* Với câu truy vấn 153 _"how should the navier-stokes difference equations be solved"_, tài liệu liên quan 1083 nói về _"numerical solutions"_. Snowball đưa "solved" về "solv" nhưng "solutions" về "solut", nên hai dạng không khớp; sau T5, tài liệu 1083 không chung term nào với câu truy vấn và có điểm BM25 bằng 0. Đây là giới hạn chung của mọi phương pháp dựa trên khớp từ, và là lý do cần thêm mô hình dày (@sec:dense-theory).

*Lý do chọn T5.* (1) T5 là cấu hình bm25s mặc định và tái hiện được số liệu BM25 của bài báo (@sec:bm25). (2) Trên Cranfield, T5 cho MAP cao nhất trong năm cách (0.301 so với 0.241 của cách tách theo khoảng trắng), và stemming là thành phần đóng góp chính (+0.025 MAP, có ý nghĩa thống kê). (3) Bỏ stopword gần như không đổi độ chính xác nhưng giảm 17% số posting và giảm số tài liệu phải chấm điểm cho mỗi câu truy vấn từ 1.362 xuống 822 (khi chưa stemming). (4) Xu hướng này lặp lại trên hai bộ BEIR: cấu hình BM25 của mã nguồn gốc (thư viện `rank_bm25`, tách theo khoảng trắng, giữ dấu câu, không bỏ stopword, không stemming) cho Recall\@10 thấp hơn cấu hình của đồ án khoảng 32% trên FiQA (0.2156 so với 0.3178) và 15% trên SciDocs (0.1412 so với 0.1653), còn bỏ hay giữ stopword chỉ làm Recall\@10 đổi dưới 0.002 (@tab:bm25). Số liệu đầy đủ trên Cranfield ở @sec:cran-terms.

Contriever không cần bước chọn term: văn bản được tách thành các mảnh từ (subword) WordPiece theo từ điển cố định của BERT, và mô hình tự học biểu diễn.

== Mô hình xác suất và hàm xếp hạng BM25 <sec:bm25-theory>

=== Biểu diễn tài liệu và câu truy vấn

BM25 thuộc họ mô hình xác suất. Mỗi tài liệu $d$ được biểu diễn như một *túi từ*: tập các term $t$ cùng số lần xuất hiện $f(t, d)$, và độ dài $|d|$ (số term sau khi chọn term). Câu truy vấn $q$ là danh sách các term của nó; term lặp lại được tính nhiều lần. Thứ tự từ bị bỏ qua.

=== Nguồn gốc công thức

*Nguyên lý xếp hạng theo xác suất* @robertson1977prp: nếu hệ thống xếp tài liệu theo xác suất liên quan $P(R = 1 | d, q)$ giảm dần, thì thứ hạng đó là tối ưu theo nghĩa kỳ vọng. Các mô hình xác suất vì vậy tìm một hàm điểm có cùng thứ tự với xác suất này.

*Mô hình độc lập nhị phân (BIM)* @robertson1976rsj chỉ xét term có mặt hay không trong tài liệu, và giả sử các term độc lập với nhau. Xếp theo tỷ số odds $P(R = 1 | d) \/ P(R = 0 | d)$ khi đó tương đương xếp theo tổng trọng số của các term chung giữa $q$ và $d$:

$ w_t = log (p_t (1 - u_t)) / (u_t (1 - p_t)) $

với $p_t$, $u_t$ là xác suất term $t$ xuất hiện trong tài liệu liên quan và không liên quan. Khi chưa có thông tin liên quan, ước lượng $p_t = 0.5$ và $u_t approx n_t \/ N$ ($n_t$ là số tài liệu chứa $t$, $N$ là số tài liệu) cho trọng số Robertson–Spärck Jones, chính là một dạng IDF:

$ w_t approx log (N - n_t + 0.5) / (n_t + 0.5) $

*Mô hình 2-Poisson* @robertson1994poisson bổ sung tần suất term. Mỗi tài liệu hoặc "thực sự nói về" term $t$ hoặc không; số lần xuất hiện của $t$ trong mỗi nhóm theo một phân phối Poisson. Từ mô hình này, Robertson và Walker rút ra một hàm xấp xỉ đơn giản: điểm tăng theo $f(t, d)$ nhưng *bão hòa*, $f(k_1 + 1) \/ (f + k_1)$, nên lần xuất hiện thứ mười đóng góp ít hơn nhiều lần thứ nhất. Cuối cùng, tài liệu dài tự nhiên chứa nhiều term hơn, nên $k_1$ được nhân với hệ số *chuẩn hóa độ dài* $(1 - b + b dot |d| \/ "avgdl")$.

=== Hàm xếp hạng BM25

Ghép ba thành phần trên cho hàm Okapi BM25 @robertson2009bm25:

$ "BM25"(q, d) = sum_(t in q) "IDF"(t) dot (f(t, d) dot (k_1 + 1)) / (f(t, d) + K_d), quad K_d = k_1 (1 - b + b dot (|d|) / "avgdl") $

với $"avgdl"$ là độ dài trung bình trong corpus, $k_1 = 1.5$ điều khiển mức bão hòa và $b = 0.75$ điều khiển mức chuẩn hóa độ dài. Biến thể Lucene mà đồ án dùng @kamphuis2020bm25 tính

$ "IDF"(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)) $

(cộng 1 trong log để IDF không âm khi term xuất hiện ở hơn nửa corpus) và bỏ hệ số hằng $(k_1 + 1)$ ở tử số, không làm đổi thứ hạng. BM25 được chọn vì là baseline mạnh và bền nhất của BEIR khi chuyển sang miền mới @thakur2021beir, không cần huấn luyện, và là bộ truy xuất thưa của bài báo QuDAR.

=== Ví dụ tính tay trên Cranfield

Câu truy vấn 17: _"can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem"_. Tài liệu 106 _"the transverse potential flow past a body of revolution"_ là tài liệu liên quan (mức Cleverdon 2), còn tài liệu 1108 _"a study of second order supersonic flow theory"_ không liên quan. Với $N = 1.400$, $"avgdl" = 100.73$ term (sau T5), @tab:ex-bm25 tính điểm từng term. Tổng khớp tuyệt đối với điểm bm25s lưu trong kết quả chạy (7.7737 và 10.2162).

#figure(
  grid(
    columns: (1fr, 1fr),
    column-gutter: 8pt,
    [*D106* ($|d| = 38$): tổng *7.7737*, hạng 7 \ #v(2pt) #text(size: 8.5pt, table(
  columns: (auto,) * 6,
  align: (left, center, center, center, center, center),
  table.header([*term*], [*df*], [*idf*], [*tf*], [*$K_d$*], [*điểm*]),
  [can], [289], [1.577], [0], [0.799], [0.000],
  [three], [140], [2.300], [0], [0.799], [0.000],
  [dimension], [237], [1.775], [0], [0.799], [0.000],
  [problem], [323], [1.466], [0], [0.799], [0.000],
  [transvers], [61], [3.126], [1], [0.799], [1.737],
  [potenti], [58], [3.176], [2], [0.799], [2.269],
  [flow], [730], [0.651], [2], [0.799], [0.465],
  [about], [178], [2.060], [0], [0.799], [0.000],
  [bodi], [293], [1.563], [3], [0.799], [1.234],
  [revolut], [77], [2.895], [2], [0.799], [2.068],
  [reduc], [131], [2.366], [0], [0.799], [0.000],
  [two], [432], [1.175], [0], [0.799], [0.000],
  [dimension], [237], [1.775], [0], [0.799], [0.000],
  [problem], [323], [1.466], [0], [0.799], [0.000],
))],
    [*D1108* ($|d| = 164$): tổng *10.2162*, hạng 1 \ #v(2pt) #text(size: 8.5pt, table(
  columns: (auto,) * 6,
  align: (left, center, center, center, center, center),
  table.header([*term*], [*df*], [*idf*], [*tf*], [*$K_d$*], [*điểm*]),
  [can], [289], [1.577], [4], [2.207], [1.016],
  [three], [140], [2.300], [2], [2.207], [1.093],
  [dimension], [237], [1.775], [2], [2.207], [0.844],
  [problem], [323], [1.466], [6], [2.207], [1.072],
  [transvers], [61], [3.126], [0], [2.207], [0.000],
  [potenti], [58], [3.176], [0], [2.207], [0.000],
  [flow], [730], [0.651], [5], [2.207], [0.452],
  [about], [178], [2.060], [0], [2.207], [0.000],
  [bodi], [293], [1.563], [5], [2.207], [1.084],
  [revolut], [77], [2.895], [2], [2.207], [1.376],
  [reduc], [131], [2.366], [3], [2.207], [1.363],
  [two], [432], [1.175], [0], [2.207], [0.000],
  [dimension], [237], [1.775], [2], [2.207], [0.844],
  [problem], [323], [1.466], [6], [2.207], [1.072],
))],
  ),
  caption: [Điểm BM25 từng term của câu truy vấn 17 với hai tài liệu (điểm term $= "IDF" dot f \/ (f + K_d)$)],
) <tab:ex-bm25>

Ví dụ cho thấy cả điểm mạnh và điểm yếu của BM25. D106 khớp năm term hiếm và đặc trưng (transvers, potenti, revolut có IDF 2,9–3,2), lại ngắn nên $K_d = 0.799$ nhỏ, mỗi lần xuất hiện được tính đậm. Nhưng D1108 dài gấp bốn lần, khớp nhiều term chung chung ("can", "problem", "dimension", "reduc"), và hai term "dimension", "problem" lặp hai lần trong câu truy vấn nên được cộng hai lần. Tổng cộng D1108 thắng 10.22 so với 7.77, và tài liệu liên quan tụt xuống hạng 7.

== Mô hình vector dày: Contriever <sec:dense-theory>

=== Động lực

Mô hình dựa trên khớp từ thất bại khi câu truy vấn và tài liệu nói cùng một điều bằng từ khác nhau. Đây là *vấn đề từ vựng* đã được ghi nhận từ lâu @furnas1987vocabulary: hai người hiếm khi dùng cùng một từ cho cùng một khái niệm. Ví dụ "solved"/"solutions" ở trên là một trường hợp như vậy.

=== Biểu diễn tài liệu và câu truy vấn

Contriever @izacard2022contriever biểu diễn cả câu truy vấn lẫn tài liệu thành một *vector dày* 768 chiều. Văn bản được tách thành token WordPiece (tối đa 512), đi qua bộ mã hóa BERT; vector đầu ra của các token được lấy trung bình (mean pooling) rồi chuẩn hóa L2 thành $E(dot)$. Điểm liên quan là tích vô hướng, cũng chính là cosine vì các vector có độ dài 1:

$ s_"dense" (q, d) = ⟨ E(q), E(d) ⟩ $

=== Huấn luyện tương phản không giám sát

Contriever không dùng nhãn liên quan. Hai đoạn cắt ngẫu nhiên từ cùng một văn bản được coi là một cặp dương; các văn bản khác trong batch và trong một hàng đợi theo kiểu MoCo là cặp âm. Mô hình được huấn luyện để kéo cặp dương lại gần và đẩy cặp âm ra xa, với hàm mất mát InfoNCE:

$ cal(L) = - log exp(s(q, k^+) \/ tau) / (exp(s(q, k^+) \/ tau) + sum_(i) exp(s(q, k_i^-) \/ tau)) $

Nhờ vậy mô hình học được độ tương tự ngữ nghĩa từ văn bản thô (Wikipedia và web), nhưng cũng chỉ biết những gì phổ biến trong các nguồn đó.

*Ví dụ.* Với câu truy vấn 153 ở @sec:terms, tài liệu liên quan 1083 có điểm BM25 bằng 0 nhưng được Contriever xếp hạng 11. Với câu truy vấn 17, Contriever xếp D106 hạng 1 (cosine 0.5638) và D1108 hạng 12 (0.5005): mô hình dày nắm được rằng D106 nói đúng về "transverse potential flow about a body of revolution". Ngược lại, trên toàn Cranfield Contriever kém BM25 rõ rệt (MAP 0.196 so với 0.301), vì tài liệu khí động học đầy thuật ngữ chính xác mà mô hình học trên văn bản phổ thông chưa từng thấy (@sec:cranfield).

Mã nguồn của tác giả thêm tiền tố `query: ` trước câu truy vấn và `passage: ` trước tài liệu; đồ án giữ nguyên quy ước này.

== Lập chỉ mục và xử lý câu truy vấn <sec:index-theory>

=== Chỉ mục ngược

Để tính BM25 mà không phải duyệt toàn bộ corpus, hệ thống xây *chỉ mục ngược* @zobel2006inverted @manning2008ir: một từ điển ánh xạ mỗi term $t$ tới *posting list* gồm các cặp (mã tài liệu, $f(t, d)$) của những tài liệu chứa $t$. Kèm theo là $n_t$ (độ dài posting), độ dài từng tài liệu và $"avgdl"$. Thuật toán 1 dựng chỉ mục trong một lượt duyệt corpus.

#figure(
  kind: "algorithm",
  supplement: [Thuật toán],
  block(width: 100%, inset: 8pt, stroke: 0.5pt + gray, radius: 3pt, align(left, text(size: 9pt)[
    ```
    Input : corpus D = {d_1, ..., d_N}
    Output: postings[t] = [(d, f(t,d)), ...], dl[d], avgdl, N
    1  postings ← từ điển rỗng
    2  for each tài liệu d in D:
    3      tokens ← ChọnTerm(d)               // regex, bỏ stopword, stemming
    4      dl[d] ← |tokens|
    5      for each (t, f) in ĐếmTầnSuất(tokens):
    6          postings[t].append((d, f))     // posting sắp theo mã tài liệu
    7  avgdl ← (Σ_d dl[d]) / N
    8  return postings, dl, avgdl, N          // n_t = |postings[t]|
    ```
  ])),
  caption: [Dựng chỉ mục ngược],
) <alg:index>

Khi có câu truy vấn, đồ án dùng chiến lược *term-at-a-time* (TAAT): duyệt lần lượt posting list của từng term, cộng phần điểm của term đó vào một bộ tích lũy cho từng tài liệu, cuối cùng lấy $k$ tài liệu điểm cao nhất bằng một heap (Thuật toán 2). Chi phí tỷ lệ với tổng độ dài các posting list của câu truy vấn, $sum_(t in q) n_t$, thay vì với $N$. Thư viện bm25s @lu2024bm25s là một cách cài đặt tương đương: nó tính sẵn điểm của mọi cặp (term, tài liệu) khi lập chỉ mục và lưu thành ma trận thưa, nên bước 4–6 chỉ còn là cộng các dòng của ma trận.

#figure(
  kind: "algorithm",
  supplement: [Thuật toán],
  block(width: 100%, inset: 8pt, stroke: 0.5pt + gray, radius: 3pt, align(left, text(size: 9pt)[
    ```
    Input : câu truy vấn q, chỉ mục (postings, dl, avgdl, N), số kết quả k
    Output: k tài liệu điểm BM25 cao nhất
    1  A ← từ điển rỗng                       // bộ tích lũy: tài liệu → điểm
    2  for each term t in ChọnTerm(q):          // term lặp lại được tính nhiều lần
    3      if t not in postings: continue
    4      idf ← ln(1 + (N − n_t + 0.5) / (n_t + 0.5))
    5      for each (d, f) in postings[t]:
    6          A[d] ← A[d] + idf · f / (f + k1·(1 − b + b·dl[d]/avgdl))
    7  return k phần tử lớn nhất của A        // heap kích thước k
    ```
  ])),
  caption: [Xử lý câu truy vấn term-at-a-time với BM25],
) <alg:taat>

*Ví dụ.* Chỉ mục ngược của Cranfield (cấu hình T5) có 4.692 term và 92.947 posting (trung bình 19,8 tài liệu mỗi term), dựng trong khoảng 0,1 giây. @tab:ex-postings là posting list của các term trong câu truy vấn 17, và @tab:ex-taat là vết chạy Thuật toán 2: số tài liệu trong bộ tích lũy sau mỗi term.

#figure(
  text(size: 8.5pt, table(
  columns: (auto, auto, auto, 1fr),
  align: (left, center, center, left),
  table.header([*term*], [*df*], [*idf*], [*posting*]),
  [can], [289], [1.577], [2:2 13:3 14:4 17:1 24:2 30:1 32:1 35:1 …],
  [three], [140], [2.300], [6:1 7:3 8:2 14:1 40:1 59:2 64:1 80:5 …],
  [dimension], [237], [1.775], [2:2 4:1 5:1 6:1 7:3 8:5 9:1 14:1 …],
  [problem], [323], [1.466], [1:1 2:4 4:1 6:1 11:2 12:1 13:1 14:3 …],
  [transvers], [61], [3.126], [9:1 23:1 25:1 44:1 61:3 87:1 88:2 94:5 …],
  [potenti], [58], [3.176], [1:1 60:2 106:2 133:1 148:1 162:1 234:1 278:1 …],
  [flow], [730], [0.651], [1:1 2:6 3:2 4:3 6:1 7:3 9:3 16:1 …],
  [about], [178], [2.060], [27:1 32:1 39:1 46:1 49:2 56:1 57:1 69:2 …],
  [bodi], [293], [1.563], [2:2 13:1 17:1 19:1 20:4 24:1 25:8 27:4 …],
  [revolut], [77], [2.895], [25:2 56:2 57:1 106:2 117:1 124:2 142:1 146:1 …],
  [reduc], [131], [2.366], [14:3 15:1 24:1 32:1 44:1 61:1 77:2 94:1 …],
  [two], [432], [1.175], [2:2 4:1 8:3 9:1 11:1 15:1 18:1 19:1 …],
)),
  caption: [Posting list (mã tài liệu:tần suất, 8 phần tử đầu) của các term trong câu truy vấn 17],
) <tab:ex-postings>

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) * 4,
  align: (left, center, center, center),
  table.header([*\#*], [*term*], [*độ dài posting*], [*tài liệu đã chạm*]),
  [1], [can], [289], [289],
  [2], [three], [140], [403],
  [3], [dimension], [237], [535],
  [4], [problem], [323], [711],
  [5], [transvers], [61], [743],
  [6], [potenti], [58], [767],
  [7], [flow], [730], [1056],
  [8], [about], [178], [1086],
  [9], [bodi], [293], [1125],
  [10], [revolut], [77], [1125],
  [11], [reduc], [131], [1145],
  [12], [two], [432], [1194],
  [13], [dimension], [237], [1194],
  [14], [problem], [323], [1194],
)),
  caption: [Vết xử lý term-at-a-time của câu truy vấn 17: số tài liệu đã được chạm sau mỗi term],
) <tab:ex-taat>

Sau 14 term, 1.194/1.400 tài liệu có điểm lớn hơn 0; top-5 là D1108 (10.216), D1301, D700, D1281, D445. Riêng "flow" (730 tài liệu, IDF 0.651) chạm thêm 289 tài liệu mới nhưng đóng góp rất ít điểm. Nếu không bỏ stopword (T2), cùng câu truy vấn có 19 term và chạm 1.398 tài liệu. Term lặp lại ("dimension", "problem") được cộng điểm thêm một lần nhưng không chạm thêm tài liệu mới.

=== Chỉ mục dense phẳng

Với Contriever, "chỉ mục" là ma trận $bold(E)$ kích thước $N times 768$ chứa vector của mọi tài liệu, tính sẵn một lần. Khi truy vấn, hệ thống tính $bold(s) = bold(E) E(q)$ (một tích vô hướng cho mỗi tài liệu) rồi lấy top-1000 bằng sắp xếp từng phần. Đây là tìm kiếm *chính xác* (FAISS IndexFlatIP @johnson2019faiss), chi phí $O(N dot 768)$ cho mỗi câu truy vấn. Các chỉ mục xấp xỉ như IVF hay HNSW nhanh hơn nhưng có thể bỏ sót kết quả; đồ án dùng tìm kiếm chính xác để so sánh công bằng với bài báo, và chia corpus 5 triệu tài liệu thành các shard tính trên GPU (@sec:impl-index). Trên Cranfield, ma trận chỉ chiếm khoảng 2,15 MB (fp16), nhưng việc *encode* 1.400 tài liệu bằng Contriever mất 279 giây trên CPU laptop, so với 0,1 giây để dựng chỉ mục ngược BM25.

== Mở rộng câu truy vấn bằng LLM

Câu truy vấn thường ngắn và thiếu ngữ cảnh. Theo hướng của Query2doc @wang2023query2doc và HyDE @gao2023hyde, QuDAR cho LLaMA 3.1-8B-Instruct @grattafiori2024llama3 viết một đoạn văn mô tả chủ đề của câu truy vấn. Prompt (Phụ lục G của bài báo) yêu cầu mô hình đóng vai "người tổng hợp dữ kiện trung lập", viết một đoạn văn dày thông tin *nhưng không trả lời trực tiếp* câu hỏi. Đoạn văn này là *câu truy vấn mở rộng*, được dùng cho cả BM25 (danh sách ES) và Contriever (danh sách ED).

== Kết hợp điểm từ nhiều danh sách <sec:fusion-theory>

Khi có nhiều danh sách kết quả cho cùng một câu truy vấn, cần một *công thức kết hợp điểm* để tạo thứ hạng cuối. Đồ án so sánh hai họ công thức kinh điển.

=== Tổng điểm có trọng số (CombSUM)

Fox và Shaw @fox1994combsum đề xuất cộng điểm của tài liệu trên các danh sách (CombSUM). Vì điểm của các bộ truy xuất có thang đo khác nhau (BM25 không có cận trên, cosine nằm trong $[-1, 1]$), điểm của mỗi danh sách $k$ được đưa về $[0, 1]$ bằng chuẩn hóa min-max trên 1000 kết quả của danh sách đó:

$ tilde(s)_k (d) = (s_k (d) - min_k) / (max_k - min_k) $

rồi cộng có trọng số; tài liệu không có trong danh sách $k$ nhận $tilde(s)_k (d) = 0$:

$ S(d) = sum_k w_k dot tilde(s)_k (d), quad sum_k w_k = 1 $

CombSUM giữ được *độ lớn* của điểm: một tài liệu bỏ xa các tài liệu khác trong một danh sách sẽ được giữ lợi thế đó khi trộn. Đổi lại, kết quả phụ thuộc vào cách chuẩn hóa và vào trọng số $w_k$.

=== Trộn theo thứ hạng (RRF)

Reciprocal Rank Fusion @cormack2009rrf bỏ hẳn điểm, chỉ dùng thứ hạng $r_k (d)$ của tài liệu trong từng danh sách:

$ "RRF"(d) = sum_k 1 / (60 + r_k (d)) $

Hằng số 60 làm giảm chênh lệch giữa các hạng đầu. RRF không cần chuẩn hóa và không cần trọng số, nên bền khi các thang điểm khác nhau xa; nhưng nó coi hạng 1 của một danh sách yếu nặng ngang hạng 1 của danh sách mạnh, và bỏ qua mức độ chắc chắn thể hiện qua khoảng cách điểm.

Hai công thức này cùng với các cách chọn trọng số $w_k$ là đối tượng so sánh chính của đồ án (Chương 3 và Chương 5).

== Đánh giá <sec:eval-theory>

=== Mô hình đánh giá Cranfield

Các thí nghiệm Cranfield @cleverdon1967 đặt nền móng cho cách đánh giá hệ truy xuất ngày nay: một *bộ ngữ liệu kiểm thử* gồm tập tài liệu, tập câu truy vấn và *đánh giá liên quan* do chuyên gia lập cho từng cặp (câu truy vấn, tài liệu). Bộ Cranfield gồm 1.400 tóm tắt bài báo khí động học và 225 câu truy vấn, với mức liên quan từ 1 (trả lời trọn vẹn) đến 4 (ít quan tâm), và −1 cho tài liệu được đánh giá là không liên quan. Bốn bộ BEIR được xây theo cùng mô hình này.

=== Độ đo trên tập kết quả: P, R, F1

Gọi $L$ là danh sách chương trình trả về cho câu truy vấn $q$, $"Rel"(q)$ là tập tài liệu liên quan. Ba độ đo cơ bản @manning2008ir @vanrijsbergen1979:

$ P = (|L inter "Rel"(q)|) / (|L|), quad R = (|L inter "Rel"(q)|) / (|"Rel"(q)|), quad F_1 = (2 P R) / (P + R) $

Precision đo tỷ lệ kết quả trả về là đúng; Recall đo tỷ lệ tài liệu đúng được tìm thấy; F1 là trung bình điều hòa của hai đại lượng (dạng $F_beta$ với $beta = 1$ của van Rijsbergen). *P, R, F1 trên toàn bộ kết quả tìm được* (ký hiệu \@all) dùng $L$ là toàn bộ danh sách chương trình trả về: với BM25 là các tài liệu có điểm lớn hơn 0 (tối đa 1000), với Contriever là top-1000, với các phương pháp trộn là hợp của các danh sách được dùng. Vì $L$ dài hàng nghìn tài liệu trong khi mỗi câu truy vấn chỉ có vài tài liệu liên quan, P\@all luôn rất nhỏ và R\@all gần 1, nên đồ án báo cáo thêm *P\@k, R\@k, F1\@k*, thay $L$ bằng $k$ kết quả đầu ($k = 5, 10, 20$; P\@k chia cho $k$ như `trec_eval`).

=== Độ đo trên thứ hạng: AP, MAP, nDCG

*Average Precision* của một câu truy vấn là trung bình của precision tại vị trí của từng tài liệu liên quan; tài liệu liên quan không được trả về đóng góp 0:

$ "AP"(q) = 1 / (|"Rel"(q)|) sum_(i : d_i in "Rel"(q)) "P@"i, quad "MAP" = 1 / (|Q|) sum_(q in Q) "AP"(q) $

MAP thưởng cho việc đưa *mọi* tài liệu liên quan lên cao, và là độ đo tổng hợp chuẩn trên các bộ ngữ liệu kiểm thử @manning2008ir. Đồ án tính MAP trên toàn danh sách (khác MAP\@10 mà mã nguồn QuDAR in ra). R-Precision là precision tại vị trí $|"Rel"(q)|$. *Đường precision–recall nội suy 11 điểm* lấy, tại mỗi mức recall $r in {0, 0.1, ..., 1}$, precision lớn nhất đạt được ở mọi vị trí có recall từ $r$ trở lên. *nDCG\@10* @jarvelin2002ndcg dùng mức liên quan phân bậc và chiết khấu theo vị trí:

$ "nDCG@10" = 1 / "IDCG@10" sum_(i = 1)^(10) "rel"_i / (log_2 (i + 1)) $

với $"rel"_i$ là mức liên quan của kết quả thứ $i$ (trên Cranfield, mức 1–4 được đổi thành độ lợi 4–1) và IDCG\@10 là giá trị của thứ hạng lý tưởng. Recall\@10, nDCG\@10 và P\@1 là ba độ đo bài báo QuDAR dùng. Mọi độ đo được tính cho từng câu truy vấn rồi lấy trung bình trên cả tập (F1 tính theo từng câu rồi mới lấy trung bình); các giá trị được đối chiếu với `pytrec_eval` @vangysel2018pytrec.

Với RAG, chỉ số *Gen.* là tỷ lệ câu trả lời được chấm đúng so với đáp án tham chiếu, theo cách chấm QA-Eval @wang2023qaeval.

=== Kiểm định thống kê

Khi so sánh hai phương pháp A và B trên cùng tập câu truy vấn, đồ án dùng *kiểm định ghép cặp*: paired bootstrap (10.000 lần lấy mẫu lại theo câu truy vấn, cho khoảng tin cậy 95% của chênh lệch) và paired t-test trên hiệu chỉ số từng câu, kèm số câu truy vấn A thắng, thua B. Khi thực hiện nhiều so sánh cùng lúc, p-value được hiệu chỉnh bằng phương pháp Holm @holm1979 để kiểm soát xác suất kết luận sai ít nhất một lần. Trong báo cáo, "có ý nghĩa" nghĩa là p sau hiệu chỉnh Holm nhỏ hơn 0.05.
