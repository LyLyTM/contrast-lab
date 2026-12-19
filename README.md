# contrast-lab

Mô phỏng chính xác ở quy mô nhỏ bài toán **điều biến tương phản đảo dấu ước lượng chuyển động ở hai tốc độ** — liệt kê toàn bộ lịch gain làm oracle, tính điểm bằng `Fraction`, không xấp xỉ ở phần chính.

Bài báo tham chiếu: Vasilii Korolkov, *Can Contrast Modulation Reverse the Estimated Direction of Rightward Motion at Two Speeds? Correlation Detectors and the FlyVis Optic Flow Model*, arXiv:2612.27825 (nộp 17/12/2026). Phần FlyVis (checkpoint mạng) nằm ngoài phạm vi mô phỏng này; ở đây chỉ tái lập và mở rộng phần detector tương quan + lọc bậc nhất, đối chiếu với benchmark ancillary của chính bài báo.

## Bài toán

Gain tương phản tuần hoàn `g[t]` thuộc `[1/8, 1]`, trung bình cố định `mu = 11/32`, dùng chung cho hai grating trôi phải có `cos(tần số thời gian)` là `2/3` (cảnh A) và `-1/3` (cảnh B). Detector tương quan hai độ trễ (3 và 4 frame) cho đáp ứng chuẩn hoá chỉ phụ thuộc tự tương quan của gain:

```
R_d = mean_t g[t] g[t-d]
S_A = (21 R_3 - 8 R_4) / (13 mu^2)
S_B = (-15 R_3 + 28 R_4) / (13 mu^2)
```

Gain hằng cho `S = 1` (đúng hướng); `S < 0` là đảo dấu. Từng tốc độ riêng lẻ đảo được bằng lịch xung, nhưng bài báo chứng minh mọi gain dương dùng chung đều để ít nhất một đáp ứng `>= 72/121`, và cận này đạt được. Với lọc bậc nhất (retention `alpha` mỗi frame), đảo riêng vẫn có nhưng đảo chung bị loại trong `alpha` thuộc `[0,859; 0,861]`, còn tại `alpha = 0,95` có waveform đảo cả hai.

## Cài đặt ở đây

- Điểm chính xác bằng `Fraction`, chứng chỉ tổ hợp lồi `(5/12) S_A + (7/12) S_B = R_4/mu^2`, cận theo sàn/trung bình `1 - (1 - b/mu)^2`.
- Liệt kê toàn bộ lịch xung nhị phân `{1/8, 1}` tới chu kỳ 24 (134.596 lịch) và mọi gain lưới `1/8` chu kỳ 8 (102.552 lịch).
- Điều kiện đạt cận theo chu kỳ qua số độc lập của đồ thị circulant `C(P; 3, 4)` (DP mặt nạ) và xây dựng gain đạt cận tường minh.
- Lớp gain có dấu khớp năng lượng: minimax phổ theo chu kỳ (phân bổ variance trên bin DFT, bao lồi hai cảnh), gain sinusoid dương quét tần số/biên độ.
- Lọc bậc nhất: điểm chính xác bằng chuỗi hình học trong vành `s + i t sin(w)`, bản float nhanh, liệt kê xung nhị phân theo `alpha`, witness dài, ngưỡng retention đảo chung bằng chia đôi.
- Tốc độ tổng quát: hệ số `(sin 3w, sin 4w)/sin w`, chứng chỉ dual triệt tiêu một lag, quét cặp tốc độ đối chiếu liệt kê, ba/bốn tốc độ cùng lúc.
- Mô phỏng frame pixel (grating 80 pixel, detector hai độ trễ) và nhiễu gain.

Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench_contrast.py
```

## Phát hiện chính (liệt kê chính xác)

- **Tái lập tuyệt đối số liệu bài báo**: xung cách 4 frame cho `S_A = -632/1573`, xung cách 3 frame cho `S_B = -534/1573`, hai đỉnh kề nhau cho `S_A = S_B = 72/121`, khối có dấu cho `-760/1089` cả hai cảnh; năng lượng khớp `67/256`. Witness lọc bậc nhất tại `alpha = 0,86` đảo riêng từng cảnh (`S_A = -0,000436` cho witness A), witness chu kỳ 13 đảo cả hai tại `alpha = 0,95`.
- **Cận 72/121 là chuyện của sàn, không phải của hai tốc độ cụ thể**: tổ hợp lồi triệt tiêu lag 3, còn `R_d >= 2b·mu - b^2` với mọi lag vì phần vượt sàn `h = g - b` không âm. Cận tổng quát `1 - (1 - b/mu)^2`: sàn 0 cho cận 0, sàn `1/4` cho `0,9256`. Lịch đạt cận có `R_3 = R_4 = 9/128` nên **mọi** tốc độ (kể cả 3–4 tốc độ cùng lúc, liệt kê xung chu kỳ 16) đều cho đúng `72/121`.
- **Đảo riêng rất không đối xứng**: xung nhị phân chu kỳ 8–16 đảo cảnh A chỉ có đúng 4 lịch (hai đỉnh cách nhau đúng 4), trong khi đảo cảnh B có 8/60/136 lịch ở chu kỳ 8/12/16; min `S_A` của xung đứng yên `-0,4018` tới chu kỳ 24 còn min `S_B` sâu dần `-0,34 -> -0,96`. Không lịch xung nào đảo cả hai ở mọi chu kỳ tới 24, và lưới gain `1/8` chu kỳ 8 (102.552 lịch) có đúng 280 lịch đạt cận.
- **Đạt cận ở mọi chu kỳ từ 6 trở đi**: cần hỗ trợ của phần vượt sàn độc lập trong `C(P; 3, 4)` với cỡ `>= P/4`; số độc lập đo được `alpha(C(P;3,4))` vượt ngưỡng này ở mọi `P = 6..32` (mẫu khối 3 đỉnh liên tiếp cách nhau 7 cho mật độ `3/7`), chỉ `P = 5` là không đạt bằng dạng này.
- **Sinusoid dương không đảo nổi kể cả riêng lẻ**: ở biên độ tối đa `7/32` (chạm sàn), quét tần số cho min `S_A = 0,548`, min `S_B = 0,384`, min của max là `0,818` — muốn đảo phải dùng xung sắc, không phải điều biến sin trơn. Điều này khớp định tính với quan sát FlyVis của bài báo (18 điều biến sin trong băng đều giữ hướng).
- **Lớp có dấu: chu kỳ 7 là ngoại lệ đại số**: khớp năng lượng, minimax phổ tại `P = 7` (và bội của 7) là `1 - (147/121) cos(pi/7) = -0,0946` vì lag 3 và 4 trùng nhau modulo 7 (`R_3 = R_4` luôn); `P = 8` là `(1028 - 588√2)/2057 = +0,0955` như bài báo; `P = 13` còn dương `0,0565`, từ `P = 22` trở đi phần lớn chu kỳ đã âm và tiến về `-0,0946`. Chỉ cần variance vượt khoảng `1,11` lần mức khớp năng lượng là cả `P = 8` cũng đảo được.
- **Lọc bậc nhất: ngưỡng đảo chung nằm giữa 0,861 và 0,894**: witness A của bài báo (vốn chỉ để đảo riêng tại `0,86`) tự đảo cả hai từ `alpha* = 0,894021`; witness chu kỳ 13 cần `alpha* = 0,930165`. Liệt kê xung nhị phân: chu kỳ 20 đảo chung từ `alpha = 0,93` (100/15.504 lịch), nhưng chu kỳ 12/16/24 không có lịch xung đảo chung ngay cả tại `0,95` — chu kỳ "đúng" quan trọng hơn chu kỳ dài. Đảo riêng cảnh A bằng xung chỉ xuất hiện từ `alpha ≈ 0,88–0,90` tuỳ chu kỳ, trong khi cảnh B đảo được từ `alpha = 0,7`.
- **Cặp tốc độ tổng quát**: trên lưới `cos` bước `1/20` (điều kiện đáp ứng hằng dương), mọi cặp có chứng chỉ dual triệt tiêu một lag đều không đảo chung được bằng xung chu kỳ 16 (218 cặp, đúng như lý thuyết), và mọi cặp không có dual mà đảo riêng được cả hai đều đảo chung được bằng xung (25/25 cặp) — chứng chỉ dual gần như là điều kiện cần và đủ ở quy mô này.
- **Frame pixel khớp giải tích tới 1e-10** bất kể pha, hướng, bước sóng 8–32; chỉ cửa sổ đo không phải bội của chu kỳ gain mới lệch (`0,661` ở 7 frame, `0,746` ở 13 frame so `0,595` đúng). Nhiễu gain `sigma = 0,05` đẩy trung vị max từ `0,595` lên `0,669` — lịch tối ưu không bền, mọi nhiễu đều làm tệ đi vì đang ngồi đúng cận.

## English summary

Exact small-scale simulation of contrast modulation reversing two-speed correlation motion detectors (arXiv:2612.27825). Fraction-exact scores from gain autocorrelations at lags 3/4, the convex-combination certificate behind the 72/121 bound, full enumeration of binary pulse schedules up to period 24 and of the period-8 eighth-grid, attainability by period via circulant independence numbers, signed-class spectral minimax by period, positive sinusoid scans, first-order-filter witnesses and shared-reversal retention thresholds, general speed pairs with dual certificates, and pixel-frame simulation. Findings: the paper's rational scores reproduce exactly; the bound is a floor effect (`1 - (1 - b/mu)^2`) and an attaining schedule gives 72/121 at every speed simultaneously; positive sinusoids cannot reverse even one speed; period 7 is the signed-class exception because lags 3 and 4 alias; the shared-reversal retention threshold for the paper's own witness A is 0.894021. Pure Python standard library; 28 unit tests, 15 benchmark tables.
