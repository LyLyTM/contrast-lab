"""Benchmark 15 bảng cho contrast-lab. Chạy: python3 benchmarks/bench_contrast.py"""
import math
import sys
import time
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contrast_lab.core import (
    BOUND, FLOOR, MU, attaining_gain, binary_enumeration, binary_r_points,
    circulant_independence, dual_kill, floor_mean_bound, frame_score,
    grid_enumeration, jitter_trial, lag_product, lowpass_binary_best,
    lowpass_long_witness, lowpass_score_exact, lowpass_scores_float,
    lowpass_shared_threshold, lowpass_witnesses, mean, pulse_gain, schedules,
    scores, sinusoid_best, spectral_minimax, speed_coeff, weighted_certificate,
)


def table(n, title):
    print(f"\n== Bảng {n}: {title} ==")


def main():
    t0 = time.time()

    table(1, "Lịch chuẩn của bài báo (chính xác)")
    for name, gain in schedules().items():
        s = scores(gain)
        print(f"{name:22s} P={len(gain)} mean={mean(gain)} E={lag_product(gain, 0)} "
              f"S_A={s[0]} ({float(s[0]):+.4f}) S_B={s[1]} ({float(s[1]):+.4f})")

    table(2, "Chứng chỉ tổ hợp lồi + cận theo sàn/trung bình")
    w, c3, c4, r_min, bound = weighted_certificate()
    print(f"weights={w} he_so_lag3={c3} he_so_lag4={c4} R_min={r_min} bound={bound}")
    for b in (F(0), F(1, 32), F(1, 16), F(1, 8), F(3, 16), F(1, 4), F(5, 16)):
        print(f"floor={float(b):.4f} bound={float(floor_mean_bound(b, MU)):.6f} "
              f"ti_le_diem_cao={(MU - b) / (1 - b)}")
    for m in (F(3, 20), F(1, 5), F(1, 4), MU, F(2, 5), F(1, 2), F(7, 10)):
        print(f"mean={float(m):.4f} bound={float(floor_mean_bound(FLOOR, m)):.6f}")

    table(3, "Liệt kê xung nhị phân {1/8,1} theo chu kỳ")
    for period in (4, 8, 12, 16, 20, 24):
        r = binary_enumeration(period)
        print(f"P={period:2d} tong={r['total']:7d} best_max={r['best_max']} "
              f"so_dat_min={r['n_minimisers']:6d} vd={r['example']} "
              f"dao_A={r['rev_a']} dao_B={r['rev_b']} dao_ca_hai={r['both']} "
              f"min_A={float(r['min_a']):+.4f} min_B={float(r['min_b']):+.4f}")

    table(4, "Liệt kê lưới 1/8 chu kỳ 8 (mọi gain, không chỉ xung)")
    r = grid_enumeration(8, 8)
    print(f"tong={r['total']} best_max={r['best_max']} so_dat_min={r['n_minimisers']} "
          f"vd={r['example']} (don vi 1/8)")

    table(5, "Đạt cận 72/121 theo chu kỳ (tập độc lập circulant C(P;3,4))")
    for period in range(5, 33):
        alpha, support = circulant_independence(period)
        gain = attaining_gain(period)
        status = "dat can" if gain is not None else "khong bang dang ho tro doc lap"
        print(f"P={period:2d} alpha={alpha} P/4={period / 4:.2f} {status} ho_tro={support}")

    table(6, "Minimax phổ lớp có dấu theo chu kỳ (khớp năng lượng, bỏ trần điểm)")
    for period in range(3, 36):
        value, desc = spectral_minimax(period)
        print(f"P={period:2d} minimax={value:+.6f} phan_bo={desc}")

    table(7, "Gain sinusoid dương: quét tần số theo biên độ")
    for amp in (1 / 16, 1 / 8, 3 / 16, 7 / 32):
        best, best_max = sinusoid_best(amp)
        print(f"a={amp:.4f} min_A={best[0][0]:+.4f}@f={best[0][1]:.3f} "
              f"min_B={best[1][0]:+.4f}@f={best[1][1]:.3f} "
              f"min_max={best_max[0]:+.4f}@f={best_max[1]:.3f}")

    table(8, "Lọc bậc nhất: witness theo retention alpha")
    wits = lowpass_witnesses()
    for alpha in (0.5, 0.7, 0.8, 0.85, 0.859, 0.86, 0.861, 0.87, 0.9, 0.95, 0.99):
        row = []
        for name in ("A", "B", "shared13"):
            gain_f = [float(x) for x in wits[name]]
            s = lowpass_scores_float(gain_f, alpha)
            row.append(f"{name}=({s[0]:+.4f},{s[1]:+.4f})")
        print(f"alpha={alpha:.3f} " + " ".join(row))
    exact_a = [lowpass_score_exact(wits["A"], F(43, 50), c) for c in (F(2, 3), F(-1, 3))]
    print(f"chinh xac alpha=43/50 witness A: S_A={float(exact_a[0]):.6f} S_B={float(exact_a[1]):.6f}")
    print(f"can duoi chung cua bai bao tai alpha=0.86: 49671/3025000 = {49671 / 3025000:.6f}")

    table(9, "Lọc bậc nhất: xung nhị phân tốt nhất theo alpha/chu kỳ (liệt kê)")
    alphas = [0.5, 0.7, 0.8, 0.85, 0.86, 0.88, 0.9, 0.92, 0.93, 0.95]
    for period in (12, 16, 20, 24):
        res = lowpass_binary_best(period, alphas)
        for alpha in alphas:
            best, highs, rev_a, rev_b, both = res[alpha]
            print(f"P={period} alpha={alpha:.2f} best_max={best:+.4f}@{highs} "
                  f"dao_A={rev_a} dao_B={rev_b} dao_ca_hai={both}")

    table(10, "Witness dài + ngưỡng retention đảo chung")
    for copies in (1, 2, 10, 100):
        gain = lowpass_long_witness(copies)
        s = lowpass_scores_float(gain, 0.86)
        print(f"copies={copies:3d} P={len(gain):4d} alpha=0.86 S=({s[0]:+.6f},{s[1]:+.6f})")
    for name in ("A", "shared13"):
        gain_f = [float(x) for x in wits[name]]
        thr = lowpass_shared_threshold(gain_f, 0.86, 0.99)
        print(f"nguong dao chung witness {name}: alpha*={thr:.6f}")

    table(11, "Cặp tốc độ tổng quát: chứng chỉ dual vs liệt kê xung P=16")
    pts = binary_r_points(16)
    mu2 = float(MU) ** 2
    grid = [i / 20 for i in range(-18, 19)]
    stats = {}
    examples = {}
    for c1 in grid:
        if sum(speed_coeff(c1)) <= 0.2:
            continue
        x1, y1 = (v / sum(speed_coeff(c1)) for v in speed_coeff(c1))
        for c2 in grid:
            if sum(speed_coeff(c2)) <= 0.2:
                continue
            x2, y2 = (v / sum(speed_coeff(c2)) for v in speed_coeff(c2))
            min1 = min((x1 * r3 + y1 * r4) / mu2 for r3, r4 in pts)
            min2 = min((x2 * r3 + y2 * r4) / mu2 for r3, r4 in pts)
            shared = min(max((x1 * r3 + y1 * r4) / mu2,
                             (x2 * r3 + y2 * r4) / mu2) for r3, r4 in pts)
            kills = dual_kill(F(c1).limit_denominator(20), F(c2).limit_denominator(20))
            key = ("dual" if kills else "khong_dual",
                   "dao_rieng_ca_hai" if min1 < 0 and min2 < 0 else "khac",
                   "dao_chung_xung" if shared < 0 else "khong_dao_chung_xung")
            stats[key] = stats.get(key, 0) + 1
            examples.setdefault(key, (c1, c2, round(min1, 3), round(min2, 3),
                                      round(shared, 3), kills))
    for key in sorted(stats):
        print(f"{key}: {stats[key]} cap, vd c={examples[key]}")

    table(12, "Ba/bốn tốc độ cùng lúc (xung P=16, liệt kê)")
    for cosines in [(F(2, 3), F(-1, 3), F(-1, 2)),
                    (F(2, 3), F(-1, 3), F(4, 5)),
                    (F(2, 3), F(-1, 3), F(-1, 2), F(4, 5)),
                    (F(-4, 5), F(-1, 2), F(2, 3), F(4, 5))]:
        coeffs = []
        for c in cosines:
            a, b = speed_coeff(c)
            coeffs.append((a / (a + b), b / (a + b)))
        best = None
        arg = None
        for highs in combinations(range(16), 4):
            gain = pulse_gain(16, set(highs))
            r3, r4 = lag_product(gain, 3), lag_product(gain, 4)
            m = max((x * r3 + y * r4) / MU ** 2 for x, y in coeffs)
            if best is None or m < best:
                best, arg = m, highs
        print(f"cos={[str(c) for c in cosines]} best_max={best} ({float(best):.6f})@{arg}")

    table(13, "Mô phỏng frame pixel: pha/hướng/bước sóng/độ trễ/cửa sổ")
    adj = [1.0, 1.0] + [0.125] * 6
    for phase in (0.0, math.pi / 5, math.pi / 2):
        print(f"pha={phase:.3f} " +
              " ".join(f"{frame_score(adj, c, phase=phase)[0]:.10f}"
                       for c in (2 / 3, -1 / 3)))
    for direction in (1, -1):
        print(f"huong={direction:+d} " +
              " ".join(f"{frame_score(adj, c, direction=direction)[0]:.10f}"
                       for c in (2 / 3, -1 / 3)))
    for wl in (8, 12, 16, 24, 32):
        print(f"buoc_song={wl} " +
              " ".join(f"{frame_score(adj, c, wavelength=wl)[0]:.10f}"
                       for c in (2 / 3, -1 / 3)))
    for delays in ((1, 2), (2, 3), (3, 4), (4, 5), (3, 5)):
        print(f"do_tre={delays} " +
              " ".join(f"{frame_score(adj, c, delays=delays)[0]:+.6f}"
                       for c in (2 / 3, -1 / 3)))
    for frames in (7, 8, 13, 20, 56, 57, 100, 1000):
        print(f"cua_so={frames:4d} frame S_A={frame_score(adj, 2 / 3, frames=frames)[0]:.6f}")

    table(14, "Nhiễu gain + lệch trung bình/sàn của lịch tối ưu")
    for sigma in (0.01, 0.03, 0.05, 0.1, 0.2):
        med, p95, mn = jitter_trial(adj, sigma, trials=2000)
        print(f"sigma={sigma:.2f} trung_vi_max={med:.4f} p95={p95:.4f} min={mn:.4f}")
    base_gain = schedules()["adjacent_peaks"]
    for delta in (F(-1, 16), F(-1, 32), F(0), F(1, 32), F(1, 16)):
        gain = [min(F(1), max(F(0), g + delta)) for g in base_gain]
        s = scores(gain)
        print(f"dich_gain={float(delta):+.4f} mean={float(mean(gain)):.4f} "
              f"floor={float(min(gain)):.4f} S=({float(s[0]):+.4f},{float(s[1]):+.4f})")
    for scale in (F(1, 2), F(3, 4), F(1), F(5, 4)):
        gain = [g * scale for g in base_gain]
        s = scores(gain)
        print(f"nhan_gain={float(scale):.2f} mean={float(mean(gain)):.4f} "
              f"S=({float(s[0]):+.4f},{float(s[1]):+.4f})")

    table(15, "Ngân sách năng lượng lớp có dấu: minimax phổ theo variance")
    for period in (7, 8, 13, 14, 20):
        row = []
        for var in (F(49, 1024), F(98, 1024), F(147, 1024), F(196, 1024), F(294, 1024)):
            value, _ = spectral_minimax(period, var)
            row.append(f"V={float(var):.3f}:{value:+.4f}")
        print(f"P={period:2d} " + " ".join(row))
    print(f"can duong 72/121 = {float(BOUND):.6f}; nang luong khop E=67/256, "
          f"variance=147/1024={147 / 1024:.6f}")

    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")


if __name__ == "__main__":
    main()
