"""Mô phỏng chính xác điều biến tương phản đảo dấu detector chuyển động hai tốc độ.

Mô hình (theo arXiv:2612.27825): gain tương phản tuần hoàn g[t] thuộc [1/8, 1],
trung bình cố định mu = 11/32, dùng chung cho hai grating trôi phải có
cos(tần số thời gian) lần lượt 2/3 (cảnh A) và -1/3 (cảnh B). Detector tương
quan hai độ trễ (3 và 4 frame) cho đáp ứng chuẩn hoá chỉ phụ thuộc tự tương
quan của gain ở hai lag đó:

    R_d = mean_t g[t] * g[t-d]
    S_A = (21 R_3 - 8 R_4) / (13 mu^2)
    S_B = (-15 R_3 + 28 R_4) / (13 mu^2)

Gain hằng cho S = 1 (đúng hướng phải); S < 0 là đảo dấu ước lượng.
Mọi tính toán chính dùng Fraction; bản float chỉ dùng cho quét lưới/nhiễu.
Thư viện chuẩn thuần.
"""

import cmath
import math
import random
from fractions import Fraction as F
from itertools import combinations

MU = F(11, 32)
FLOOR = F(1, 8)
CEIL = F(1)
BOUND = F(72, 121)
ENERGY = F(67, 256)          # mean-square của các lịch xung / sinusoid khớp năng lượng
COSINES = (F(2, 3), F(-1, 3))
# Hệ số (lag3, lag4) đã chuẩn hoá của hai cảnh, trước khi chia mu^2.
COEFF = ((F(21, 13), F(-8, 13)), (F(-15, 13), F(28, 13)))


# ---------------------------------------------------------------- gain cơ bản

def lag_product(gain, lag):
    """R_lag = mean_t g[t] g[t-lag], chính xác với Fraction."""
    p = len(gain)
    return sum(v * gain[(t - lag) % p] for t, v in enumerate(gain)) / p


def mean(gain):
    return sum(gain) / len(gain)


def scores(gain):
    """(S_A, S_B) chính xác."""
    r3, r4 = lag_product(gain, 3), lag_product(gain, 4)
    return tuple((a * r3 + b * r4) / MU ** 2 for a, b in COEFF)


def pulse_gain(period, highs, floor=FLOOR, ceil=CEIL):
    return [ceil if t in highs else floor for t in range(period)]


def schedules():
    """Các lịch chuẩn của bài báo (chu kỳ 8 trừ sinusoid chu kỳ 7 dạng float)."""
    return {
        "constant": [MU] * 8,
        "delay_four": pulse_gain(8, {0, 4}),
        "delay_three": pulse_gain(8, {0, 3}),
        "adjacent_peaks": pulse_gain(8, {0, 1}),
        "signed_blocks": [F(-1)] * 2 + [F(19, 24)] * 6,
        "period_three": [F(25, 32), FLOOR, FLOOR],
        "signed_period_seven": [F(-1, 8)] + [F(27, 64)] * 6,
    }


def weighted_certificate():
    """Tổ hợp lồi (5/12) S_A + (7/12) S_B = R_4 / mu^2, và R_4 >= 9/128.

    Viết g = b + h với h >= 0: R_d = 2 b mu - b^2 + mean h[t] h[t-d]
    >= 2 b mu - b^2. Với b = 1/8, mu = 11/32 cho cận 72/121.
    Trả (trọng số, hệ số lag3, hệ số lag4, cận R, cận điểm).
    """
    w = (F(5, 12), F(7, 12))
    c3 = sum(wi * c[0] for wi, c in zip(w, COEFF))
    c4 = sum(wi * c[1] for wi, c in zip(w, COEFF))
    r_min = 2 * FLOOR * MU - FLOOR ** 2
    return w, c3, c4, r_min, r_min / MU ** 2


def floor_mean_bound(floor, mu):
    """Cận dưới của max(S_A, S_B) theo sàn/trung bình: 1 - (1 - b/mu)^2."""
    return 1 - (1 - floor / mu) ** 2


# ------------------------------------------------- liệt kê xung nhị phân/grid

def _overlap(highs, period, lag):
    hs = set(highs)
    return sum((i - lag) % period in hs for i in highs)


def binary_scores_from_overlaps(period, ov3, ov4):
    """Điểm của lịch xung {1/8, 1} từ số chồng lấp ở lag 3/4.

    R_d = (2 b mu - b^2) + (1-b)^2 * overlap_d / P, với mu cố định nên
    tỉ lệ điểm cao phải là 1/4 (period chia hết cho 4).
    """
    base = 2 * FLOOR * MU - FLOOR ** 2
    amp = (1 - FLOOR) ** 2
    r3 = base + amp * F(ov3, period)
    r4 = base + amp * F(ov4, period)
    return tuple((a * r3 + b * r4) / MU ** 2 for a, b in COEFF)


def binary_enumeration(period):
    """Liệt kê mọi lịch xung nhị phân (đúng period/4 điểm cao).

    Trả dict: số lịch, min của max(S_A,S_B), số lịch đạt min, ví dụ đạt min,
    số lịch đảo riêng A / riêng B / cả hai, min từng cảnh.
    """
    assert period % 4 == 0
    best = None
    argmins = []
    rev = [0, 0]
    both = 0
    min_scene = [None, None]
    total = 0
    for highs in combinations(range(period), period // 4):
        total += 1
        s = binary_scores_from_overlaps(
            period, _overlap(highs, period, 3), _overlap(highs, period, 4))
        for j in range(2):
            if s[j] < 0:
                rev[j] += 1
            if min_scene[j] is None or s[j] < min_scene[j]:
                min_scene[j] = s[j]
        if s[0] < 0 and s[1] < 0:
            both += 1
        m = max(s)
        if best is None or m < best:
            best, argmins = m, [highs]
        elif m == best:
            argmins.append(highs)
    return {"period": period, "total": total, "best_max": best,
            "n_minimisers": len(argmins), "example": argmins[0],
            "rev_a": rev[0], "rev_b": rev[1], "both": both,
            "min_a": min_scene[0], "min_b": min_scene[1]}


def grid_enumeration(period=8, step_denominator=8):
    """Liệt kê mọi gain chu kỳ `period` trên lưới bội của 1/step_denominator
    trong [1/8, 1] có trung bình đúng mu. Chỉ khả thi ở period nhỏ."""
    lo = step_denominator // 8
    hi = step_denominator
    target = MU * period * step_denominator
    assert target.denominator == 1
    target = int(target)
    sols = []

    def rec(i, rem, cur):
        if i == period:
            if rem == 0:
                sols.append(tuple(cur))
            return
        left = period - i - 1
        for v in range(lo, hi + 1):
            if lo * left <= rem - v <= hi * left:
                cur.append(v)
                rec(i + 1, rem - v, cur)
                cur.pop()

    rec(0, target, [])
    best = None
    n_min = 0
    example = None
    for s in sols:
        gain = [F(v, step_denominator) for v in s]
        m = max(scores(gain))
        if best is None or m < best:
            best, n_min, example = m, 1, s
        elif m == best:
            n_min += 1
    return {"total": len(sols), "best_max": best, "n_minimisers": n_min,
            "example": example}


# ------------------------------------------- đạt cận theo chu kỳ (tập độc lập)

def circulant_independence(period, distances=(3, 4)):
    """Số độc lập của đồ thị circulant C(period; distances) bằng DP mặt nạ.

    Đạt cận 72/121 cần h[t] h[t-3] = h[t] h[t-4] = 0 mọi t (tức R_3 = R_4 =
    9/128) và mean h = 7/32 với h <= 7/8, nên cần tập hỗ trợ độc lập cỡ
    >= period/4. Trả (alpha, một tập hỗ trợ cực đại).
    """
    width = max(distances)
    # DP trên vòng: cố định mặt nạ `width` bit đầu, chạy tiếp, kiểm tra khép vòng.
    best = -1
    best_bits = None
    for head in range(1 << width):
        bits = [(head >> i) & 1 for i in range(width)]
        if any(bits[i] and i + d < width and bits[i + d]
               for i in range(width) for d in distances):
            continue
        # dp[tuple width bit gần nhất theo thứ tự thời gian] = (số 1, dãy bit)
        dp = {tuple(bits): (sum(bits), bits)}
        for _ in range(width, period):
            ndp = {}
            for tail, (cnt, seq) in dp.items():
                for bit in (0, 1):
                    if bit and any(tail[width - d] for d in distances):
                        continue
                    ntail = tail[1:] + (bit,)
                    val = (cnt + bit, seq + [bit])
                    if ntail not in ndp or val[0] > ndp[ntail][0]:
                        ndp[ntail] = val
            dp = ndp
            if not dp:
                break
        for cnt, seq in dp.values():
            if len(seq) != period:
                continue
            if any(seq[i] and seq[(i + d) % period]
                   for i in range(period) for d in distances):
                continue
            if cnt > best:
                best = cnt
                best_bits = seq
    support = [i for i, b in enumerate(best_bits) if b] if best_bits else []
    return best, support


def attaining_gain(period):
    """Gain đạt đúng cận 72/121 ở chu kỳ cho trước, hoặc None nếu không thể
    bằng dạng hỗ trợ độc lập (alpha < period/4)."""
    alpha, support = circulant_independence(period)
    if alpha * 4 < period or alpha == 0:
        return None
    h = (MU - FLOOR) * period / alpha
    if h > 1 - FLOOR:
        return None
    return [FLOOR + h if t in support else FLOOR for t in range(period)]


# ------------------------------------------------------------- lớp có dấu

def spectral_minimax(period, variance=F(147, 1024)):
    """Minimax phổ của lớp có dấu: mean mu, mean-square <= mu^2 + variance,
    bỏ qua trần điểm |g| <= 1 (kiểm tra riêng ở ca sắc của bài báo).

    Điểm = 1 + (1/mu^2) * sum_k w_k * slope_k với w_k >= 0, sum w_k = variance,
    slope theo bin DFT. Bài toán rút về bao lồi của các điểm slope hai cảnh:
    tối ưu ở một bin hoặc giao điểm hai bin nơi hai điểm bằng nhau.
    Trả (giá trị minimax, mô tả phân bổ).
    """
    mu = float(MU)
    var = float(variance)
    bins = []
    seen = set()
    for k in range(1, period):
        if k in seen:
            continue
        seen.add(k)
        seen.add(period - k)
        c3 = math.cos(2 * math.pi * k * 3 / period)
        c4 = math.cos(2 * math.pi * k * 4 / period)
        bins.append((k, (21 * c3 - 8 * c4) / 13, (-15 * c3 + 28 * c4) / 13))
    cand = [(max(x, y), f"bin {k}") for k, x, y in bins]
    for (k1, x1, y1), (k2, x2, y2) in combinations(bins, 2):
        d = (x1 - y1) - (x2 - y2)
        if abs(d) < 1e-12:
            continue
        lam = -(x2 - y2) / d
        if 0 <= lam <= 1:
            cand.append((lam * x1 + (1 - lam) * x2,
                         f"bins {k1}/{k2} lam={lam:.3f}"))
    slope, desc = min(cand)
    return 1 + var / mu ** 2 * slope, desc


def sinusoid_scores(freq, amplitude):
    """Điểm của gain mu + a cos(2 pi f t) (không cắt): R_d = mu^2 + a^2/2 cos(2 pi f d)."""
    mu = float(MU)
    r3 = mu ** 2 + amplitude ** 2 / 2 * math.cos(2 * math.pi * freq * 3)
    r4 = mu ** 2 + amplitude ** 2 / 2 * math.cos(2 * math.pi * freq * 4)
    return ((21 * r3 - 8 * r4) / (13 * mu ** 2),
            (-15 * r3 + 28 * r4) / (13 * mu ** 2))


def sinusoid_best(amplitude, steps=20000):
    """Quét tần số tìm min từng cảnh và min của max, ở biên độ cho trước."""
    best = [None, None]
    best_max = None
    for i in range(steps + 1):
        f = 0.5 * i / steps
        s = sinusoid_scores(f, amplitude)
        for j in range(2):
            if best[j] is None or s[j] < best[j][0]:
                best[j] = (s[j], f)
        if best_max is None or max(s) < best_max[0]:
            best_max = (max(s), f)
    return best, best_max


# ------------------------------------------------------- lọc bậc nhất (lowpass)

def lowpass_score_exact(gain, alpha, cosine):
    """Điểm detector lọc bậc nhất (retention alpha) chính xác bằng Fraction.

    S = ((1 - 2 alpha c + alpha^2) / mu^2) *
        sum_{lag>=1} alpha^(lag-1) U_{lag-1}(c) R_lag,
    U là Chebyshev loại hai (sin(lag w)/sin w, c = cos w). Tổng vô hạn trên
    gain tuần hoàn khép bằng chuỗi hình học trong vành s + i t sin(w).
    """
    period = len(gain)
    sin2 = 1 - cosine ** 2

    def mul(v, w):
        return (v[0] * w[0] - sin2 * v[1] * w[1], v[0] * w[1] + v[1] * w[0])

    step = (alpha * cosine, alpha)
    phase = (F(1), F(0))
    num = [F(0), F(0)]
    for lag in range(1, period + 1):
        phase = mul(phase, step)
        corr = lag_product(gain, lag)
        num[0] += corr * phase[0]
        num[1] += corr * phase[1]
    conj = (1 - phase[0], phase[1])
    norm = conj[0] ** 2 + sin2 * conj[1] ** 2
    scale = (1 - 2 * alpha * cosine + alpha ** 2) / (alpha * MU ** 2)
    return scale * mul(tuple(num), conj)[1] / norm


def lowpass_scores_float(gain, alpha, cosines=(2 / 3, -1 / 3)):
    """Bản float nhanh của lowpass_score_exact (gain float, mean phải là mu)."""
    mu = float(MU)
    period = len(gain)
    corr = [sum(v * gain[(t - d) % period] for t, v in enumerate(gain)) / period
            for d in range(period)]
    out = []
    for c in cosines:
        w = math.acos(c)
        z = alpha * cmath.exp(1j * w)
        s = sum(corr[lag % period] * z ** lag
                for lag in range(1, period + 1)) / (1 - z ** period)
        out.append((1 - 2 * alpha * c + alpha ** 2) / mu ** 2
                   * (s.imag / (alpha * math.sin(w))))
    return out


def lowpass_witnesses():
    """Ba witness của bài báo: đảo riêng A, đảo riêng B, đảo chung ở alpha cao."""
    def block(period, highs):
        return [F(1) if t in highs else FLOOR for t in range(period)]

    gain_a = 10 * block(6, {3}) + 4 * block(19, {3, 4, 9, 10, 15, 16})
    gain_b = [F(25, 32), FLOOR, FLOOR]
    gain_shared = block(13, {0, 6, 12})
    gain_shared[7] = MU
    return {"A": gain_a, "B": gain_b, "shared13": gain_shared}


def lowpass_long_witness(copies):
    """Witness dài của bài báo: copies lần (3 khối 6 + 2 khối 13)."""
    def block(period, highs):
        return [1.0 if t in highs else 0.125 for t in range(period)]

    return (3 * copies) * block(6, {1}) + (2 * copies) * block(13, {1, 2, 7, 8})


def lowpass_binary_best(period, alphas):
    """Với mỗi alpha, lịch xung nhị phân tốt nhất (min max) ở chu kỳ cho trước,
    liệt kê toàn bộ. Điểm tuyến tính theo vector chồng lấp nên một lượt liệt
    kê phục vụ mọi alpha. Trả {alpha: (best_max, highs, rev_a, rev_b, both)}.
    """
    # Hệ số tuyến tính: score = const + sum_lag coeff[lag] * overlap[lag]
    base = float(2 * FLOOR * MU - FLOOR ** 2)
    amp = float((1 - FLOOR) ** 2) / period
    models = {}
    for alpha in alphas:
        per_scene = []
        for c in (2 / 3, -1 / 3):
            def evaluate(corr, alpha=alpha, c=c):
                mu = float(MU)
                w = math.acos(c)
                z = alpha * cmath.exp(1j * w)
                s = sum(corr[lag % period] * z ** lag
                        for lag in range(1, period + 1)) / (1 - z ** period)
                return ((1 - 2 * alpha * c + alpha ** 2) / mu ** 2
                        * (s.imag / (alpha * math.sin(w))))

            const = evaluate([base] * period)
            coeff = [evaluate([amp if d == r else 0.0 for d in range(period)])
                     for r in range(period)]
            per_scene.append((const, coeff))
        models[alpha] = per_scene
    results = {a: [None, None, 0, 0, 0] for a in alphas}
    full = (1 << period) - 1
    for highs in combinations(range(period), period // 4):
        mask = sum(1 << i for i in highs)
        ov = []
        rotated = mask
        for _lag in range(period):
            ov.append((mask & rotated).bit_count())
            rotated = ((rotated << 1) | (rotated >> (period - 1))) & full
        for alpha in alphas:
            s = [const + sum(cf[l] * ov[l] for l in range(period))
                 for const, cf in models[alpha]]
            r = results[alpha]
            if s[0] < 0:
                r[2] += 1
            if s[1] < 0:
                r[3] += 1
            if max(s) < 0:
                r[4] += 1
            if r[0] is None or max(s) < r[0]:
                r[0], r[1] = max(s), highs
    return {a: tuple(r) for a, r in results.items()}


def lowpass_shared_threshold(gain_float, lo, hi, tol=1e-12):
    """Ngưỡng retention nơi witness bắt đầu đảo cả hai cảnh (chia đôi)."""
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if max(lowpass_scores_float(gain_float, mid)) < 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# ------------------------------------------------------------ tốc độ tổng quát

def speed_coeff(cosine):
    """Hệ số (lag3, lag4) chưa chuẩn hoá của một tốc độ: (sin3w, sin4w)/sin w
    với c = cos w. Điểm = (a R_3 + b R_4) / ((a+b) mu^2)."""
    a = 4 * cosine ** 2 - 1
    b = 4 * cosine * (2 * cosine ** 2 - 1)
    return a, b


def speed_score(gain, cosine):
    a, b = speed_coeff(cosine)
    return (a * lag_product(gain, 3) + b * lag_product(gain, 4)) / ((a + b) * MU ** 2)


def dual_kill(c1, c2):
    """Có tổ hợp lồi của hai điểm triệt tiêu hệ số một lag không?

    Nếu có, tổ hợp bằng R_lag còn lại / mu^2 >= 72/121 nên đảo chung bị loại
    với mọi gain dương. Trả danh sách (lag bị triệt, trọng số cảnh 1).
    """
    def norm(c):
        a, b = speed_coeff(c)
        return a / (a + b), b / (a + b)

    x1, y1 = norm(c1)
    x2, y2 = norm(c2)
    out = []
    if x1 != x2:
        w = -x2 / (x1 - x2)
        if 0 <= w <= 1:
            out.append((3, w))
    if y1 != y2:
        w = -y2 / (y1 - y2)
        if 0 <= w <= 1:
            out.append((4, w))
    return out


def binary_r_points(period=16):
    """Tập (R_3, R_4) đạt được bởi lịch xung nhị phân — oracle cho quét cặp tốc độ."""
    pts = []
    for highs in combinations(range(period), period // 4):
        gain = pulse_gain(period, set(highs))
        pts.append((float(lag_product(gain, 3)), float(lag_product(gain, 4))))
    return pts


# ------------------------------------------------------------ mô phỏng frame

def frame_score(gain, cosine, phase=0.0, direction=1, frames=56, width=80,
                wavelength=16, delays=(3, 4)):
    """Mô phỏng pixel: grating cos, detector tương quan hai độ trễ, chuẩn hoá
    theo gain hằng mu. Trả (điểm, đáp ứng gốc của gain hằng)."""
    mu = float(MU)
    k = 2 * math.pi / wavelength
    omega = direction * math.acos(cosine)
    past = max(delays)

    def response(g):
        movie = [[0.5 + 3 / 8 * g[t % len(g)] * math.cos(k * x - omega * t + phase)
                  for x in range(width)] for t in range(-past, frames)]
        total = 0.0
        for t in range(past, len(movie)):
            now = movie[t]
            for d in delays:
                old = movie[t - d]
                total += math.fsum(old[x] * now[(x + 1) % width]
                                   - now[x] * old[(x + 1) % width]
                                   for x in range(width))
        return total / (frames * width)

    base = response([mu])
    return response(gain) / base, base


def jitter_trial(gain, sigma, trials=2000, seed=7):
    """Nhiễu Gaussian cộng vào gain tối ưu, cắt [1/8,1], khôi phục trung bình
    bằng dịch lặp. Trả (trung vị, phân vị 95, min) của max(S_A, S_B)."""
    rng = random.Random(seed)
    mu = float(MU)
    vals = []
    for _ in range(trials):
        h = [min(1.0, max(0.125, x + rng.gauss(0, sigma))) for x in gain]
        for _ in range(30):
            d = mu - sum(h) / len(h)
            if abs(d) < 1e-12:
                break
            h = [min(1.0, max(0.125, x + d)) for x in h]
        r3 = sum(v * h[(t - 3) % len(h)] for t, v in enumerate(h)) / len(h)
        r4 = sum(v * h[(t - 4) % len(h)] for t, v in enumerate(h)) / len(h)
        s_a = (21 * r3 - 8 * r4) / (13 * mu ** 2)
        s_b = (-15 * r3 + 28 * r4) / (13 * mu ** 2)
        vals.append(max(s_a, s_b))
    vals.sort()
    return vals[len(vals) // 2], vals[int(len(vals) * 0.95)], vals[0]
