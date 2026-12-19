import math
import unittest
from fractions import Fraction as F

from contrast_lab.core import (
    BOUND, ENERGY, FLOOR, MU, attaining_gain, binary_enumeration,
    binary_r_points, circulant_independence, dual_kill, floor_mean_bound,
    frame_score, grid_enumeration, jitter_trial, lag_product,
    lowpass_binary_best, lowpass_long_witness, lowpass_score_exact,
    lowpass_scores_float, lowpass_shared_threshold, lowpass_witnesses,
    mean, pulse_gain, schedules, scores, sinusoid_best, sinusoid_scores,
    spectral_minimax, speed_coeff, speed_score, weighted_certificate,
)


class TestTwoDelay(unittest.TestCase):
    def test_schedules_mean_and_energy(self):
        for name, gain in schedules().items():
            self.assertEqual(mean(gain), MU, name)
        for name in ("delay_four", "delay_three", "adjacent_peaks"):
            self.assertEqual(lag_product(schedules()[name], 0), ENERGY, name)

    def test_paper_scores_exact(self):
        expected = {
            "constant": (F(1), F(1)),
            "delay_four": (F(-632, 1573), F(584, 143)),
            "delay_three": (F(2994, 1573), F(-534, 1573)),
            "adjacent_peaks": (BOUND, BOUND),
            "signed_blocks": (F(-760, 1089), F(-760, 1089)),
            "period_three": (F(4023, 1573), F(-1269, 1573)),
            "signed_period_seven": (F(459, 484), F(459, 484)),
        }
        for name, exp in expected.items():
            self.assertEqual(scores(schedules()[name]), exp, name)

    def test_individual_reversals(self):
        self.assertLess(scores(schedules()["delay_four"])[0], 0)
        self.assertLess(scores(schedules()["delay_three"])[1], 0)
        self.assertLess(max(scores(schedules()["signed_blocks"])), 0)

    def test_certificate(self):
        w, c3, c4, r_min, bound = weighted_certificate()
        self.assertEqual(w, (F(5, 12), F(7, 12)))
        self.assertEqual(c3, 0)
        self.assertEqual(c4, 1)
        self.assertEqual(r_min, F(9, 128))
        self.assertEqual(bound, BOUND)

    def test_floor_mean_bound(self):
        self.assertEqual(floor_mean_bound(FLOOR, MU), BOUND)
        self.assertEqual(floor_mean_bound(F(0), MU), 0)
        self.assertEqual(floor_mean_bound(MU, MU), 1)

    def test_binary_enumeration_small(self):
        r8 = binary_enumeration(8)
        self.assertEqual(r8["total"], 28)
        self.assertEqual(r8["best_max"], BOUND)
        self.assertEqual(r8["both"], 0)
        self.assertGreater(r8["rev_a"], 0)
        self.assertGreater(r8["rev_b"], 0)
        r12 = binary_enumeration(12)
        self.assertEqual(r12["best_max"], BOUND)
        self.assertEqual(r12["both"], 0)

    def test_grid_enumeration_period8(self):
        r = grid_enumeration(8, 8)
        self.assertEqual(r["best_max"], BOUND)
        self.assertGreater(r["total"], 100000)
        self.assertGreater(r["n_minimisers"], 100)

    def test_attaining_periods(self):
        for period in range(6, 21):
            gain = attaining_gain(period)
            self.assertIsNotNone(gain, period)
            self.assertEqual(mean(gain), MU)
            self.assertEqual(scores(gain), (BOUND, BOUND), period)
            self.assertGreaterEqual(min(gain), FLOOR)
            self.assertLessEqual(max(gain), 1)

    def test_circulant_independence_values(self):
        self.assertEqual(circulant_independence(5)[0], 1)
        self.assertEqual(circulant_independence(8)[0], 3)
        self.assertEqual(circulant_independence(14)[0], 6)


class TestSignedAndSinusoid(unittest.TestCase):
    def test_spectral_period7_negative(self):
        value, _ = spectral_minimax(7)
        expected = 1 - 147 / 121 * math.cos(math.pi / 7)
        self.assertAlmostEqual(value, expected, places=12)
        self.assertLess(value, 0)

    def test_spectral_period8_sharp(self):
        value, _ = spectral_minimax(8)
        expected = (1028 - 588 * math.sqrt(2)) / 2057
        self.assertAlmostEqual(value, expected, places=12)
        self.assertGreater(value, 0)

    def test_spectral_multiples_of_seven(self):
        v7, _ = spectral_minimax(7)
        for period in (14, 21, 28):
            self.assertAlmostEqual(spectral_minimax(period)[0], v7, places=12)

    def test_sinusoid_cannot_reverse(self):
        best, best_max = sinusoid_best(7 / 32, steps=4000)
        self.assertGreater(best[0][0], 0.5)
        self.assertGreater(best[1][0], 0.35)
        self.assertGreater(best_max[0], 0.8)

    def test_sinusoid_period7_signed_energy(self):
        # Biên độ khớp năng lượng: a^2 = 49*6/32^2, điểm chung âm.
        amp = 7 * math.sqrt(6) / 32
        s = sinusoid_scores(1 / 7, amp)
        self.assertAlmostEqual(s[0], s[1], places=12)
        self.assertLess(s[0], 0)


class TestLowpass(unittest.TestCase):
    def test_exact_witnesses_alpha_086(self):
        w = lowpass_witnesses()
        alpha = F(43, 50)
        sa = [lowpass_score_exact(w["A"], alpha, c) for c in (F(2, 3), F(-1, 3))]
        sb = [lowpass_score_exact(w["B"], alpha, c) for c in (F(2, 3), F(-1, 3))]
        self.assertLess(sa[0], 0)
        self.assertGreater(sa[1], 0)
        self.assertGreater(sb[0], 0)
        self.assertLess(sb[1], 0)

    def test_shared_witness_alpha_095(self):
        w = lowpass_witnesses()
        s = [lowpass_score_exact(w["shared13"], F(19, 20), c)
             for c in (F(2, 3), F(-1, 3))]
        self.assertLess(max(s), 0)

    def test_constant_gain_score_one(self):
        for alpha in (F(1, 2), F(43, 50), F(19, 20)):
            for c in (F(2, 3), F(-1, 3)):
                self.assertEqual(
                    lowpass_score_exact([MU] * 8, alpha, c), 1)

    def test_float_matches_exact(self):
        w = lowpass_witnesses()
        gain_f = [float(x) for x in w["A"]]
        exact = [float(lowpass_score_exact(w["A"], F(43, 50), c))
                 for c in (F(2, 3), F(-1, 3))]
        approx = lowpass_scores_float(gain_f, 0.86)
        for a, b in zip(exact, approx):
            self.assertAlmostEqual(a, b, places=10)

    def test_long_witness(self):
        s = lowpass_scores_float(lowpass_long_witness(10), 0.86)
        self.assertLess(s[0], 0)
        self.assertGreater(s[1], 0.88)

    def test_binary_best_no_shared_at_086(self):
        r = lowpass_binary_best(12, [0.86, 0.95])
        self.assertGreater(r[0.86][0], 0)
        self.assertEqual(r[0.86][4], 0)

    def test_shared_threshold_witness_a(self):
        w = lowpass_witnesses()
        gain_f = [float(x) for x in w["A"]]
        thr = lowpass_shared_threshold(gain_f, 0.86, 0.95)
        self.assertGreater(thr, 0.89)
        self.assertLess(thr, 0.90)


class TestGeneralSpeedsAndFrames(unittest.TestCase):
    def test_speed_coeff_paper(self):
        self.assertEqual(speed_coeff(F(2, 3)), (F(7, 9), F(-8, 27)))
        self.assertEqual(speed_coeff(F(-1, 3)), (F(-5, 9), F(28, 27)))
        gain = schedules()["adjacent_peaks"]
        self.assertEqual(speed_score(gain, F(2, 3)), BOUND)
        self.assertEqual(speed_score(gain, F(-1, 3)), BOUND)

    def test_dual_kill_paper_pair(self):
        kills = dual_kill(F(2, 3), F(-1, 3))
        self.assertIn((3, F(5, 12)), kills)

    def test_r_equal_floor_any_speed(self):
        # R_3 = R_4 = 9/128 thì mọi tốc độ cho đúng cận.
        gain = attaining_gain(11)
        for c in (F(-4, 5), F(-1, 2), F(0), F(1, 2), F(4, 5)):
            if sum(speed_coeff(c)) != 0:
                self.assertEqual(speed_score(gain, c), BOUND)

    def test_binary_r_points(self):
        pts = binary_r_points(8)
        self.assertEqual(len(pts), 28)
        self.assertTrue(all(r3 >= 9 / 128 - 1e-12 and r4 >= 9 / 128 - 1e-12
                            for r3, r4 in pts))

    def test_frame_matches_analytic(self):
        gain = [1.0, 1.0] + [0.125] * 6
        for c in (2 / 3, -1 / 3):
            value, base = frame_score(gain, c)
            self.assertGreater(base, 0)
            self.assertAlmostEqual(value, float(BOUND), places=10)

    def test_frame_direction_and_stationary(self):
        gain = [1.0, 0.125, 0.125, 0.125, 1.0, 0.125, 0.125, 0.125]
        value, base = frame_score(gain, 2 / 3, direction=-1)
        self.assertLess(base, 0)
        self.assertAlmostEqual(value, -632 / 1573, places=9)

    def test_jitter_degrades(self):
        gain = [1.0, 1.0] + [0.125] * 6
        med_small, _, _ = jitter_trial(gain, 0.01, trials=500)
        med_big, p95_big, _ = jitter_trial(gain, 0.1, trials=500)
        self.assertGreater(med_big, med_small)
        self.assertGreater(p95_big, med_big)


if __name__ == "__main__":
    unittest.main()
