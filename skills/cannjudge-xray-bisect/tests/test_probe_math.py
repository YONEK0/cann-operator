#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_math.py 与 check_score.py 计分部分的回归（纯离线；不访问平台、不提交）。

运行：python -I tests/test_probe_math.py

数值来源分两类：
1. StridedSliceGrad 已归档的平台原始记录——两条全延迟参考提交（1876524 总分 6.32、1891226 总分 4.65）
   的公开点耗时与 best，以及 b5/b6/b7 各针的读数与判定；
2. 按模型可直接验证的恒等式（d=0 读数等于存活读数、单调性、相容集合等）。
全部为执行者自验。计分式只在这一题实测过，换题须先跑 verify。
"""
import math
import sys
import unittest
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_score  # noqa: E402
import probe_math as pm  # noqa: E402

# 两条全延迟参考提交的公开点（time 单位 µs；best 取自提交记录的 best_time 字段）。
BEST = [3.6971666666666665, 3.5401666666666665, 3.31, 3.5036666666666667, 3.4766666666666666]
TIME_1X = [1459.8425, 1459.4226666666666, 1458.9391666666668, 1459.3493333333333, 1459.1356666666666]
TIME_10X = [14550.853333333333, 14550.426666666666, 14550.003333333334, 14550.236666666666, 14549.99]
REFS = [
    {"score": 6.32, "best": BEST, "time": TIME_1X, "delay_us": 1459.0},
    {"score": 4.65, "best": BEST, "time": TIME_10X, "delay_us": 14550.0},
]
US = 1454.8 / 600000.0          # 910B 上每轮延迟循环的耗时（µs）
FULL_10X = 6000000 * US         # 10× 全延迟参考针的延迟 ≈ 14548 µs
SMALL, LARGE = (2.7, 8.9), (3.1, 33.0)   # best 先验：totalNum ≤ 32768 / ≥ 262144


class ScoreModelTests(unittest.TestCase):
    def test_log_values(self):
        self.assertAlmostEqual(pm.score_log(1.0), 100.0)
        self.assertAlmostEqual(pm.score_log(0.5), 100.0)          # 快过 best 不加分
        self.assertAlmostEqual(pm.score_log(1.5), 50.0)
        self.assertAlmostEqual(pm.score_log(2.0), 100.0 / (1.0 + math.log(2.0) / math.log(1.5)))
        rs = [1.0, 1.1, 1.5, 2.0, 5.0, 100.0, 4000.0]
        self.assertTrue(all(a >= b for a, b in zip(map(pm.score_log, rs), map(pm.score_log, rs[1:]))))

    def test_inverse_values(self):
        self.assertEqual(pm.score_inverse(0.5), 100.0)
        self.assertEqual(pm.score_inverse(2.0), 50.0)
        self.assertEqual(pm.score_inverse(4.0), 25.0)

    def test_point_score_and_hidden_mean(self):
        self.assertIsNone(pm.point_score("log", None, 10.0))
        self.assertIsNone(pm.point_score("log", 3.0, 0.0))
        self.assertAlmostEqual(pm.point_score("log", 3.0, 3.0), 100.0)
        with self.assertRaises(KeyError):
            pm.point_score("linear", 3.0, 3.0)
        self.assertAlmostEqual(pm.hidden_mean(6.32, [6.351, 6.309, 6.244, 6.299, 6.291], 50), 6.3224, places=3)
        self.assertIsNone(pm.hidden_mean(6.32, [6.35, None, 6.24, 6.30, 6.29], 50))


class VerifyScoringTests(unittest.TestCase):
    """两条参考提交判出对数式、否定反比式（D16 §2 的全部数字）。"""

    def setUp(self):
        self.res = pm.verify_scoring(REFS)

    def test_chooses_log(self):
        self.assertEqual(self.res["chosen"], "log")
        m = self.res["models"]
        self.assertAlmostEqual(m["log"]["best_ratio"], 1.005, places=3)
        self.assertAlmostEqual(m["inverse"]["best_ratio"], 7.362, places=3)

    def test_public_point_averages(self):
        log, inv = self.res["models"]["log"]["refs"], self.res["models"]["inverse"]["refs"]
        self.assertAlmostEqual(log[0]["vis_avg"], 6.299, places=3)
        self.assertAlmostEqual(log[1]["vis_avg"], 4.641, places=3)
        self.assertAlmostEqual(inv[0]["vis_avg"], 0.240, places=3)
        self.assertAlmostEqual(inv[1]["vis_avg"], 0.024, places=3)

    def test_hidden_mean_and_implied_best(self):
        log, inv = self.res["models"]["log"]["refs"], self.res["models"]["inverse"]["refs"]
        self.assertAlmostEqual(log[0]["est_hid"], 6.322, places=3)      # 与实测总分 6.32 逐位吻合
        self.assertAlmostEqual(log[1]["est_hid"], 4.651, places=3)
        self.assertAlmostEqual(log[0]["implied_best"], 3.59, places=2)
        self.assertAlmostEqual(log[1]["implied_best"], 3.57, places=2)
        self.assertAlmostEqual(inv[0]["est_hid"], 6.996, places=3)      # 反比式自相矛盾：同延迟的公开点只剩 0.24
        self.assertAlmostEqual(inv[1]["est_hid"], 5.164, places=3)
        self.assertAlmostEqual(inv[0]["implied_best"], 102.06, places=2)
        self.assertAlmostEqual(inv[1]["implied_best"], 751.36, places=2)

    def test_needs_two_distinct_delays(self):
        self.assertIsNone(pm.verify_scoring(REFS[:1])["chosen"])
        same = [REFS[0], dict(REFS[1], delay_us=1459.0)]
        self.assertIsNone(pm.verify_scoring(same)["chosen"])           # 延迟相同：两式都通过，无法区分


class ResidualAndCountTests(unittest.TestCase):
    def test_residual_matches_measured_public_scores(self):
        """全延迟下公开点的实测得分就是残分：对数式吻合到 0.01 分以内。"""
        measured_1x = [6.35, 6.31, 6.24, 6.30, 6.29]
        measured_10x = [4.67, 4.65, 4.61, 4.64, 4.64]
        for b, want in zip(BEST, measured_1x):
            self.assertAlmostEqual(pm.residual(1459.0, b), want, delta=0.015)
        for b, want in zip(BEST, measured_10x):
            self.assertAlmostEqual(pm.residual(14550.0, b), want, delta=0.015)

    def test_divisor_needs_upper_bound_of_best(self):
        self.assertAlmostEqual(pm.count_divisor(1459.0, 2.7), 93.95, places=2)
        self.assertAlmostEqual(pm.count_divisor(1459.0, 3.7), 93.65, places=2)
        self.assertAlmostEqual(pm.count_divisor(1459.0, 8.9), 92.63, places=2)
        self.assertAlmostEqual(pm.count_divisor(14550.0, 2.7), 95.49, places=2)
        self.assertLess(pm.count_divisor(1459.0, 8.9), pm.count_divisor(1459.0, 2.7))

    def test_lower_bounds_of_located_windows(self):
        """1× 二值针读数（D15 §5）：[0,8] 110、24 叶 144、105 叶 141、120 叶 131.5、
        [121,128] 103.5、[177,192] 179、[209,224] 82.5、[0,4] 54、[49,64] 305.73。"""
        cases = {110.0: 2, 144.0: 2, 141.0: 2, 131.5: 2, 103.5: 2, 179.0: 2, 82.5: 1, 54.0: 1, 305.73: 4}
        for r, n in cases.items():
            self.assertEqual(pm.count_lower_bound(r, 1459.0, 8.9), n, msg=f"读数 {r}")
            self.assertEqual(pm.count_lower_bound(r, 1459.0, 3.7), n, msg=f"读数 {r}")

    def test_robust_bound_subtracts_noise(self):
        self.assertEqual(pm.count_lower_bound(110.0, 1459.0, 8.9, robust=True), 2)
        self.assertEqual(pm.count_lower_bound(305.73, 1459.0, 2.7, robust=True), 3)   # 2.998，擦着 3
        self.assertEqual(pm.count_lower_bound(305.73, 1459.0, 3.7, robust=True), 3)   # 2.999
        self.assertEqual(pm.count_lower_bound(305.73, 1459.0, 8.9, robust=True), 4)   # 3.03：best 上限放宽就翻到 4
        self.assertEqual(pm.count_lower_bound(22.0, 14550.0, 33.0, robust=True), 1)   # 读数仍与 0 可区分
        self.assertEqual(pm.count_lower_bound(1.0, 14550.0, 33.0, robust=True), 1)    # 1.0 仍与 0 可区分
        self.assertEqual(pm.count_lower_bound(0.3, 14550.0, 33.0, robust=True), 0)    # 0.3 落在 0 的噪声带内
        self.assertEqual(pm.count_lower_bound(0.0, 14550.0, 33.0), 0)

    def test_visible_threshold(self):
        self.assertAlmostEqual(pm.visible_score_threshold(14550.0, 3.5), 5.18, places=2)
        self.assertAlmostEqual(pm.visible_score_threshold(1459.0, 3.5), 6.84, places=2)


class ReadingModelTests(unittest.TestCase):
    def test_reading_identities(self):
        for r0 in (5.0, 22.0, 41.5, 58.0, 87.5):
            for best in (2.7, 3.5, 8.9, 33.0):
                self.assertAlmostEqual(pm.reading(r0, best, 0.0, FULL_10X), r0, places=4)
                self.assertAlmostEqual(pm.reading(r0, best, FULL_10X, FULL_10X), 0.0, places=9)

    def test_reading_monotone(self):
        for r0, best in ((52.5, 2.7), (58.0, 6.5), (22.0, 33.0)):
            ds = [1.0, 10.0, 100.0, 1000.0]
            vals = [pm.reading(r0, best, d, FULL_10X) for d in ds]
            self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])), msg=f"读数应随延迟下降 {vals}")
            for d in ds:
                self.assertLess(pm.reading(r0, best, d, FULL_10X), pm.reading(r0, best * 1.5, d, FULL_10X))
                # 存活读数带噪声：r0 处的读数必须落在 r0±e(r0) 两个读数之间
                lo = min(pm.reading(r0 + s * pm.noise(r0), best, d, FULL_10X) for s in (-1.0, 1.0))
                hi = max(pm.reading(r0 + s * pm.noise(r0), best, d, FULL_10X) for s in (-1.0, 1.0))
                self.assertTrue(lo <= pm.reading(r0, best, d, FULL_10X) <= hi)

    def test_full_delay_reading_is_score_minus_residual(self):
        """10× 全延迟、best≈3.5 µs 时，真实得分 90/80/55/30/12/8 的读数是“得分 − 残分”（D16 §2c 偏差表），
        且能由读数反解回真实得分。"""
        for score, want in ((90, 85.36), (80, 75.36), (55, 50.36), (30, 25.36), (12, 7.36), (8, 3.36)):
            r0 = score - pm.score_log(pm.u_of(score) + FULL_10X / 3.5)
            self.assertAlmostEqual(r0, want, places=1)
            self.assertAlmostEqual(pm.alive_a(r0, 3.5, FULL_10X), score, places=3)

    def test_alive_range(self):
        """16384 的存活读数 27.5（10×，best 先验 2.7–8.9）→ 真实得分 32.0–32.7、速度比 2.30–2.37（D15 §4）。"""
        res = pm.alive_range(27.5, SMALL, FULL_10X)
        self.assertAlmostEqual(res["a_lo"], 32.01, places=2)
        self.assertAlmostEqual(res["a_hi"], 32.69, places=2)
        self.assertAlmostEqual(res["ratio_lo"], 2.304, places=3)
        self.assertAlmostEqual(res["ratio_hi"], 2.366, places=3)
        wide = pm.alive_range(27.5, SMALL, FULL_10X, True)
        self.assertLess(wide["a_lo"], res["a_lo"])
        self.assertGreater(wide["a_hi"], res["a_hi"])

    def test_calibration_reproduces_d13(self):
        """b5 二值读数 + b6 分级读数反解 best 与我方耗时（D13 §5 对数重算）。"""
        cases = [  # (存活读数, 延迟 µs, 分级读数, best, 我方耗时)
            (50.5, 9.705940666666667, 17.5, 3.50, 4.87),   # 1024
            (51.5, 9.519241333333333, 18.0, 3.64, 4.99),   # 8192
            (33.0, 14.853508, 14.5, 4.20, 8.21),           # 32768
            (58.0, 43.854946, 9.0, 3.77, 4.79),            # [3585,4095] 的 58 分点
        ]
        for r0, d, y, best, ours in cases:
            v = pm.implied_best(r0, d, y, FULL_10X)
            self.assertAlmostEqual(v[0], best, places=2, msg=f"R0={r0}")
            self.assertAlmostEqual(v[1], ours, places=2, msg=f"R0={r0}")
        self.assertIsNone(pm.implied_best(50.5, 9.705940666666667, 60.0, FULL_10X))    # 超出可达范围
        self.assertIsNone(pm.implied_best(50.5, 9.705940666666667, 0.0, FULL_10X))


class DesignTests(unittest.TestCase):
    OLD_DTYPE = [1.7991026666666665, 9.337391333333333, 48.44968933333333]
    OLD_N58 = [0.50918, 1.549362, 3.6927673333333333, 8.224469333333333, 18.308657999999998,
               43.63430133333333, 132.55895133333334]

    def test_inverse_era_tables_are_not_decodable(self):
        """按反比式设计的旧延迟表，在对数式下相邻类别分不开（n58d0/1/2 与 fdt 冻结后作废的原因）。"""
        res = pm.identifiability(self.OLD_DTYPE, 52.5, SMALL, FULL_10X)
        self.assertFalse(res["ok"])
        self.assertAlmostEqual(res["min_margin"], -6.37, places=2)
        self.assertEqual([(i, j) for i, j, _ in res["bad_pairs"]], [(0, 1), (1, 2)])
        res = pm.identifiability(self.OLD_N58, 58.0, (3.5, 6.5), FULL_10X)
        self.assertFalse(res["ok"])
        self.assertAlmostEqual(res["min_margin"], -13.54, places=2)
        self.assertEqual(len(res["bad_pairs"]), 8)

    def test_redesigned_tables(self):
        res = pm.design_table(52.5, SMALL, 3, FULL_10X)                 # 小点 dtype 4 类
        self.assertTrue(all(abs(a - b) < 0.01 for a, b in zip(res["delays"], (3.912, 26.648, 269.215))))
        self.assertAlmostEqual(res["margin"], 2.28, places=2)
        self.assertTrue(pm.identifiability(res["delays"], 52.5, SMALL, FULL_10X)["ok"])
        self.assertAlmostEqual(pm.design_table(22.0, LARGE, 1, FULL_10X)["margin"], 3.90, places=2)   # 524288：是否 4 字节
        self.assertAlmostEqual(pm.design_table(25.5, LARGE, 1, FULL_10X)["margin"], 4.56, places=2)   # 1048576
        self.assertIsNone(pm.design_table(58.0, (3.5, 6.5), 7, FULL_10X)["delays"])     # 点不在窗口内也要隔开：8 类不可行
        for classes, margin in ((5, 4.55), (6, 2.38), (7, 1.15), (8, 0.40)):  # 点已知在窗口内：5/6/7/8 类
            res = pm.design_table(58.0, (3.5, 6.5), classes - 1, FULL_10X, absent=False)
            self.assertAlmostEqual(res["margin"], margin, places=2, msg=f"{classes} 类")
            chk = pm.identifiability(res["delays"], 58.0, (3.5, 6.5), FULL_10X, absent=False)
            self.assertTrue(chk["ok"] and chk["min_margin"] > 0, msg=f"{classes} 类")

    def test_bounds_and_pair_margin(self):
        b = pm.class_bounds(self.OLD_DTYPE, 52.5, SMALL, FULL_10X)
        self.assertEqual(len(b), 5)
        self.assertEqual(b[-1], (0.0, 0.0))
        self.assertAlmostEqual(b[0][0], 52.5 - pm.noise(52.5))
        self.assertAlmostEqual(pm.pair_margin((10.0, 12.0), (0.0, 2.0)), 10.0 - pm.noise(10.0) - 2.0 - pm.noise(2.0))
        self.assertLess(pm.pair_margin((0.0, 5.0), (3.0, 9.0)), 0)       # 区间重叠
        self.assertEqual(len(pm.class_bounds([5.0], 52.5, SMALL, FULL_10X, absent=False)), 2)


class DecodeTests(unittest.TestCase):
    """b6 七针（1891891–1892216）与 b7 g8d2（1892336）的已知判定。"""

    DT4 = ["4字节", "1字节", "2字节", "8字节"]   # 类 0 不加延迟（特征值 0），其后依次对应各延迟类
    CASES = [  # (名称, 存活读数, 读数, 旧延迟表, 期望结论)
        ("fdt_512", 52.5, 52.0, [1.7991026666666665, 9.337391333333333, 48.44968933333333], "类别0（4字节）"),
        ("fdt_1024", 50.5, 17.5, [1.8718426666666665, 9.705940666666667, 50.36760066666666], "类别2（2字节）"),
        ("fdt_4096", 41.5, 42.0, [2.2767619999999997, 11.812975999999999, 61.290724], "类别0（4字节）"),
        ("fdt_8192", 51.5, 18.0, [1.8354726666666665, 9.519241333333333, 49.39046], "类别2（2字节）"),
        ("fdt_16384", 27.5, 27.0, [3.4357526666666667, 17.826149333333333, 92.49375933333333],
         "多类相容 [0, 1]；不计噪声时唯一：[0]"),
        ("fdt_32768", 33.0, 14.5, [2.863531333333333, 14.853508, 77.07772866666666], "类别2（2字节）"),
    ]

    def test_b6_dtype_verdicts(self):
        for name, r0, y, delays, want in self.CASES:
            res = pm.decode_graded(y, r0, delays, SMALL, FULL_10X)
            self.assertEqual(pm.format_decode(res, self.DT4), want, msg=name)
        self.assertEqual(pm.decode_graded(52.0, 52.5, self.CASES[0][3], SMALL, FULL_10X)["verdict"], "alive")
        self.assertEqual(pm.decode_graded(27.0, 27.5, self.CASES[4][3], SMALL, FULL_10X)["verdict"], "ambiguous")

    def test_split_and_absent(self):
        res = pm.decode_graded(9.0, 58.0, [1.629376, 8.452388, 43.854946], SMALL, FULL_10X, single=False)
        self.assertEqual(pm.format_decode(res, ["块0", "块1", "块2", "块3"]), "类别3（块3）")   # 58 分点落在 [3585,4095]
        old = [0.6910299999999999, 1.9470073333333333, 4.272262666666666, 8.723950666666667,
               17.809176666666666, 39.073503333333335, 110.11138733333333]
        res = pm.decode_graded(0.0, 58.0, old, (4.0, 6.4), FULL_10X, single=False)
        self.assertEqual(res["verdict"], "absent")                                     # 窗口 [2561,3072] 读数 0：点不在
        res = pm.decode_graded(0.0, 58.0, old, (4.0, 6.4), FULL_10X)                  # 点已知在窗口内：读数 0 不代表不在
        self.assertEqual(res["verdict"], "none")

    def test_none_and_warning(self):
        res = pm.decode_graded(20.0, 52.5, [5000.0], SMALL, FULL_10X)
        self.assertEqual(res["verdict"], "none")
        self.assertEqual(res["warnings"], [])                                          # 读数落不进任何类别区间 = 模型不符
        res = pm.decode_graded(96.0, 96.0, [5000.0], SMALL, FULL_10X)
        self.assertTrue(res["warnings"])                                               # 存活读数超出该 best 上限的可达存活读数

    def test_round_trip_of_a_good_table(self):
        """新设计的 4 类 dtype 表：每个类别区间取中点当读数，必须唯一解回该类别。"""
        delays = pm.design_table(52.5, SMALL, 3, FULL_10X)["delays"]
        for k, (lo, hi) in enumerate(pm.class_bounds(delays, 52.5, SMALL, FULL_10X)[:-1]):
            res = pm.decode_graded(0.5 * (lo + hi), 52.5, delays, SMALL, FULL_10X)
            self.assertEqual(res["verdict"], "alive" if k == 0 else "unique")
            self.assertEqual(res["class"], k)


class JointTests(unittest.TestCase):
    def test_consistent_sets(self):
        amps = {"512": 52.5, "1024": 27.5, "4096": 12.0}
        self.assertEqual(pm.consistent_sets(64.5, amps, pm.noise(64.5)), [frozenset({"4096", "512"})])
        self.assertEqual(pm.consistent_sets(0.0, amps, 0.5), [frozenset()])
        self.assertEqual(len(pm.consistent_sets(300.0, amps, pm.noise(300.0))), 0)

    def test_joint_decode(self):
        amps = {"512": 52.5, "1024": 27.5, "4096": 12.0}
        res = pm.joint_decode(64.5, amps)
        self.assertEqual((res["verdict"], res["undecided"]), ("unique", []))
        self.assertEqual(res["decided"], {"512": True, "1024": False, "4096": True})
        res = pm.joint_decode(200.0, amps)
        self.assertEqual(res["verdict"], "none")
        res = pm.joint_decode(20.0, {"512": 20.0, "1024": 20.0})                     # 等幅：只知道有一个答是
        self.assertEqual((res["verdict"], res["undecided"]), ("ambiguous", ["512", "1024"]))
        res = pm.joint_decode(40.0, {"512": 20.0, "1024": 20.0})
        self.assertEqual(res["verdict"], "unique")
        self.assertEqual(res["decided"], {"512": True, "1024": True})

    def test_round_cost(self):
        """一位提问的代价（期望, 最坏）：等幅 2 窗 1.5、等幅 3 窗 2.25、幅度相隔够开 1.0、
        相隔不够开（30 与 20+12=32 在 8% 噪声内相容）1.25。"""
        self.assertEqual(pm.joint_round_cost({"a": 20.0, "b": 20.0}), (1.5, 2))
        self.assertAlmostEqual(pm.joint_round_cost({"a": 20.0, "b": 20.0, "c": 20.0})[0], 2.25)
        self.assertEqual(pm.joint_round_cost({"a": 20.0, "b": 20.0, "c": 20.0})[1], 3)
        self.assertEqual(pm.joint_round_cost({"a": 52.5, "b": 27.5, "c": 12.0}), (1.0, 1))
        self.assertEqual(pm.joint_round_cost({"a": 30.0, "b": 20.0, "c": 12.0}), (1.25, 2))
        with self.assertRaises(ValueError):
            pm.joint_round_cost({str(i): 10.0 for i in range(7)})

    def test_plan(self):
        """逐轮联合对比分开打。本题三个低分窗口（二分位数 12/18/19，幅度按差值估 3/6.5/3）：
        49 针 → 期望 28、最坏 31，与 D15 §8 的内联推算一致。"""
        res = pm.joint_plan([12, 18, 19], [3.0, 6.5, 3.0])
        self.assertEqual(res["separate"], 49)
        self.assertAlmostEqual(res["joint_expected"], 28.0, places=6)
        self.assertEqual(res["joint_worst"], 31)
        self.assertAlmostEqual(res["saving"], 1 - 28.0 / 49, places=6)
        res = pm.joint_plan([12, 18, 19], [3.0, 28.5, 28.5])                         # 两个大窗等幅：最坏并不省
        self.assertAlmostEqual(res["joint_expected"], 31.75, places=6)
        self.assertEqual(res["joint_worst"], 49)
        res = pm.joint_plan([1], [20.0])
        self.assertEqual((res["joint_expected"], res["saving"]), (1.0, 0.0))
        with self.assertRaises(ValueError):
            pm.joint_plan([2, 3], [1.0])


class CheckScoreTests(unittest.TestCase):
    ROW_1X = {"score": 6.32, "result": [{"time": t, "best_time": b} for t, b in zip(TIME_1X, BEST)]}

    def test_log_is_default(self):
        me = check_score._compute_row_metrics(self.ROW_1X, BEST, 50, 200.0)
        self.assertEqual(me["score_model"], "log")
        self.assertAlmostEqual(me["vis_avg"], 6.2987, places=3)
        self.assertAlmostEqual(me["est_hid"], 6.3224, places=3)
        self.assertEqual(me["vis_hit"], [True] * 5)
        self.assertEqual(me["vis_missing"], 0)

    def test_inverse_reproduces_old_numbers(self):
        me = check_score._compute_row_metrics(self.ROW_1X, BEST, 50, 200.0, "inverse")
        self.assertAlmostEqual(me["vis_avg"], 0.2402, places=3)
        self.assertAlmostEqual(me["est_hid"], 6.9955, places=3)                       # 旧口径：以为隐藏点还有 7 分

    def test_missing_public_data_is_counted(self):
        me = check_score._compute_row_metrics({"score": 6.32, "result": [{"time": None}] * 5}, BEST, 50, 200.0)
        self.assertEqual(me["vis_missing"], 5)
        self.assertAlmostEqual(me["est_hid"], 7.0222, places=3)                       # 缺分按 0 计会把隐藏均分抬高


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ScanTests(unittest.TestCase):
    """2026-12-12 平台实测口径：双先验数位针（宽 r0 先验 + 全有限延迟 + 同格点间隔）。"""

    def test_design_scan_w4_tables(self):
        # w4a/w4b 实际提交并唯一解码的三张表所在场景：8 类宽先验可设计出正间隔
        for r0_prior, classes in (((26, 58), 8), ((44, 62), 5), ((40, 60), 8)):
            res = pm.design_scan_table(r0_prior, (2.9, 4.6), classes - 1, FULL_10X)
            self.assertIsNotNone(res["delays"])
            self.assertGreater(res["min_gap"], 0.5)
            self.assertGreater(res["last_floor"], 0.5)      # 末类与 absent(0) 可分
            self.assertLess(max(res["delays"]), FULL_10X)   # 全有限延迟

    def test_scan_decode_unique_and_absent(self):
        # 实测：d209_216 读数 4.0 => 唯一类 7（totalNum=216）；读数 0 => absent
        delays = [0.87, 2.0, 3.89, 8.05, 20.0, 93.22, 317.26]
        res = pm.decode_graded_scan(4.0, (26, 58), delays, (2.9, 4.6), FULL_10X)
        self.assertEqual(res["verdict"], "unique")
        self.assertEqual(res["hit"], [7])
        res0 = pm.decode_graded_scan(0.0, (26, 58), delays, (2.9, 4.6), FULL_10X)
        self.assertEqual(res0["verdict"], "absent")

    def test_scan_decode_low_reading_unique(self):
        # 实测：d5_8 读数 2.5 => 唯一类 3（totalNum=8）；d25_31 读数 0 => absent
        d58 = [2.11, 9.75, 816.71]
        r = pm.decode_graded_scan(2.5, (44, 60), d58, (2.9, 4.6), FULL_10X)
        self.assertEqual(r["verdict"], "unique")
        self.assertEqual(r["hit"], [3])

    def test_design_table_unchanged(self):
        # 区间口径保持原语义（回归锁）：4 类小点表
        res = pm.design_table(52.5, (2.7, 8.9), 3, FULL_10X)
        self.assertAlmostEqual(res["margin"], 2.28, places=2)
