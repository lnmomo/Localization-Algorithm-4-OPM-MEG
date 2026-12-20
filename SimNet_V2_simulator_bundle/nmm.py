# -*- coding: utf-8 -*-
"""nmm.py — 神经质量模型（Jansen-Rit）波形生成器

用途：给 step22 仿真器提供“有生理形态”的源时间过程，替代
`make_timecourse()` 里的“高斯包络 × 正弦”参数化波形。

做法：Jansen-Rit 方程（锥体细胞 / 兴奋性 / 抑制性三群），
在低基线输入 p0 上叠一个短促的兴奋性脉冲（模拟一次阵发性放电），
积分后取响应窗口，得到一条棘波样瞬变。

参考：
  Jansen & Rit (1995) Biol Cybern 73:357
  David & Friston (2003) NeuroImage 20:1743

输出：长度 100（200 Hz，−0.2…+0.3 s）的归一化波形 w。
"""
import math

import numpy as np

A_DEF, B_DEF = 3.25, 22.0
A_A, A_B = 100.0, 50.0
C = 135.0
C1, C2, C3, C4 = C, 0.8 * C, 0.25 * C, 0.25 * C
E0, V0, R = 2.5, 6.0, 0.56


def _sigm(v):
    return 2.0 * E0 / (1.0 + math.exp(max(-700.0, min(700.0, R * (V0 - v)))))


def _rhs(y, p, A, B, a, b):
    y0, y1, y2, y3, y4, y5 = y
    return (
        y3,
        y4,
        y5,
        A * a * _sigm(y1 - y2) - 2.0 * a * y3 - a * a * y0,
        A * a * (p + C2 * _sigm(C1 * y0)) - 2.0 * a * y4 - a * a * y1,
        B * b * C4 * _sigm(C3 * y0) - 2.0 * b * y5 - b * b * y2,
    )


def simulate_rk4(p0=60.0, pulse_amp=200.0, pulse_tc=0.35, pulse_w=0.03,
                 p_noise=8.0, A=A_DEF, B=B_DEF, a=A_A, b=A_B,
                 sfreq=200.0, t_total=0.8, seed=0):
    """标量 RK4 积分，返回 (t, y1−y2)。"""
    rng = np.random.default_rng(seed)
    n = int(t_total * sfreq)
    dt = 1.0 / sfreq
    y = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = np.empty(n)
    for i in range(n):
        t = i * dt
        p = p0 + pulse_amp * math.exp(-((t - pulse_tc) / pulse_w) ** 2) \
            + p_noise * rng.standard_normal()
        k1 = _rhs(y, p, A, B, a, b)
        y2 = [y[j] + 0.5 * dt * k1[j] for j in range(6)]
        k2 = _rhs(y2, p, A, B, a, b)
        y3 = [y[j] + 0.5 * dt * k2[j] for j in range(6)]
        k3 = _rhs(y3, p, A, B, a, b)
        y4 = [y[j] + dt * k3[j] for j in range(6)]
        k4 = _rhs(y4, p, A, B, a, b)
        y = [y[j] + dt / 6.0 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(6)]
        out[i] = y[1] - y[2]
    return np.arange(n) / sfreq, out


def _decimate(x, q):
    k = np.ones(q) / q
    xs = np.convolve(x, k, mode="same")
    return xs[::q]


def _halfwidth_ms(w, sfreq=200.0):
    k = int(np.argmax(np.abs(w)))
    peak = abs(w[k])
    if peak <= 0:
        return 1e9
    i = k
    while i > 0 and abs(w[i]) > 0.5 * peak:
        i -= 1
    j = k
    while j < len(w) - 1 and abs(w[j]) > 0.5 * peak:
        j += 1
    return (j - i) / sfreq * 1000.0


def sample_waveform(rng, n_out=100, sfreq_out=200.0, tries=30):
    """生成一条棘波样波形；不合法就重抽。

    合法性：窗口内有一个主峰；半高宽 5–80 ms；峰值不贴边；
    次高峰 < 主峰 0.8；峰-峰幅值 > 0.5 mV（避免接近静息）。
    """
    for _ in range(tries):
        seed = int(rng.integers(1 << 30))
        p0 = float(rng.uniform(40.0, 90.0))
        amp = float(rng.uniform(120.0, 700.0))
        tc = float(rng.uniform(0.40, 0.55))
        wid = float(rng.uniform(0.005, 0.05))
        t, y = simulate_rk4(
            p0=p0, pulse_amp=amp, pulse_tc=tc, pulse_w=wid,
            p_noise=float(rng.uniform(3.0, 12.0)), seed=seed,
            A=float(rng.uniform(3.0, 4.0)), B=float(rng.uniform(15.0, 40.0)),
            a=float(rng.uniform(80.0, 120.0)), b=float(rng.uniform(30.0, 70.0)))
        if len(y) < n_out:
            continue
        y = y[-n_out:]
        y = y - y[:10].mean()
        amp_y = np.abs(y).max()
        if not np.isfinite(amp_y) or amp_y < 0.5:
            continue
        w = (y / amp_y).astype(np.float32)
        k = int(np.argmax(np.abs(w)))
        if k < 3 or k > n_out - 4:
            continue
        # 次高峰：排除主峰 ±5 点（避免平台/相邻同高被误判）
        w2 = np.abs(w).copy()
        w2[max(0, k - 5):k + 6] = 0.0
        if w2.max() > 0.7 * abs(w[k]):
            continue
        hw = _halfwidth_ms(w, sfreq_out)
        if not (5.0 <= hw <= 80.0):
            continue
        return w, float(k / sfreq_out - 0.2)
    return None, None


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    t0 = time.time()
    ok, hws = 0, []
    for _ in range(20):
        w, lat = sample_waveform(rng)
        if w is not None:
            ok += 1
            hws.append(_halfwidth_ms(w))
    print("valid %d/20  %.2f s  半高宽中位 %.1f ms"
          % (ok, time.time() - t0, float(np.median(hws)) if hws else -1))
