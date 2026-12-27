#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目标混合 t = λ·qa + (1−λ)·z 的梯度动力学：**均质（单调仿射）还是在悄悄改动力学？**

简化模型（标量线性 + 平方损失，足够看清结构）：
    v_θ(x) = θ·x            x ~ N(0, V_g)          （V_g = Var(真值条件期望 g(x)) ）
    z = x + η               η ~ N(0, 1−V_g)         （终局胜负 = 真值 + 伯努利噪声）
    q = α·x + β·v_θ(x) + ε                          （qa = 搜索值：一部分是真信号，一部分是网络自己）
三种设定对照：
  (A) 纯 z            t = z
  (B) 外部 q（不依赖 θ） t = λq + (1−λ)z
  (C) 自指 q（依赖 θ）   t = λq_θ + (1−λ)z         ← 自对弈时真实情形（滞后 1 代，见文末）

解析预测（文里推的）：
  (A) θ* = 1     梯度 2(Σθ − b)        每步收缩 1−2η·Σ
  (B) 固定点 (1−λ+λα)；Hessian 2Σ **不变** ⇒ 收敛速度同、只是终点缩放
  (C) 固定点 (1−λ+λα)/(1−λβ)；Hessian 2(1−λβ)Σ ⇒ 有效步长 ×(1−λβ)

本脚本：① 用数据定 α/β 的取值范围  ② 数值跑 GD 验证上面三条公式。

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_target_gd_probe.py
"""
import os
import sys

import numpy as np

N = 15


def empirical_alpha():
    """从实测 (qa, v, z) 的协方差里把 α 卡出来（在 α=1 的假设下，q 是 g 的无偏估计）"""
    d = np.load('/tmp/value_capacity2.npz')
    v, ys = d['vs'], d['ys']
    z = 2 * ys - 1
    # 从 value_target_mix_probe 的输出（已跑过）拿来 qa
    rep = '/tmp/mix.log'
    if not os.path.exists(rep):
        print('缺 /tmp/mix.log（先跑 value_target_mix_probe.py）')
        return None
    return v, z


def sim(mode, lam, beta, alpha=0.844, Vg=0.517, steps=600, eta=0.15, n=40000, seed=0):
    """返回 theta 轨迹"""
    rng = np.random.RandomState(seed)
    x = rng.normal(0, np.sqrt(Vg), n)
    z = x + rng.normal(0, np.sqrt(1 - Vg), n)
    # 选 ε 的方差让 Var(q) ≈ 0.612（实测 qa 的方差），β=0 时
    var_eps = max(0.0, 0.612 - alpha ** 2 * Vg)
    eps = rng.normal(0, np.sqrt(var_eps), n)
    theta = 0.0
    hist = []
    for k in range(steps):
        if mode == 'z':
            t = z
        elif mode == 'fixed':
            t = lam * (alpha * x + eps) + (1 - lam) * z
        elif mode == 'echo':
            t = lam * (alpha * x + beta * theta * x + eps) + (1 - lam) * z
        elif mode == 'echo_lag':
            prev = hist[-1] if hist else 0.0
            t = lam * (alpha * x + beta * prev * x + eps) + (1 - lam) * z
        else:
            raise ValueError(mode)
        r = theta * x - t
        grad = 2.0 * np.mean(x * r)
        theta -= eta * grad
        hist.append(theta)
    return np.array(hist)


def main():
    alpha = 0.844           # 实测：E[z|q] 斜率 0.844（q 作为 g 的有偏/收缩代理）
    Vg = 0.517              # 实测 Cov(q,z)=.517 ⇒ 若 α=1，Vg=Cov(q,z)=.517

    print('=== 参数（从实测 covariance 推）===')
    print('  Var(qa)=0.612  Cov(qa,z)=%.3f  ⇒ Var(g)≈%.3f, σ_z²=%.3f, σ_q²=%.3f' % (
        Vg, Vg, 1 - Vg, 0.612 - Vg))
    print('  α(在 α=1 假设下) = 1.000 ；若 α<1 则 Vg 更大、σ_z²更小 —— 下面两种都测')
    lam = 0.4

    print('\n=== 数值验证：GD 实际固定点 vs 公式 ===')
    for mode, beta in [('z', 0), ('fixed', 0), ('echo', 0.5), ('echo', 0.75), ('echo', 1.0),
                       ('echo_lag', 0.75)]:
        h = sim(mode, lam, beta, alpha=alpha, Vg=Vg)
        th_star = float(np.mean(h[-30:]))
        if mode == 'z':
            pred = 1.0
            eff = 1.0
        elif mode == 'fixed':
            pred = (1 - lam + lam * alpha)
            eff = 1.0
        else:
            pred = (1 - lam + lam * alpha) / (1 - lam * beta)
            eff = (1 - lam * beta)
        # 实测收敛速度：看误差 e_k 的几何衰减率（前 40 步）
        e = np.abs(h - th_star)
        rates = []
        for k in range(10, 60):
            if e[k] > 1e-6 and e[k + 1] > 1e-6:
                rates.append(e[k + 1] / e[k])
        rate = float(np.median(rates)) if rates else float('nan')
        print('  %-8s β=%.2f  GD固定点 %.4f  公式 %.4f   |  err 收缩 %.4f (公式预测 1−2η(1−λβ)Vg=%.4f)'
              % (mode, beta, th_star, pred, rate, 1 - 2 * 0.15 * eff * Vg))

    print('\n=== 同 λ=0.4：固定点与有效步长随 β 变化（α=0.844）===')
    print('  β     有效步长(1−λβ)  固定点×(1−λ+λα)/(1−λβ)')
    for beta in (0.0, 0.3, 0.5, 0.75, 1.0):
        print('  %.2f      %.3f           %.3f' % (beta, 1 - lam * beta,
                                                     (1 - lam + lam * alpha) / (1 - lam * beta)))

    print('\n=== 噪声：梯度噪声 (∝ 目标条件方差) ===')
    for lam2 in (0.0, 0.2, 0.4, 0.6, 0.84, 1.0):
        noise = lam2 ** 2 * (0.612 - Vg) + (1 - lam2) ** 2 * (1 - Vg)
        print('  λ=%.2f → Var(t|s) = %.4f   (纯z=%.4f)' % (lam2, noise, 1 - Vg))
    print('  方差最优 λ* = σ_z²/(σ_z²+σ_q²) = %.3f' % ((1 - Vg) / (1 - Vg + 0.612 - Vg)))

    print('\n=== 检查：λ=1 时自举放大 (空盘 0.22→0.75 → 放大 3.4×) 反推 β ===')
    for lam3 in (1.0,):
        for beta in (0.5, 0.7, 0.75, 0.8):
            print('  λ=1 β=%.2f → 固定点 ×%.2f' % (beta, alpha / (1 - beta)))
    print('  ⇒ 3.4× 对应 β≈0.75')


if __name__ == '__main__':
    main()
