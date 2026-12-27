#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目标混合（t = 0.4·qa + 0.6·z）到底是好是坏？——在同一个主干特征上直接对照。

做了四件事：
  1. 量纲：var(z) / var(qa) / var(t) / var(v)，以及它们对 z 的 R² / AUC / Brier
  2. Murphy 分解：Brier = reliability − resolution + uncertainty
     → 「校准」和「分辨」各占多少错；把校准修好能赚回多少
  3. 直接对照：同一批主干特征、同样岭回归，
     **target = z** 训练  vs  **target = t** 训练，都拿去和真值 z 比
     → 混合目标有没有把「会不会赢」这件事学歪
  4. 理由侧：qa 与 v 的相关（qa 有多少是「网络自己的回声」）

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_target_mix_probe.py
"""
import importlib.util
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('cp2', os.path.join(HERE, 'value_capacity_probe2.py'))
cp2 = importlib.util.module_from_spec(_s); _s.loader.exec_module(cp2)
import torch  # noqa
import torch.nn.functional as F  # noqa

N = 15


def auc(y, s):
    return cp2.auc(y, s)


def r2(pred, tgt):
    return float(1 - np.mean((pred - tgt) ** 2) / np.var(tgt))


def brier_from_z(pred, z):
    """pred 是 [-1,1] 尺度 → 折成 p=(v+1)/2 再算 Brier"""
    p = np.clip((pred + 1) / 2, 0, 1)
    y = (z + 1) / 2
    return float(np.mean((p - y) ** 2))


def murphy(p, y, bins=10):
    """p 预测概率 ∈[0,1]，y∈{0,1}。返回 (brier, reliability, resolution, uncertainty)"""
    edges = np.linspace(0, 1, bins + 1)
    n = len(p)
    rel = res = 0.0
    o_bar = y.mean()
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] + (1e-9 if i == bins - 1 else 0))
        if m.sum() == 0:
            continue
        pk, ok, nk = p[m].mean(), y[m].mean(), m.sum()
        rel += nk / n * (pk - ok) ** 2
        res += nk / n * (ok - o_bar) ** 2
    unc = float(o_bar * (1 - o_bar))
    return float(np.mean((p - y) ** 2)), rel, res, unc


def main():
    t0 = time.time()
    pos, ys, lms, ply, wid, gid, qa = cp2.build()
    z = 2 * ys - 1
    t = 0.4 * qa + 0.6 * z
    print('probe n=%d games=%d (%.0fs)' % (len(ys), len(np.unique(gid)), time.time() - t0), flush=True)

    net = cp2.vrp.mod.AlphaZeroNet()
    net.load_state_dict(torch.load(os.path.join(cp2.vrp.CK, 'weights_it536_v24.pt'), map_location='cpu'))
    net.eval()
    maps, vs = cp2.trunk_maps(net, pos, lms)
    pooled = maps.mean((2, 3))
    fold = cp2.group_folds(gid)

    print('\n=== 1. 量纲 ===')
    print('  var(z)=%.3f  var(qa)=%.3f  var(t)=%.3f  var(v)=%.3f' % (
        z.var(), qa.var(), t.var(), vs.var()))
    print('  std: z=1.000  qa=%.3f  t=%.3f  v=%.3f' % (qa.std(), t.std(), vs.std()))
    for nm, s in [('z', z), ('qa', qa), ('t', t), ('v(现头)', vs), ('0.4qa+0.6z 的已学版? n/a', None)]:
        if s is None:
            continue
        print('  %-8s vs z: R2 %.3f  AUC %.3f  Brier %.4f' % (
            nm, r2(s, z), auc(ys, s), brier_from_z(s, z)))
    print('  corr(qa, v) = %.3f   corr(qa,z)=%.3f  corr(v,z)=%.3f' % (
        np.corrcoef(qa, vs)[0, 1], np.corrcoef(qa, z)[0, 1], np.corrcoef(vs, z)[0, 1]))

    print('\n=== 2. Murphy 分解（10 档，p=(x+1)/2）===')
    for nm, x in [('v(现头)', vs), ('qa', qa), ('t', t)]:
        br, rel, res, unc = murphy((np.clip(x, -1, 1) + 1) / 2, ys)
        print('  %-8s Brier %.4f = rel %.4f − res %.4f + unc %.4f   '
              '「校准修好后的下界」= unc−res = %.4f' % (nm, br, rel, res, unc, unc - res))

    print('\n=== 3. 同一主干特征：target=z vs target=t（按局分组 5 折 CV 岭回归）===')
    a_z, mse_z, oof_z = cp2.ridge_cv(pooled, z, fold)
    a_t, mse_t, oof_t = cp2.ridge_cv(pooled, t, fold)
    for nm, oof, a in [('ridge(z)', oof_z, a_z), ('ridge(t)', oof_t, a_t)]:
        oc = np.clip(oof, -1, 1)
        br, rel, res, unc = murphy((oc + 1) / 2, ys)
        print('  %-9s alpha=%-6g  → 对真值 z: R2 %.3f  AUC %.3f  Brier %.4f   (rel %.4f res %.4f)'
              % (nm, a, r2(oof, z), auc(ys, oof), br, rel, res))
    print('  两目标学出的预测：corr(oof_z, oof_t) = %.4f' % np.corrcoef(oof_z, oof_t)[0, 1])

    print('\n=== 4. 缩放能救回多少（对 z 的最优线性重标定）===')
    for nm, x in [('v(现头)', vs), ('ridge(t)', oof_t), ('ridge(z)', oof_z)]:
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        xc = A @ coef
        print('  %-9s 最优 a=%.3f b=%+.3f → R2 %.3f→%.3f  Brier %.4f→%.4f' % (
            nm, coef[0], coef[1], r2(x, z), r2(xc, z), brier_from_z(x, z), brier_from_z(xc, z)))

    print('\n=== 5. qa 的标定（它是不是 E[z|s] 的好代理）===')
    A = np.vstack([qa, np.ones_like(qa)]).T
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    print('  z ≈ %.3f·qa %+.3f  → qa 若完美标定应 a=1；实测 a=%.3f ⇒ 过度自信 %.0f%%'
          % (coef[0], coef[1], coef[0], (1 / coef[0] - 1) * 100))
    for lo, hi in [(-1, -0.8), (-0.8, -0.4), (-0.4, 0), (0, 0.4), (0.4, 0.8), (0.8, 1.0)]:
        m = (vs >= lo) & (vs < hi)
        if m.sum():
            print('  v∈[%.1f,%.1f) n=%-4d  z均值 %+.3f  qa均值 %+.3f  t均值 %+.3f' % (
                lo, hi, m.sum(), z[m].mean(), qa[m].mean(), t[m].mean()))


if __name__ == '__main__':
    main()
