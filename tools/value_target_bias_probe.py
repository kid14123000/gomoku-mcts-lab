#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合标签 t=λ·qa+(1−λ)·z 作为学习目标的偏差量化。

算：
  1) 校准表 E[z|qa] 十档 + Spearman 单调性
  2) OLS E[z|qa] 斜率 → qa 的「过冲倍数」
  3) 偏差 b=E[qa|s]−g 的加权 mean|b| / RMS、混合后 λ·b
  4) λ*(MSE 风险)=σz²/(σz²+σq²+b²)

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_target_bias_probe.py
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('cp2', os.path.join(HERE, 'value_capacity_probe2.py'))
cp2 = importlib.util.module_from_spec(_s); _s.loader.exec_module(cp2)


def main(lam=0.4):
    pos, ys, lms, ply, wid, gid, qa = cp2.build()
    d = np.load('/tmp/value_capacity2.npz')
    v, ys2 = d['vs'], d['ys']
    z = 2 * ys - 1
    m = ~np.isnan(qa)
    qa, z, v = qa[m], z[m], v[m]
    print('n=%d' % len(z))

    bins = np.linspace(-1, 1, 11)
    cal, ws = [], []
    print('\nqa 档   E[z|qa]   偏差(b)   n')
    for i in range(10):
        k = (qa >= bins[i]) & (qa < bins[i + 1])
        if k.sum() < 20:
            continue
        mid = (bins[i] + bins[i + 1]) / 2
        cal.append((mid, z[k].mean())); ws.append(k.sum())
        print('  %+.2f   %+.3f   %+.3f   %d' % (mid, z[k].mean(), z[k].mean() - mid, k.sum()))
    x = np.array([c[0] for c in cal]); y = np.array([c[1] for c in cal])
    w = np.array(ws, float); w /= w.sum()
    bias = y - x
    print('\n校准单调 Spearman = %.4f' % np.corrcoef(x, y)[0, 1])
    c = np.polyfit(qa, z, 1)
    print('OLS E[z|qa] = %.4f*qa %+.4f ⇒ 过冲 %.3f 倍' % (c[0], c[1], 1 / c[0]))
    print('加权 mean|b| %.4f  RMS(b) %.4f  mean b %+.4f' % (
        (np.abs(bias) * w).sum(), float((w * bias ** 2).sum()) ** .5, (bias * w).sum()))
    print('混合后偏差 λ·b = %.4f' % (lam * float((w * bias ** 2).sum()) ** .5))

    b2 = float((w * bias ** 2).sum())
    sq, sz = .095, .483
    print('\nλ*(含偏差) = %.3f   λ*(无偏差) = %.3f' % (sz / (sz + sq + b2), sz / (sz + sq)))
    t = lam * qa + (1 - lam) * z
    print('Var z %.4f  Var qa %.4f  Var t %.4f  mean|t−z| %.4f' % (
        z.var(), qa.var(), t.var(), np.abs(t - z).mean()))
    y01 = (z + 1) / 2
    for nm, s in (('v', v), ('qa', qa)):
        p = np.clip((s + 1) / 2, 0, 1)
        print('%s: Brier %.4f  AUC %.4f' % (nm, float(((p - y01) ** 2).mean()), cp2.auc(y01, s)))


if __name__ == '__main__':
    main()
