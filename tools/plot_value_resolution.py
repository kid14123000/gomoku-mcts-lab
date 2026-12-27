#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""value 分辨率体检的图：四联图 + 跨代趋势图。"""
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

for p in ['/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/Hiragino Sans GB.ttc',
          '/System/Library/Fonts/STHeiti Medium.ttc']:
    if os.path.exists(p):
        try:
            font_manager.fontManager.addfont(p)
        except Exception:
            pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')
res = json.load(open('/tmp/value_resolution_probe.json'))
within = json.load(open('/tmp/value_within_probe.json'))
d4n = json.load(open('/tmp/value_d4_noise.json'))
w536 = [r for r in res if r['gen'] == 536][0]

# ---------- 图 1：四联 ----------
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=140)

# (a) v 分布
ax = axes[0][0]
import glob
# 用 probe 里的 p 反推 v（p = (v+1)/2）——但 probe json 里没存 v 数组，只有校准表
# → 用校准表的 10 档 n 画直方图（p 的分档计数），x 用档中心
cal = w536['calibration']
ns = [c[2] for c in cal]
xs = [(c[0] + c[1]) / 2 for c in cal]
cols = ['#7bb7dd' if 0.1 <= x <= 0.9 else '#f3b23c' for x in xs]
ax.bar(xs, ns, width=0.095, color=cols, edgecolor='white')
ax.set_xlabel('p = (v+1)/2  （行棋方胜率）')
ax.set_ylabel('局面数')
ax.set_title('① 输出分布：p 的 10 档计数（n=3746）\n饱和 |v|>0.95 占 %.1f%%；|v|>0.99 占 %.1f%%' % (
    w536['sat95'] * 100, w536['sat99'] * 100))
for x, n in zip(xs, ns):
    if n:
        ax.text(x, n + 15, str(n), ha='center', fontsize=8)
ax.grid(axis='y', alpha=.3)

# (b) 校准曲线
ax = axes[0][1]
act = [c[3] for c in cal]
pred = [c[4] for c in cal]
ax.plot([0, 1], [0, 1], '--', color='gray', lw=1, label='完美校准')
ax.plot(pred, act, 'o-', color='#c0392b', lw=1.8, ms=6, label='it536 实测')
for a, p_, c in zip(act, pred, cal):
    if c[2]:
        ax.annotate('%d' % c[2], (p_, a), textcoords='offset points', xytext=(4, 4), fontsize=7)
ax.set_xlabel('平均预测 p')
ax.set_ylabel('实际胜率')
ax.set_title('② 校准：p 分档 vs 实际胜率（ECE %.3f）\n' % w536['ece'] +
             '预测 0.25 时实际 0.42，预测 0.85 时实际 0.79 —— 比对角线平，概率被压向中间')
ax.legend(fontsize=8)
ax.grid(alpha=.3)

# (c) D4 方向噪声
ax = axes[1][0]
names = ['rot90', 'rot180', 'rot270', 'flip+rot0', 'flip+rot90', 'flip+rot180', 'flip+rot270']
vals = [d4n['per_transform'][n]['mean'] for n in names]
ax.bar(range(7), vals, color='#8e44ad')
ax.axhline(0.02, ls='--', color='green', lw=1.2, label='良好 0.02')
ax.axhline(0.05, ls='--', color='red', lw=1.2, label='有问题 0.05')
for i, v in enumerate(vals):
    ax.text(i, v + 0.005, '%.2f' % v, ha='center', fontsize=8)
ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=7.5, rotation=15)
ax.set_ylabel('mean|Δv|')
ax.set_title('③ 方向噪声：同一局面 8 种对称的 value 差（n=%d）\n全体 mean|Δv|=%.3f，任何小于它的差异分辨不了'
             % (d4n['n'], d4n['mean_abs_dv']))
ax.legend(fontsize=8); ax.grid(axis='y', alpha=.3)

# (d) 局内 spread
ax = axes[1][1]
sp = [r['spread'] for r in within]
ax.hist(sp, bins=18, color='#2e86c1', edgecolor='white')
ax.axvline(np.median(sp), color='#e67e22', lw=1.8,
           label='中位 %.2f' % np.median(sp))
ax.axvline(d4n['mean_abs_dv'], color='#c0392b', ls='--', lw=1.5,
           label='方向噪声 0.31')
ax.set_xlabel('225 个落点的 value 极差 (max−min)')
ax.set_ylabel('局面数')
ax.set_title('④ 局内分辨率：同一局面 225 落点的 value 极差（%d 局面）\n中位 %.2f ≈ %.1f 倍方向噪声 0.31' % (
    len(sp), np.median(sp), np.median(sp) / 0.307))
ax.legend(fontsize=8); ax.grid(axis='y', alpha=.3)

plt.tight_layout()
f1 = os.path.join(OUT, 'value-resolution.png')
plt.savefig(f1, bbox_inches='tight'); plt.close(fig)

# ---------- 图 2：跨代趋势 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=140)
gs = [r['gen'] for r in res]
ax = axes[0]
ax.plot(gs, [r['auc'] for r in res], 'o-', color='#1f77b4')
ax.set_title('AUC（判别力）'); ax.set_xlabel('权重代 (it)'); ax.grid(alpha=.3)
ax.set_ylim(0.75, 0.88)
ax = axes[1]
ax.plot(gs, [r['brier'] for r in res], 'o-', color='#e67e22', label='Brier')
ax.plot(gs, [r['ece'] for r in res], 's--', color='#8e44ad', label='ECE')
ax.set_title('Brier / ECE（越低越准）'); ax.set_xlabel('权重代 (it)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax = axes[2]
ax.plot(gs, [r['sat95'] * 100 for r in res], 'o-', color='#c0392b')
ax.plot(gs, [r['acc'] * 100 for r in res], 's-', color='#27ae60')
ax.set_title('饱和率 %(红) 与 准确率 %(绿)'); ax.set_xlabel('权重代 (it)'); ax.grid(alpha=.3)
plt.tight_layout()
f2 = os.path.join(OUT, 'value-resolution-trend.png')
plt.savefig(f2, bbox_inches='tight'); plt.close(fig)
print(f1)
print(f2)
