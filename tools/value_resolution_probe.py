#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""value 网络「对一个局面是好是坏」的分辨率体检。

四组量：
  A. 输出分布（固定跨代探针集）: v 直方图 / 饱和占比 / 有效档位数
  B. 校准: p=(v+1)/2 分桶 → 实际胜率 / ECE / Brier / acc / AUC
  C. 局内分辨率: 同一局面枚举全部空点 → 子节点 value 的 spread / distinct / gap
  D. 阶段分解: 按子数（开局/中盘/残局）看 Brier / acc / 饱和率

口径同 value_calib_probe：canonical = player*board; ch0=b>0, ch1=b<0, ch2=1.0,
ch3[last_move]=1; y = (winner == player); p = (v+1)/2。

用法:
  ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_resolution_probe.py
"""
import glob
import importlib.util
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings('ignore')

REPO = os.environ.get('GOMOKU_REPO', os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24'))
CK = os.environ.get('GOMOKU_CKPT_DIR', os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24'))
sys.path.insert(0, os.path.join(REPO, 'web'))
from pkl_compat import load_df  # noqa

_spec = importlib.util.spec_from_file_location('gmk', os.path.join(REPO, 'Gomoku-v0_pt_v24b.py'))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
import torch  # noqa

# 探针窗口：跨全期 11 段（每段 10 代）
WINDOWS = [(150, 160), (200, 210), (250, 260), (300, 310), (350, 360),
           (400, 410), (450, 460), (480, 490), (510, 520), (530, 540), (550, 560)]
WEIGHTS = [277, 361, 450, 500, 536, 566]


def build_probe():
    pos, ys, lms, ply, wid = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(CK, 'game_data', 'iter*_game_*.pkl'))):
        it = int(os.path.basename(f).split('_')[0][4:])
        wi = next((i for i, (a, b) in enumerate(WINDOWS) if a <= it <= b), None)
        if wi is None:
            continue
        try:
            df = load_df(f)
        except Exception:
            continue
        prev = np.array(df.iloc[0]['board'])
        for _, row in df.iloc[1:].iterrows():
            b = np.array(row['board'])
            where = np.argwhere((b - prev) != 0)
            prev = b
            if len(where) != 1:
                continue
            lm = (int(where[0][0]), int(where[0][1]))
            if b[lm] == 0:
                continue
            pos.append((int(row['player']) * b).astype(np.int8))
            lms.append(lm)
            ys.append(1.0 if int(row['winner']) == int(row['player']) else 0.0)
            ply.append(int((b != 0).sum()))
            wid.append(wi)
    return np.array(pos), np.array(ys), lms, np.array(ply), np.array(wid)


def fwd_net(net, pos, lms):
    """pos: (N,15,15) canonical int8 → v (N,)"""
    out = []
    with torch.no_grad():
        for i in range(0, len(pos), 512):
            b = pos[i:i + 512]
            inp = np.zeros((len(b), 4, 15, 15), dtype=np.float32)
            inp[:, 0] = b > 0
            inp[:, 1] = b < 0
            inp[:, 2] = 1.0
            for k, (r, c) in enumerate(lms[i:i + 512]):
                inp[k, 3, r, c] = 1.0
            _, v = net(torch.from_numpy(inp))
            out.append(v.reshape(-1).numpy())
    return np.concatenate(out)


def auc_score(y, s):
    """rank-based AUC（允许并列，用平均秩）"""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind='mergesort')
    r = np.empty(len(s))
    # 平均秩处理并列
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        r[order[i:j + 1]] = avg
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration(p, y, bins=10):
    """p 分 10 档 → 实际胜率 / 平均预测 / 样本数 / ECE"""
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] + (1e-9 if i == bins - 1 else 0))
        if m.sum() == 0:
            rows.append((float(edges[i]), float(edges[i + 1]), 0, None, None))
            continue
        act = float(y[m].mean())
        pred = float(p[m].mean())
        rows.append((float(edges[i]), float(edges[i + 1]), int(m.sum()), round(act, 4), round(pred, 4)))
        ece += abs(act - pred) * m.sum() / len(p)
    return rows, float(ece)


def main():
    print('build probe ...', flush=True)
    pos, ys, lms, ply, wid = build_probe()
    print('probe n=%d  y=%.3f  窗口=%s  子数分位(10/50/90)=%s' % (
        len(ys), ys.mean(), {i: int((wid == i).sum()) for i in range(len(WINDOWS))},
        np.percentile(ply, [10, 50, 90]).round(1)), flush=True)

    net = mod.AlphaZeroNet()
    res = []
    for g in WEIGHTS:
        wp = os.path.join(CK, 'weights_it%d_v24.pt' % g)
        if not os.path.exists(wp):
            print('skip missing', g)
            continue
        net.load_state_dict(torch.load(wp, map_location='cpu'))
        net.eval()
        v = fwd_net(net, pos, lms)
        p = (v + 1) / 2
        cal, ece = calibration(p, ys)
        sat95 = float((np.abs(v) > 0.95).mean())
        sat99 = float((np.abs(v) > 0.99).mean())
        uniq = len(np.unique(np.round(v, 3)))
        rec = dict(gen=g,
                   brier=round(float(np.mean((p - ys) ** 2)), 4),
                   acc=round(float(np.mean((p > 0.5) == (ys > 0.5))), 3),
                   auc=round(auc_score(ys, v), 3),
                   ece=round(ece, 4),
                   sat95=round(sat95, 3), sat99=round(sat99, 3),
                   uniq3=uniq, n=len(v),
                   v_std=round(float(v.std()), 3),
                   p_loss=round(float(p[ys == 0].mean()), 3),
                   blind=round(float(np.mean(p[ys == 0] > .8)), 3))
        rec['calibration'] = cal
        # 阶段分解
        for lab, lo, hi in [('0-11', 0, 11), ('12-19', 12, 19), ('20-29', 20, 29), ('30+', 30, 999)]:
            m = (ply >= lo) & (ply <= hi)
            if m.sum() < 5:
                continue
            rec['ply_' + lab] = dict(n=int(m.sum()),
                                     brier=round(float(np.mean((p[m] - ys[m]) ** 2)), 4),
                                     acc=round(float(np.mean((p[m] > .5) == (ys[m] > .5))), 3),
                                     auc=round(auc_score(ys[m], v[m]), 3),
                                     sat95=round(float((np.abs(v[m]) > .95).mean()), 3))
        res.append(rec)
        print('it%-4d brier=%.4f acc=%.3f auc=%.3f ece=%.4f sat95=%.3f sat99=%.3f uniq3=%d v_std=%.3f'
              % (g, rec['brier'], rec['acc'], rec['auc'], rec['ece'], rec['sat95'], rec['sat99'],
                 rec['uniq3'], rec['v_std']), flush=True)
        for lab in ('0-11', '12-19', '20-29', '30+'):
            k = 'ply_' + lab
            if k in rec:
                print('      ply %-6s n=%-5d brier=%.4f acc=%.3f auc=%.3f sat95=%.3f' % (
                    lab, rec[k]['n'], rec[k]['brier'], rec[k]['acc'], rec[k]['auc'], rec[k]['sat95']), flush=True)
        print('      校准:', [(r[3], r[4]) for r in cal if r[2] > 0], flush=True)

    json.dump(res, open('/tmp/value_resolution_probe.json', 'w'), ensure_ascii=False)
    print('saved /tmp/value_resolution_probe.json')


if __name__ == '__main__':
    main()
