#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""value 头的「局内分辨率」：同一个局面枚举 225 个落点，看 value 能不能把好落点和坏落点分开。

对每个局面：
  - v_root: 当前局面 value（行棋方视角）
  - 对每个空点 a: 落子后换手 → v_child(对手视角) → 取负 = 我的视角
  - spread = max-min；std；在 0.01 / 0.05 精度下的不同取值数；best 与 median 之差；
    「离最好 0.01 以内」的落点数；gain_best = max - v_root

判读：如果 225 个落点几乎同一个值（std 很小、distinct 很少），说明 value 在内部分辨不出好坏；
      spread 大但乱跳（无 structural 意义），说明它只是噪声大。

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_within_probe.py [weight_gen]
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

N = 15
LET = 'ABCDEFGHIJKLMNO'


def co(r, c):
    return LET[c] + str(N - r)


def load_net(gen):
    net = mod.AlphaZeroNet()
    wp = os.path.join(CK, 'weights_it%d_v24.pt' % gen)
    net.load_state_dict(torch.load(wp, map_location='cpu'))
    net.eval()
    return net


def fwd(net, boards, lms):
    """boards: (n,15,15) canonical int8; lms: list of (r,c)"""
    out = []
    with torch.no_grad():
        for i in range(0, len(boards), 256):
            b = boards[i:i + 256]
            inp = np.zeros((len(b), 4, 15, 15), dtype=np.float32)
            inp[:, 0] = b > 0
            inp[:, 1] = b < 0
            inp[:, 2] = 1.0
            for k, lm in enumerate(lms[i:i + 256]):
                if lm is not None:
                    inp[k, 3, lm[0], lm[1]] = 1.0
            _, v = net(torch.from_numpy(inp))
            out.append(v.reshape(-1).numpy())
    return np.concatenate(out)


def main():
    gen = int(sys.argv[1]) if len(sys.argv) > 1 else 536
    npos = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    net = load_net(gen)
    rng = np.random.RandomState(7)

    files = sorted(glob.glob(os.path.join(CK, 'game_data', 'iter*_game_*.pkl')))
    files = [f for f in files if int(os.path.basename(f).split('_')[0][4:]) >= 540]
    rng.shuffle(files)

    samples = []
    for f in files:
        try:
            df = load_df(f)
        except Exception:
            continue
        prev = np.array(df.iloc[0]['board'])
        rows = []
        for _, row in df.iloc[1:].iterrows():
            b = np.array(row['board'])
            where = np.argwhere((b - prev) != 0)
            prev = b
            if len(where) != 1:
                continue
            lm = (int(where[0][0]), int(where[0][1]))
            rows.append((int(row['player']), b.astype(np.int8), lm, int(row['winner'])))
        if len(rows) >= 20:
            samples.append(rows)
        if len(samples) >= 25:
            break

    allres = []
    for gi, rows in enumerate(samples):
        # 每局取 2~3 个不同阶段的局面
        picks = rng.choice(len(rows), size=min(3, len(rows)), replace=False)
        for i in picks:
            player, b, lm, winner = rows[i]
            ply = int((b != 0).sum())
            if ply < 4:
                continue
            v_root = float(fwd(net, (player * b).astype(np.int8)[None], [lm])[0])
            empt = [(r, c) for r in range(N) for c in range(N) if b[r, c] == 0]
            if not empt:
                continue
            bs = []
            lms = []
            for (r, c) in empt:
                b2 = b.copy()
                b2[r, c] = player
                bs.append((-player * b2).astype(np.int8))   # 对手视角
                lms.append((r, c))
            v_child = fwd(net, np.array(bs), lms)
            mine = -v_child                                  # 换成我的视角
            spread = float(mine.max() - mine.min())
            std = float(mine.std())
            d01 = len(np.unique(np.round(mine, 2)))
            d001 = len(np.unique(np.round(mine, 3)))
            gap_best_med = float(mine.max() - np.median(mine))
            within01 = int((mine >= mine.max() - 0.01).sum())
            within05 = int((mine >= mine.max() - 0.05).sum())
            gain_best = float(mine.max() - v_root)
            allres.append(dict(ply=ply, n_legal=len(empt), v_root=round(v_root, 4),
                               spread=round(spread, 4), std=round(std, 4),
                               distinct_001=d01, distinct_0001=d001,
                               gap_best_med=round(gap_best_med, 4),
                               within01=within01, within05=within05,
                               gain_best=round(gain_best, 4)))
        if (gi + 1) % 5 == 0:
            print('  ... %d/%d 局, 已采 %d 个局面' % (gi + 1, len(samples), len(allres)), flush=True)

    if not allres:
        print('没有样本'); return
    arr = {k: np.array([r[k] for r in allres]) for k in allres[0]}
    print('\n=== it%d 局内分辨率（%d 个局面）===' % (gen, len(allres)))
    print('  v_root 均值 %.3f  |  225 落点 value: spread 中位 %.3f  std 中位 %.3f' % (
        arr['v_root'].mean(), np.median(arr['spread']), np.median(arr['std'])))
    print('  不同取值数(0.01): 中位 %d  最小 %d  最大 %d' % (
        np.median(arr['distinct_001']), arr['distinct_001'].min(), arr['distinct_001'].max()))
    print('  best-median 差 中位 %.3f   | 离最好 0.01 内的落点数 中位 %d  | 0.05 内 中位 %d' % (
        np.median(arr['gap_best_med']), np.median(arr['within01']), np.median(arr['within05'])))
    print('  gain_best (最优落点相对根) 均值 %+.3f 中位 %+.3f max %+.3f' % (
        arr['gain_best'].mean(), np.median(arr['gain_best']), arr['gain_best'].max()))
    for lab, lo, hi in [('4-11', 4, 11), ('12-19', 12, 19), ('20-29', 20, 29), ('30+', 30, 999)]:
        m = (arr['ply'] >= lo) & (arr['ply'] <= hi)
        if m.sum() == 0: continue
        print('  ply %-5s n=%-3d spread中位 %.3f  取值数中位 %d  gain_best 均值 %+.3f' % (
            lab, int(m.sum()), np.median(arr['spread'][m]), int(np.median(arr['distinct_001'][m])),
            arr['gain_best'][m].mean()))
    json.dump(allres, open('/tmp/value_within_probe.json', 'w'), ensure_ascii=False)
    print('saved /tmp/value_within_probe.json')


if __name__ == '__main__':
    main()
