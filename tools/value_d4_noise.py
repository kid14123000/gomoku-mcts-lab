#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""value 的「噪声地板」：同一个局面的 8 种对称变换，value 是标量 ⇒ 应该严格相等。
实测 mean|Δv| 就是这个头的方向敏感噪声 —— 任何小于它的差异都不可能被分辨。

同时量「一手差」:|v(child_best) - v(root)| 的典型量级，用来和噪声地板比。
用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_d4_noise.py [gen]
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


def d4_boards(b, lm):
    """8 种 D4 对称 → (board, last_move) 列表。
    ⚠️ last_move 必须用「同一 op 走一遍 one-hot」搬过去（手写旋转公式很容易写反）。"""
    ops = []
    for k in range(4):
        ops.append(lambda a, k=k: np.rot90(a, k))
    for k in range(4):
        ops.append(lambda a, k=k: np.fliplr(np.rot90(a, k)))
    out = []
    for op in ops:
        oh = np.zeros((N, N), dtype=np.int8); oh[lm[0], lm[1]] = 1
        rc = np.argwhere(op(oh) > 0)
        out.append((op(b), (int(rc[0][0]), int(rc[0][1]))))
    return out


def fwd(net, boards, lms):
    out = []
    with torch.no_grad():
        for i in range(0, len(boards), 256):
            b = boards[i:i + 256]
            inp = np.zeros((len(b), 4, 15, 15), dtype=np.float32)
            inp[:, 0] = b > 0
            inp[:, 1] = b < 0
            inp[:, 2] = 1.0
            for k, lm in enumerate(lms[i:i + 256]):
                inp[k, 3, lm[0], lm[1]] = 1.0
            _, v = net(torch.from_numpy(inp))
            out.append(v.reshape(-1).numpy())
    return np.concatenate(out)


def main():
    gen = int(sys.argv[1]) if len(sys.argv) > 1 else 536
    npos = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    net = mod.AlphaZeroNet()
    net.load_state_dict(torch.load(os.path.join(CK, 'weights_it%d_v24.pt' % gen), map_location='cpu'))
    net.eval()

    files = sorted(glob.glob(os.path.join(CK, 'game_data', 'iter*_game_*.pkl')))
    files = [f for f in files if int(os.path.basename(f).split('_')[0][4:]) >= 540]
    rng = np.random.RandomState(11)
    rng.shuffle(files)

    pos, lms = [], []
    for f in files:
        try:
            df = load_df(f)
        except Exception:
            continue
        prev = np.array(df.iloc[0]['board'])
        rows = []
        for _, row in df.iloc[1:].iterrows():
            b = np.array(row['board']); w = np.argwhere((b - prev) != 0); prev = b
            if len(w) != 1: continue
            lm = (int(w[0][0]), int(w[0][1]))
            rows.append((int(row['player']), b.astype(np.int8), lm))
        if len(rows) < 10: continue
        for i in rng.choice(len(rows), size=min(3, len(rows)), replace=False):
            pl, b, lm = rows[i]
            pos.append((pl * b).astype(np.int8)); lms.append(lm)
        if len(pos) >= npos:
            break

    # 每个局面 → 8 个变换
    bs, ls, idx = [], [], []
    for i, (b, lm) in enumerate(zip(pos, lms)):
        for (bb, l2) in d4_boards(b, lm):
            bs.append(bb); ls.append(l2); idx.append(i)
    v = fwd(net, np.array(bs), ls)
    v = v.reshape(len(pos), 8)

    NAMES = ['rot0', 'rot90', 'rot180', 'rot270', 'flip+rot0', 'flip+rot90', 'flip+rot180', 'flip+rot270']
    dv = np.abs(v - v[:, :1])
    off = dv[:, 1:]
    mag0 = np.abs(v[:, 0])
    std8 = v.std(1)
    vavg = v.mean(1)
    flip = float(((np.sign(vavg) != np.sign(v[:, 0])) & (mag0 > 0.05) & (np.abs(vavg) > 0.05)).mean())
    corr = float(np.corrcoef(mag0, off.max(1))[0, 1]) if mag0.std() > 1e-9 else float('nan')

    print('it%d  n=%d 局面 × 8 对称' % (gen, len(pos)))
    print('  逐变换 mean|Δv|: ' + '  '.join('%s %.3f' % (NAMES[i], dv[:, i].mean()) for i in range(1, 8)))
    print('  全体 mean|Δv| = %.4f  max|Δv| = %.4f  doc口径(每局面 max_T 的均值) = %.4f'
          % (off.mean(), off.max(), off.max(1).mean()))
    print('  旋转族 %.4f  镜像族 %.4f' % (off[:, :3].mean(), off[:, 3:].mean()))
    print('  mean|v0| = %.3f  corr(|v0|, max_T|Δv|) = %.3f  8方向 std 中位 %.3f  符号反转 %.1f%%'
          % (mag0.mean(), corr, np.median(std8), flip * 100))
    print('  判据: mean|Δv| <0.02 良好 / >0.05 有问题 ⇒ 实测 %.3f' % off.mean())
    json.dump({'gen': gen, 'n': len(pos),
               'per_transform': {NAMES[i]: {'mean': float(dv[:, i].mean()), 'max': float(dv[:, i].max())}
                                 for i in range(8)},
               'mean_abs_dv': float(off.mean()), 'max_abs_dv': float(off.max()),
               'doc_dev_mean': float(off.max(1).mean()),
               'mag0_mean': float(mag0.mean()), 'corr': corr,
               'std8_med': float(np.median(std8)), 'sign_flip': flip,
               'v': v.tolist()},
              open('/tmp/value_d4_noise.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
