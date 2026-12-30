#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KataGo 的 FPU（First Play Urgency）在 v24 上会怎么改 —— 只用 wrapper，不改 v24 代码。

KataGo 的 FPU（cpp/search/searchexplorehelpers.cpp:265-321）：
    未访问子节点的 utility 不是 0，而是
        fpuValue = parentUtility − fpuReductionMax * sqrt(policyProbMassVisited)
    （parentUtility = 父节点自己的估值；policyProbMassVisited = 已访问子节点的 prior 之和）
v24 现状：q[s] 是零矩阵 → 未访问子 Q=0 → 相当于 "FPU = 0"（AlphaGo 式，永远中性）。
本脚本：在每次进入某节点时把未访问子节点的 q 预置成 FPU 值（count=0 时首次访问会
       q += (v−q)/1 = v 把预设值冲掉，所以只影响「第一次选谁」），其它完全走原 search。

对照三组：
  A  基线（v24 原样：未访问=0）
  B  FPU：parentUtility − R*sqrt(mass),  R=fpuReductionMax
  C  FPU 但 R=0（只换父值，不减；分离「父值」与「缩减」各自的作用）

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/fpu_probe.py [gen] [npos] [sims]
"""
import importlib.util
import math
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_s = importlib.util.spec_from_file_location('vrp', os.path.join(HERE, 'value_resolution_probe.py'))
vrp = importlib.util.module_from_spec(_s); _s.loader.exec_module(vrp)
import torch
import gym

mod = vrp.mod
GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 536
NPOS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SIM = int(sys.argv[3]) if len(sys.argv) > 3 else 800
NET_KW = {'conv_filters': [128], 'residual_filters': [[128, 128]] * 8}
W = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24/weights_it%d_v24.pt' % GEN)


def make_agent():
    mod.device = torch.device('cpu')
    env = gym.make('Gomuku-v0')
    a = mod.AlphaZeroAgent(env=env, kwargs=dict(NET_KW), sim_count=SIM,
                           batches=1, batch_size=8, disable_compile=True)
    a.net.load_state_dict(torch.load(W, map_location='cpu'))
    a.net.to(mod.device)
    a.net.eval()
    return a


def run(a, canon, lm, fpu_R=None, root_R=None):
    """跑一次 decide(sim×)。fpu_R=None ⇒ 基线(v24 原样)。
    返回根 N/Q/policy/prob 与选中着。"""
    a.reset_mcts()
    if fpu_R is not None:
        root_s = canon.tobytes()
        nnval = {}
        orig = a.search

        def wrapped(board, prior_noise=False, last_move=None, player=None):
            s = board.tobytes()
            fresh = s not in a.policy
            out = orig(board, prior_noise=prior_noise, last_move=last_move, player=player)
            if fresh:
                nnval[s] = float(out)          # 该节点展开时的 NN 估值（mover 视角）
            if not fresh:
                cnt = a.count[s]
                tot = float(cnt.sum())
                unv = (a.valid[s] > 0) & (cnt == 0)
                if unv.any():
                    if tot > 0:
                        pu = float((cnt * a.q[s]).sum() / tot)
                    else:
                        pu = nnval.get(s, 0.0)
                    mass = float(a.policy[s][cnt > 0].sum())
                    R = (root_R if (s == root_s and root_R is not None) else fpu_R)
                    a.q[s][unv] = pu - R * math.sqrt(max(0.0, mass))
            return out

        a.search = wrapped
    try:
        loc, prob = a.decide((canon.astype(np.int8), 1), return_prob=True, noise=False,
                             temperature=0.0, move_no=5, last_move=lm)
    finally:
        if fpu_R is not None:
            a.search = orig
    s = canon.tobytes()
    N = a.count[s].astype(np.float64)
    Q = a.q[s].astype(np.float64)
    tot = N.sum()
    vis = N > 0
    ent = float(-(N[vis] / tot * np.log(N[vis] / tot)).sum())
    return dict(loc=[int(loc[0]), int(loc[1])], top1=float(N.max() / tot),
                ent=ent, nvis=int(vis.sum()), tot=float(tot),
                n1=float((N == 1).sum() / max(1, vis.sum())),
                qmax=float(Q[vis].max()), rootq=float((N / tot * Q).sum()),
                N=N, Q=Q)


def main():
    pos, ys, lms, ply, wid = vrp.build_probe()
    rng = np.random.RandomState(0)
    picks = []
    for lo, hi in [(2, 12), (13, 25), (26, 40), (41, 90)]:
        idx = np.where((ply >= lo) & (ply <= hi))[0]
        if len(idx) == 0:
            continue
        picks += list(rng.choice(idx, size=max(1, NPOS // 4), replace=False))
    a = make_agent()
    print('权重 it%d  sim=%d  局面 %d  手数 %s' % (GEN, SIM, len(picks), [int(ply[i]) for i in picks]))
    print('\n%3s | %-34s | %-34s | %-34s' % ('ply', 'A 基线 (未访问=0)', 'B FPU R=0.2', 'C FPU R=0 (只换父值)'))
    print('%3s | %-34s | %-34s | %-34s' % ('', '着法 top1 熵 nvis 1访% 根Q', '着法 top1 熵 nvis 1访% 根Q', '着法 top1 熵 nvis 1访% 根Q'))
    t0 = time.time()
    rows = []
    for i in picks:
        outs = []
        for kw in (dict(fpu_R=None), dict(fpu_R=0.2, root_R=0.2), dict(fpu_R=0.0, root_R=0.0)):
            r = run(a, pos[i], lms[i], **kw)
            outs.append(r)
        rows.append((int(ply[i]), outs))
        def fmt(r):
            return '%s %.2f %.2f %3d %.2f %+.3f' % (
                'ABCDEFGHIJKLMNO'[r['loc'][1]] + str(15 - r['loc'][0]),
                r['top1'], r['ent'], r['nvis'], r['n1'], r['rootq'])
        print('%3d | %-34s | %-34s | %-34s' % (ply[i], fmt(outs[0]), fmt(outs[1]), fmt(outs[2])))
    print('\n用时 %.0fs' % (time.time() - t0))

    # 汇总
    def avg(idx, k):
        return float(np.mean([r[idx][k] for _, r in rows]))
    print('\n%-22s %10s %10s %10s' % ('平均', 'A', 'B(R=.2)', 'C(R=0)'))
    for k in ('top1', 'ent', 'nvis', 'n1', 'rootq'):
        print('%-22s %10.3f %10.3f %10.3f' % (k, avg(0, k), avg(1, k), avg(2, k)))
    chg = sum(1 for _, r in rows if r[0]['loc'] != r[1]['loc'])
    chg2 = sum(1 for _, r in rows if r[0]['loc'] != r[2]['loc'])
    print('\n着法变了: B vs 基线 %d/%d ,  C vs 基线 %d/%d' % (chg, len(rows), chg2, len(rows)))


if __name__ == '__main__':
    main()
