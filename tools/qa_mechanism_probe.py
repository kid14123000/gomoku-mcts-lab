#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qa 到底怎么来的：把 value_hat 的求和拆开看。

训练侧 value_hat（Gomoku-v0_pt_v24b.py:398-411）:
    qa = Σ_a (count[s][a] / Σ_b count[s][b]) · q[s][a]
    权重 = 访问计数分布 = decide() 里那个 prob（= policy 训练目标本身），**不是**网络的 policy prior。

本脚本对真实局面跑 decide()（800 sim，与自对弈同参），把同一个 q 表用三种权重求和：
    qa_N    = Σ (N/ΣN)·Q      ← 训练代码实际用的（count 加权）
    qa_P    = Σ (P/ΣP)·Q      ← 用户猜的「q表 × policy(prior)」
    qa_unif = mean over 访问过的点 Q
再和网络根值 v_root 比。另外记 π 的熵 / top1 占比 / 访问点数，
以及 noise=True（真实自对弈根先验加 Dirichlet）时 qa 的变化。

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/qa_mechanism_probe.py [gen] [npos]
"""
import importlib.util
import os
import sys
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
NPOS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SIM = 800
NET_KW = {'conv_filters': [128], 'residual_filters': [[128, 128]] * 8}
W = os.path.expanduser('~/v24d_m4/gomoku_checkpoints_v24/weights_it%d_v24.pt' % GEN)


def make_agent(sim=SIM):
    mod.device = torch.device('cpu')
    env = gym.make('Gomuku-v0')
    a = mod.AlphaZeroAgent(env=env, kwargs=dict(NET_KW), sim_count=sim,
                           batches=1, batch_size=8, disable_compile=True)
    a.net.load_state_dict(torch.load(W, map_location='cpu'))
    a.net.to(mod.device)
    a.net.eval()
    return a


def one(a, canon, lm, noise):
    """跑一次 decide，返回根节点的各项统计。canon 是 canonical 盘面（player=1 视角）。"""
    a.reset_mcts()
    board = canon.astype(np.int8)
    obs = (board, 1)
    loc, prob = a.decide(obs, return_prob=True, noise=noise, temperature=0.0,
                         move_no=5, last_move=lm)
    s = (1 * board).tobytes()
    N = a.count[s].astype(np.float64)
    Q = a.q[s].astype(np.float64)
    P = a.policy[s].astype(np.float64)          # 根先验（noise=True 时已被改写）
    vis = N > 0
    tot = N.sum()
    qa_N = float((N / tot * Q).sum())
    qa_P = float((P[vis] / P[vis].sum() * Q[vis]).sum()) if P[vis].sum() > 0 else float('nan')
    qa_unif = float(Q[vis].mean()) if vis.any() else float('nan')
    nz = N[vis]
    ent = float(-(nz / tot * np.log(nz / tot)).sum())
    v_root = float(np.asarray(a.predict_inference(canon[None], [lm], 1)[1]).reshape(-1)[0])
    return dict(qa_N=qa_N, qa_P=qa_P, qa_unif=qa_unif, v_root=v_root,
                nvis=int(vis.sum()), top1=float(nz.max() / tot), ent=ent,
                tot=tot, qa_hat=a.value_hat(obs), Q=Q[vis], N=N[vis], P=P[vis])


def main():
    pos, ys, lms, ply, wid = vrp.build_probe()
    rng = np.random.RandomState(0)
    # 按手数分层取点，覆盖开局/中盘/残局
    picks = []
    for lo, hi in [(2, 12), (13, 25), (26, 40), (41, 90)]:
        idx = np.where((ply >= lo) & (ply <= hi))[0]
        if len(idx) == 0:
            continue
        picks += list(rng.choice(idx, size=max(1, NPOS // 4), replace=False))
    print('权重 it%d  sim=%d  局面 %d 个  手数 %s' % (GEN, SIM, len(picks), [int(ply[i]) for i in picks]))

    a = make_agent()
    print('\n--- A. noise=False（干净机制）---')
    print('%3s %4s | %8s %8s %8s | %8s %8s | %5s %5s %5s' % (
        'ply', 'nvis', 'qa_N', 'qa_P', 'qa_unif', 'v_root', 'qa_hat', 'top1', 'ent', 'sumN'))
    rows = []
    for i in picks:
        r = one(a, pos[i], lms[i], noise=False)
        rows.append(r)
        print('%3d %4d | %+8.4f %+8.4f %+8.4f | %+8.4f %+8.4f | %5.2f %5.2f %5.0f' % (
            ply[i], r['nvis'], r['qa_N'], r['qa_P'], r['qa_unif'],
            r['v_root'], r['qa_hat'], r['top1'], r['ent'], r['tot']))

    qaN = np.array([r['qa_N'] for r in rows]); qaP = np.array([r['qa_P'] for r in rows])
    qaU = np.array([r['qa_unif'] for r in rows]); vr = np.array([r['v_root'] for r in rows])
    print('\n均值: qa_N %+.4f  qa_P %+.4f  qa_unif %+.4f  v_root %+.4f' % (
        qaN.mean(), qaP.mean(), qaU.mean(), vr.mean()))
    print('|qa_N − qa_P|   mean %.4f  max %.4f' % (np.abs(qaN - qaP).mean(), np.abs(qaN - qaP).max()))
    print('|qa_N − qa_unif| mean %.4f  max %.4f' % (np.abs(qaN - qaU).mean(), np.abs(qaN - qaU).max()))
    print('|qa_N − v_root| mean %.4f  max %.4f' % (np.abs(qaN - vr).mean(), np.abs(qaN - vr).max()))
    print('corr(qa_N, v_root) = %.4f' % np.corrcoef(qaN, vr)[0, 1])
    # 访问点数 vs 合法点数
    print('visit 点数 min/med/max = %d/%d/%d' % (
        min(r['nvis'] for r in rows), int(np.median([r['nvis'] for r in rows])),
        max(r['nvis'] for r in rows)))

    print('\n--- B. noise=True（真实自对弈：根先验混 Dirichlet 0.25×α=0.03）---')
    for i in picks[:6]:
        r0 = one(a, pos[i], lms[i], noise=False)
        r1 = one(a, pos[i], lms[i], noise=True)
        print('ply %3d  qa_N %+8.4f → %+8.4f (Δ %+.4f)  ent %.2f → %.2f  top1 %.2f → %.2f' % (
            ply[i], r0['qa_N'], r1['qa_N'], r1['qa_N'] - r0['qa_N'],
            r0['ent'], r1['ent'], r0['top1'], r1['top1']))


if __name__ == '__main__':
    main()
