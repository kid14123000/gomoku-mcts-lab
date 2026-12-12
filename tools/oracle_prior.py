#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""oracle_prior.py —— 手工抬高指定点的 policy 先验，看 MCTS 能否自己走完强制链

目的：区分「policy 不知道」和「value 也不认」。
  * 只抬先验、不碰 value/搜索 —— 如果抬高后搜索就选对了、并且 Q 跟着变好，
    说明瓶颈在 policy；如果抬了还是选不出来（Q 依旧 −0.93），说明 value 也不认。
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import gym

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('v24', os.path.join(REPO, 'vendor', 'Gomoku-v0_pt_v24.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.device = torch.device('cpu')
env = gym.make('Gomuku-v0')
N = 15
LET = 'ABCDEFGHIJKLMNO'
co = lambda r, c: f"{LET[c]}{N - r}"

WNAME = sys.argv[1] if len(sys.argv) > 1 else 'it361'
ag = m.AlphaZeroAgent(env=env, kwargs=dict(conv_filters=[128], residual_filters=[[128, 128]] * 8),
                      sim_count=800, batches=1, batch_size=8, disable_compile=True)
ag.net.load_state_dict(torch.load(os.path.join(REPO, 'weights', f'weights_{WNAME}_v24.pt'),
                                  map_location='cpu'))
ag.net.eval()

items = json.load(open(os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json')))
POS = [x for x in items if x.get('name') == '题目:VCF题'][0]
BASE = [(s['r'], s['c'], s['v']) for s in POS['stones']]
# Rapfi 强制线
LINE = [(5, 13), (5, 12), (6, 10), (7, 9), (8, 10), (7, 10), (7, 11), (6, 12), (6, 11), (8, 11), (3, 11)]


def board_of(stones):
    b = np.zeros((N, N), np.int8)
    for r, c, v in stones:
        b[r, c] = v
    return b


def raw_prior(b, player, last):
    canon = (player * b).astype(np.int8)
    pis, _ = ag.predict(canon[None], last_moves=np.array([last]), players=player)
    pi = np.exp(np.asarray(pis[0])).reshape(N, N) * (b == 0)
    return pi / pi.sum(), canon


def decide_with_boost(b, player, last, target=None, want_p=None):
    """target=(r,c) 把这个点的先验抬到 want_p（其余按比例缩），再跑一次 decide"""
    ag.reset_mcts()
    pi, canon = raw_prior(b, player, last)
    if target is not None and want_p is not None:
        t = pi[target]
        w = (want_p - t) / (1.0 - t) if t < 1 else 0.0
        w = float(np.clip(w, 0.0, 1.0))
        e = np.zeros_like(pi); e[target] = 1.0
        pi = (1 - w) * pi + w * e
    s = canon.tobytes()
    legal = (b == 0).astype(np.float32)
    ag.policy[s] = pi.astype(np.float32)      # 预置，search 会直接用
    ag.valid[s] = legal
    ag.count[s] = np.zeros((N, N), dtype=float)
    ag.q[s] = np.zeros((N, N), dtype=float)
    ag.winner[s] = None
    loc, prob = ag.decide((b, player), return_prob=True, noise=False, temperature=0.0,
                          greedy=True, last_move=np.array(last))
    return tuple(loc), ag.count[s], ag.q[s], prob


def show(tag, loc, cnt, q, ref=None):
    extra = ''
    if ref is not None:
        extra = f" | 目标点 {co(*ref)}: N={int(cnt[ref])} Q={q[ref]:+.4f}"
    print(f"  {tag:<26s} 选 {co(*loc):<5s} N={int(cnt[loc]):>4d} Q={q[loc]:+.4f}{extra}")
    return extra


print(f"权重 {WNAME}   局面: 题目:VCF题（白先）   正确首手 N10\n")

# ── A. 只抬根层 N10 ────────────────────────────────
print("A. 只抬根层 N10 的先验（value 不动）")
b = board_of(BASE); last = (BASE[-1][0], BASE[-1][1])
print("  基准（原样）")
loc, cnt, q, _ = decide_with_boost(b, -1, last)
show("800 sim, 不抬", loc, cnt, q, (5, 13))
for want in (0.10, 0.30):
    for sim in (800,):
        ag.sim_count = sim
        loc, cnt, q, prob = decide_with_boost(b, -1, last, (5, 13), want)
        ok = '✓' if loc == (5, 13) else '✗'
        print(f"  {'':26s} N10 先验抬到 {want:.2f} → 选 {co(*loc):<5s} {ok} "
              f"N(N10)={int(cnt[5,13]):>4d} Q(N10)={q[5,13]:+.4f} prob={prob[5,13]*100:>5.1f}%")

# ── B. 抬到多少才够 ────────────────────────────────
print("\nB. 只抬根层 N10（3000 sim，看会不会自己涨上去）")
ag.sim_count = 3000
for want in (0.10,):
    loc, cnt, q, prob = decide_with_boost(b, -1, last, (5, 13), want)
    print(f"  N10 先验 {want:.2f} → 选 {co(*loc):<5s} N(N10)={int(cnt[5,13]):>4d} "
          f"占比 {cnt[5,13]/cnt.sum()*100:>4.1f}%  Q={q[5,13]:+.4f}")

# ── C. 整条链都抬（N10 / K9 / K7）───────────────────
print("\nC. 抬 N10 + K9 + K7（各自那一层抬到同一目标），跑完整局")
for want in (0.30,):
    print(f"\n  --- 三手都抬到先验 {want:.2f}，每步 800 sim")
    ag.sim_count = 800
    b = board_of(BASE); last = (BASE[-1][0], BASE[-1][1]); side = -1
    stones = list(BASE)
    for ply, correct in enumerate(LINE, 1):
        boost = correct if (side == -1 and ply in (1, 3, 5)) else None
        if boost:
            loc, cnt, q, prob = decide_with_boost(b, side, last, boost, want)
        else:
            loc, cnt, q, prob = decide_with_boost(b, side, last)
        tag = f"{ply:>2d}. {'白' if side==-1 else '黑'}"
        hit = '✓' if loc == correct else f'✗(应{co(*correct)})'
        p = float(prob[loc])
        print(f"  {tag} 选 {co(*loc):<5s} N={int(cnt[loc]):>3d} Q={q[loc]:+.4f} "
              f"prob={p*100:>5.1f}%  {hit}")
        b[loc] = side; stones.append((loc[0], loc[1], side)); last = loc; side = -side
        # 判终局
        for r in range(N):
            for c in range(N):
                pass
        if abs(b.sum()) >= 5:
            pass
    print("  （链走完 11 手）")
