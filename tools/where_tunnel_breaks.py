#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q(N10) 为什么是负的？定位到"隧道在哪一层断掉"。

做法: 从根走 N10 → M10，到第 3 手（白，应走 K9）的那个节点，
      dump 它自己的访问分布 —— 看 K9 拿到多少、谁抢走了。
"""
import importlib.util, json, os, sys
import numpy as np, torch, gym, warnings
warnings.filterwarnings('ignore')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('v24', os.path.join(REPO, 'vendor', 'Gomoku-v0_pt_v24.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.device = torch.device('cpu')
env = gym.make('Gomuku-v0'); N = 15
LET = 'ABCDEFGHIJKLMNO'
co = lambda r, c: f"{LET[c]}{N-r}"
W = sys.argv[1] if len(sys.argv) > 1 else '277'
SIMS = int(sys.argv[2]) if len(sys.argv) > 2 else 800

ag = m.AlphaZeroAgent(env=env, kwargs=dict(conv_filters=[128], residual_filters=[[128, 128]] * 8),
                      sim_count=SIMS, batches=1, batch_size=8, disable_compile=True)
wp = os.path.join(REPO, 'weights', f'weights_it{W}_v24.pt')
ag.net.load_state_dict(torch.load(wp, map_location='cpu')); ag.net.eval()

items = json.load(open(os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json')))
POS = [x for x in items if x.get('name') == '题目:VCF题'][0]
b = np.zeros((N, N), np.int8)
for s in POS['stones']:
    b[s['r'], s['c']] = s['v']
last = (POS['stones'][-1]['r'], POS['stones'][-1]['c'])

# 用原版 decide 一路走到第 3 手，让树自然生长（不预置）
ag.reset_mcts(); ag.sim_count = SIMS

def show(tag, b, player, last, want, want_p):
    loc, prob = ag.decide((b, player), return_prob=True, noise=False, temperature=0.0,
                          greedy=True, last_move=np.array(last))   # ⚠ 必须裸 (r,c); 套一层变 3 维直接崩
    s = (player * b).astype(np.int8).tobytes()
    cnt, q, pol = ag.count[s], ag.q[s], ag.policy[s]
    vis = [(r, c) for r in range(N) for c in range(N) if cnt[r, c] > 0]
    vis.sort(key=lambda p: -cnt[p])
    print(f'\n--- {tag} ---')
    print(f'  decide 选中 {co(*loc)} (应 {co(*want)}) · 根节点 ΣN={int(cnt.sum())} · 访问 {len(vis)} 点')
    print(f'  {"点":<5}{"P":>9}{"N":>6}{"N占比":>8}{"Q":>10}   备注')
    for p in vis[:10]:
        note = ''
        if p == want: note = '← 正解'
        elif p in want_p: note = '← 后续链上也会用到的点'
        print(f'  {co(*p):<5}{pol[p]:>9.4f}{int(cnt[p]):>6}{cnt[p]/max(1,cnt.sum())*100:>7.1f}%{q[p]:>+10.4f}   {note}')
    # 正解点单独一行（哪怕没进前 10）
    if want not in vis[:10]:
        print(f'  {co(*want):<5}{pol[want]:>9.4f}{int(cnt[want]):>6}{cnt[want]/max(1,cnt.sum())*100:>7.1f}%'
              f'{q[want]:>+10.4f}   ← 正解（没进前 10）')
    print(f'  正解点占本层访问 {cnt[want]/max(1,cnt.sum())*100:.1f}%')
    return loc, s, cnt, q

# 根
loc1, s1, c1, q1 = show('第 1 手（白，应 N10）', b, -1, last, (5, 13), [])
if loc1 != (5, 13):
    print('  !! 根就没选 N10，后面不用看了'); sys.exit(0)
b[loc1] = -1; last = loc1

loc2, s2, c2, q2 = show('第 2 手（黑，应 M10）', b, 1, last, (5, 12), [(6, 10)])
b[loc2] = 1; last = loc2

loc3, s3, c3, q3 = show(f'第 3 手（白，应 K9）—— 隧道就在这里', b, -1, last, (6, 10), [(7, 9), (8, 10)])
