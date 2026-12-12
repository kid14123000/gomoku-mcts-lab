#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为什么 it277 选了 N10 但 Q(N10) 是负的？

三组对照：
  A. 根局面 800 sim 的完整 Q 分布 —— N10 的 Q 在自己那批候选里排第几？和根 v 比怎样？
  B. 同一局面 3000 sim —— Q(N10) 会不会翻正？
  C. 让 it277 自己往下走（不加成），逐手记 Q，看 Q 从第几手开始翻正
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

ag = m.AlphaZeroAgent(env=env, kwargs=dict(conv_filters=[128], residual_filters=[[128, 128]] * 8),
                      sim_count=800, batches=1, batch_size=8, disable_compile=True)
wp = os.path.join(REPO, 'weights', f'weights_it{W}_v24.pt')
if not os.path.exists(wp):
    wp = os.path.expanduser(f'~/v24d_m4/gomoku_checkpoints_v24/weights_it{W}_v24.pt')
ag.net.load_state_dict(torch.load(wp, map_location='cpu')); ag.net.eval()
print(f'权重 it{W}  ({os.path.basename(wp)})\n')

items = json.load(open(os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json')))
POS = [x for x in items if x.get('name') == '题目:VCF题'][0]
BASE = [(s['r'], s['c'], s['v']) for s in POS['stones']]
LINE = [(5,13),(5,12),(6,10),(7,9),(8,10),(7,10),(7,11),(6,12),(6,11),(8,11),(3,11)]


def board_of(st):
    b = np.zeros((N, N), np.int8)
    for r, c, v in st:
        b[r, c] = v
    return b


def prior(b, player, last):
    pis, vs = ag.predict((player * b).astype(np.int8)[None],
                         last_moves=np.array([last]) if last else None, players=player)
    pi = np.exp(np.asarray(pis[0])).reshape(N, N) * (b == 0)
    s = pi.sum()
    return (pi / s if s > 0 else pi), float(np.asarray(vs[0]).reshape(-1)[0])


def decide(b, player, last, sim, seed=0):
    """跑一次完整 decide，返回 (chosen, count, q, root_v, prob)"""
    ag.reset_mcts(); ag.sim_count = sim
    np.random.seed(seed)
    pi, v = prior(b, player, last)
    s = (player * b).astype(np.int8).tobytes()
    ag.policy[s] = pi.astype(np.float32)
    ag.valid[s] = (b == 0).astype(np.float32)
    ag.count[s] = np.zeros((N, N)); ag.q[s] = np.zeros((N, N)); ag.winner[s] = None
    loc, prob = ag.decide((b, player), return_prob=True, noise=False, temperature=0.0,
                          greedy=True, last_move=np.array(last) if last else None)
    return loc, ag.count[s].copy(), ag.q[s].copy(), v, prob


# ── A. 根局面 800 sim 的 Q 分布 ──────────────────────────────────────
print('=' * 78)
print('A. 根局面 800 sim：Q 到底谁高谁低')
b = board_of(BASE); last = (BASE[-1][0], BASE[-1][1])
loc, cnt, q, v, prob = decide(b, -1, last, 800)
print(f'  根 v（白视角）= {v:+.4f}   ← 不落子时 value 对这一局的总判断')
print(f'  decide 选中 {co(*loc)}（N={int(cnt[loc])}, prob={prob[loc]*100:.1f}%, Q={q[loc]:+.4f}）')

vis = [(r, c) for r in range(N) for c in range(N) if cnt[r, c] > 0]
vis.sort(key=lambda p: -cnt[p])
print(f'\n  有访问的点 {len(vis)} 个。按 N 排序取前 12，同时给出该点的 Q 名次：')
qorder = sorted(vis, key=lambda p: -q[p])
qrank = {p: i + 1 for i, p in enumerate(qorder)}
print(f'  {"点":<5}{"N":>6}{"Q":>10}{"Q名次":>7}   说明')
for p in vis[:12]:
    tag = ''
    if p == (5, 13): tag = '← 标注正解 N10'
    elif p == (3, 7): tag = '← H12（防守点）'
    print(f'  {co(*p):<5}{int(cnt[p]):>6}{q[p]:>+10.4f}{qrank[p]:>7}   {tag}')

n10q_rank = qrank[(5, 13)]
n10_q = q[(5, 13)]
print(f'\n  N10 的 Q = {n10_q:+.4f}，在 {len(vis)} 个被访问点里 Q 排第 {n10q_rank}')
print(f'  Q(N10) − 根v = {n10_q - v:+.4f}   ← 相对"这一步值不值"')
print(f'  Q 最高的是 {co(*qorder[0])} {q[qorder[0]]:+.4f}；'
      f'Q 最低的是 {co(*qorder[-1])} {q[qorder[-1]]:+.4f}')

# ── B. 3000 sim ─────────────────────────────────────────────────────
print('\n' + '=' * 78)
print('B. 同一局面 3000 sim：Q(N10) 会不会翻正')
loc3, cnt3, q3, v3, prob3 = decide(b, -1, last, 3000)
vis3 = [(r, c) for r in range(N) for c in range(N) if cnt3[r, c] > 0]
qo3 = sorted(vis3, key=lambda p: -q3[p]); qr3 = {p: i + 1 for i, p in enumerate(qo3)}
print(f'  选中 {co(*loc3)}  N(N10)={int(cnt3[5,13])}  根v={v3:+.4f}')
print(f'  Q(N10) = {q3[5,13]:+.4f}  Q名次 {qr3.get((5,13),0)}/{len(vis3)}  '
      f'Q(N10)−根v = {q3[5,13]-v3:+.4f}')
print(f'  Q 最高 {co(*qo3[0])} {q3[qo3[0]]:+.4f}')

# ── C. 不加成自走 11 手，逐手记 Q ────────────────────────────────────
print('\n' + '=' * 78)
print('C. it277 不加成自走（每步 800 sim）：Q 从第几手翻正')
b = board_of(BASE); last = (BASE[-1][0], BASE[-1][1]); side = -1
print(f'  {"手":>3} {"方":<3}{"选中":<6}{"应走":<6}{"":<3}{"N":>5}{"Q(选中)":>10}{"根v":>10}')
for ply, correct in enumerate(LINE, 1):
    loc, cnt, q, v, prob = decide(b, side, last, 800)
    ok = '✓' if loc == correct else '✗'
    print(f'  {ply:>3} {"白" if side==-1 else "黑":<3}{co(*loc):<6}{co(*correct):<6}{ok:<3}'
          f'{int(cnt[loc]):>5}{q[loc]:>+10.4f}{v:>+10.4f}')
    if loc != correct:
        print(f'      ↑ 分叉了（应 {co(*correct)}）')
    b[loc] = side; last = loc; side = -side
