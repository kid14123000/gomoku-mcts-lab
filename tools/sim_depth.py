#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q 是"平均回报"，而这局赢下来要靠 11 手全走通。
量：800 次模拟里，有几条真的走到底（撞上终局），其余停在第几手、返回什么值。

做法: 包一层 search，维护深度栈。每次顶层调用开一条记录，
     路径上任何一层撞到终局就标 term=True。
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
BASE = [(s['r'], s['c'], s['v']) for s in POS['stones']]
LINE = [(5,13),(5,12),(6,10),(7,9),(8,10),(7,10),(7,11),(6,12),(6,11),(8,11),(3,11)]

board0 = np.zeros((N, N), np.int8)
for r, c, v in BASE:
    board0[r, c] = v

ORIG = ag.search
stack, CTX, recs = [], [], []


def traced(board, prior_noise=False, last_move=None, player=None):
    d = len(stack)
    s = board.tobytes()
    stack.append(s)
    if d == 0:
        cur = {'maxd': 0, 'term': False}
        CTX.append(cur)
    else:
        cur = CTX[-1]
        cur['maxd'] = max(cur['maxd'], d)
        if ag.winner.get(s) is not None:      # 这一条模拟在更深的地方撞上了终局
            cur['term'] = True
    try:
        v = ORIG(board, prior_noise, last_move, player)
    finally:
        stack.pop()
    if d == 0:
        cur = CTX.pop()
        cur['v'] = float(v)
        recs.append(cur)
    return v


ag.search = traced


def measure(tag, b, player, last):
    recs.clear()
    ag.reset_mcts(); ag.sim_count = SIMS
    loc, prob = ag.decide((b, player), return_prob=True, noise=False, temperature=0.0,
                          greedy=True, last_move=np.array(last))
    s = (player * b).astype(np.int8).tobytes()
    cnt, q = ag.count[s], ag.q[s]
    n = max(1, len(recs))
    terms = [r for r in recs if r['term']]
    ds = np.array([r['maxd'] for r in recs])
    vs = np.array([r['v'] for r in recs])
    print(f'\n--- {tag} ---')
    print(f'  选中 {co(*loc)}  Q(选中)={q[loc]:+.4f}  N={int(cnt[loc])}  根v={vs.mean():+.4f}')
    print(f'  {n} 条模拟：走到终局 {len(terms)} 条（{len(terms)/n*100:.1f}%）')
    print(f'  到达深度：中位 {int(np.median(ds))} · 90分位 {int(np.percentile(ds,90))} · 最深 {int(ds.max())}')
    line = '  '.join(f'≥{k}手 {int((ds>=k).sum())}' for k in (1, 2, 3, 5, 8, 11))
    print(f'  {line}')
    if terms:
        tv = np.array([r['v'] for r in terms])
        print(f'  走到底的那 {len(terms)} 条返回 v：均值 {tv.mean():+.4f}（这才是"看穿了"的值）')
    short = vs[~np.array([r['term'] for r in recs])]
    if len(short):
        print(f'  半路展开就评估的 {len(short)} 条返回 v：均值 {short.mean():+.4f}')
    print(f'  全部 v 的均值 {vs.mean():+.4f}  ← 就是这个混合把 Q 拉负的')
    return loc


b = board0.copy(); last = (BASE[-1][0], BASE[-1][1])
measure('第 1 手（白，应 N10）· 离终局 11 手', b, -1, last)

b = board0.copy()
for i, mv in enumerate(LINE[:4]):
    b[mv] = -1 if i % 2 == 0 else 1
measure('第 5 手（白，应 K7）· 离终局 6 手', b, -1, LINE[3])

b = board0.copy()
for i, mv in enumerate(LINE[:8]):
    b[mv] = -1 if i % 2 == 0 else 1
measure('第 9 手（白，应 L9）· 离终局 2 手', b, -1, LINE[7])
