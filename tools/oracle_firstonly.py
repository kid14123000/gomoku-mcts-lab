#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只抬第一手，后面全部不抬 —— 看链能不能自己续上；顺带扫 800sim 的阈值"""
import importlib.util, json, os
import numpy as np, torch, gym

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('v24', os.path.join(REPO, 'vendor', 'Gomoku-v0_pt_v24.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.device = torch.device('cpu')
env = gym.make('Gomuku-v0'); N = 15
LET = 'ABCDEFGHIJKLMNO'; co = lambda r, c: f"{LET[c]}{N-r}"
ag = m.AlphaZeroAgent(env=env, kwargs=dict(conv_filters=[128], residual_filters=[[128,128]]*8),
                      sim_count=800, batches=1, batch_size=8, disable_compile=True)
ag.net.load_state_dict(torch.load(os.path.join(REPO,'weights','weights_it361_v24.pt'), map_location='cpu'))
ag.net.eval()
items = json.load(open(os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json')))
POS = [x for x in items if x.get('name')=='题目:VCF题'][0]
BASE = [(s['r'],s['c'],s['v']) for s in POS['stones']]
LINE = [(5,13),(5,12),(6,10),(7,9),(8,10),(7,10),(7,11),(6,12),(6,11),(8,11),(3,11)]

def board_of(st):
    b=np.zeros((N,N),np.int8)
    for r,c,v in st: b[r,c]=v
    return b
def raw_prior(b, player, last):
    canon=(player*b).astype(np.int8)
    pis,_=ag.predict(canon[None], last_moves=np.array([last]), players=player)
    pi=np.exp(np.asarray(pis[0])).reshape(N,N)*(b==0)
    return pi/pi.sum(), canon
def decide(b, player, last, target=None, want=None):
    ag.reset_mcts()
    pi,canon = raw_prior(b,player,last)
    if target is not None:
        t=pi[target]; w=float(np.clip((want-t)/(1-t),0,1)) if t<1 else 0.0
        e=np.zeros_like(pi); e[target]=1.0; pi=(1-w)*pi+w*e
    s=canon.tobytes()
    ag.policy[s]=pi.astype(np.float32); ag.valid[s]=(b==0).astype(np.float32)
    ag.count[s]=np.zeros((N,N)); ag.q[s]=np.zeros((N,N)); ag.winner[s]=None
    loc,prob=ag.decide((b,player), return_prob=True, noise=False, temperature=0.0,
                       greedy=True, last_move=np.array(last))
    return tuple(loc), ag.count[s], ag.q[s], prob

print("① 800 sim 阈值扫描（只抬 ply1 的 N10）")
b=board_of(BASE); last=(BASE[-1][0],BASE[-1][1])
for want in (0.15, 0.20, 0.25):
    loc,cnt,q,prob=decide(b,-1,last,(5,13),want)
    print(f"   N10 先验 {want:.2f} → 选 {co(*loc):<5s} {'✓' if loc==(5,13) else '✗'} "
          f"N(N10)={int(cnt[5,13]):>4d} prob={prob[5,13]*100:>5.1f}%")

print("\n② 只抬 ply1（N10→0.30），之后全程不抬，看它自己怎么走")
b=board_of(BASE); last=(BASE[-1][0],BASE[-1][1]); side=-1
for ply,correct in enumerate(LINE,1):
    boost = (5,13) if ply==1 else None
    loc,cnt,q,prob = decide(b,side,last,boost,0.30 if boost else None)
    mark='✓' if loc==correct else f'✗(应{co(*correct)})'
    print(f"  {ply:>2d}. {'白' if side==-1 else '黑'} 选 {co(*loc):<5s} N={int(cnt[loc]):>3d} "
          f"Q={q[loc]:+.4f} prob={prob[loc]*100:>5.1f}%  {mark}")
    if loc != correct and ply in (3,5):
        print(f"      ↑ 链在第 {ply} 手断了（这一手本应 {co(*correct)}）")
        break
    b[loc]=side; last=loc; side=-side
