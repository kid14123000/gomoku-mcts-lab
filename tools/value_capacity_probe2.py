#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""value 容量体检 v2：按「局」分组做 CV（同一局的局面不能跨折，会共享胜负标签 → 泄漏）

问：这块 2.51M 主干里到底有没有「判断局面好坏」的信息？现有 value 头把它读出来多少？

对比（同一批局面，同一主干特征 128×15×15）：
  · 现 value 头（it536 的 v）
  · 岭回归线性头：pooled(128) / 3×3 网格(1152) / 4×4 网格(2048)
  · 小 MLP 头（非线形）
全部按「局」分组 5 折交叉验证，p=clip(oof,0,1)（y∈{0,1}）。

顺带：训练目标统计（qa/z 混合比例、与 z 的相关）

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_capacity_probe2.py [gen]
"""
import glob
import importlib.util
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
import torch.nn as nn
import torch.nn.functional as F

N = 15
GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 536
WINDOWS = vrp.WINDOWS


def co(r, c):
    return 'ABCDEFGHIJKLMNO'[c] + str(N - r)


def auc(y, s):
    return vrp.auc_score(y, s)


def build():
    pos, ys, lms, ply, wid, gid, qa = [], [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(vrp.CK, 'game_data', 'iter*_game_*.pkl'))):
        it = int(os.path.basename(f).split('_')[0][4:])
        wi = next((i for i, (a, b) in enumerate(WINDOWS) if a <= it <= b), None)
        if wi is None:
            continue
        try:
            df = vrp.load_df(f)
        except Exception:
            continue
        prev = np.array(df.iloc[0]['board'])
        for _, row in df.iloc[1:].iterrows():
            b = np.array(row['board'])
            w = np.argwhere((b - prev) != 0)
            prev = b
            if len(w) != 1:
                continue
            lm = (int(w[0][0]), int(w[0][1]))
            if b[lm] == 0:
                continue
            pos.append((int(row['player']) * b).astype(np.int8))
            lms.append(lm)
            ys.append(1.0 if int(row['winner']) == int(row['player']) else 0.0)
            ply.append(int((b != 0).sum()))
            wid.append(wi)
            gid.append(f)
            try:
                qv = float(row['qa'])
            except Exception:
                qv = float('nan')
            qa.append(qv)
    return (np.array(pos), np.array(ys), lms, np.array(ply), np.array(wid),
            np.array(gid), np.array(qa))


def trunk_maps(net, pos, lms):
    n = len(pos)
    maps = np.empty((n, 128, 15, 15), dtype=np.float32)
    vs = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, 256):
            b = pos[i:i + 256]
            inp = np.zeros((len(b), 4, 15, 15), dtype=np.float32)
            inp[:, 0] = b > 0
            inp[:, 1] = b < 0
            inp[:, 2] = 1.0
            for k, (r, c) in enumerate(lms[i:i + 256]):
                inp[k, 3, r, c] = 1.0
            x = torch.from_numpy(inp)
            x = F.relu(net.bn_input(net.conv_input(x)))
            for blk in net.res_blocks:
                x = blk(x)
            maps[i:i + len(b)] = x.numpy()
            _, v = net(torch.from_numpy(inp))
            vs[i:i + len(b)] = v.reshape(-1).numpy()
    return maps, vs


def group_folds(gid, folds=5):
    """按「局」分组：同一局的所有局面落在同一折"""
    uq = np.unique(gid)
    rng = np.random.RandomState(0)
    order = rng.permutation(len(uq))
    fold_of = {uq[order[i]]: i % folds for i in range(len(uq))}
    return np.array([fold_of[g] for g in gid])


def ridge_cv(X, y, fold_id, alphas=(1., 10., 100., 1000., 10000.)):
    n, d = X.shape
    Xc = np.float32(X)
    yc = np.float32(y)
    Xb = np.concatenate([Xc, np.ones((n, 1), np.float32)], 1)   # 带截距
    best = (None, 1e9, None)
    for a in alphas:
        oof = np.empty(n, np.float32)
        for k in range(fold_id.max() + 1):
            tr = fold_id != k
            te = ~tr
            XtX = Xb[tr].T @ Xb[tr] + a * np.eye(d + 1, dtype=np.float32)
            w = np.linalg.solve(XtX, Xb[tr].T @ yc[tr])
            oof[te] = Xb[te] @ w
        mse = float(np.mean((oof - yc) ** 2))
        if mse < best[1]:
            best = (a, mse, oof)
    return best


def grid_pool(maps, g):
    x = torch.from_numpy(maps)
    return F.adaptive_avg_pool2d(x, (g, g)).reshape(maps.shape[0], -1).numpy()


def main():
    t0 = time.time()
    pos, ys, lms, ply, wid, gid, qa = build()
    print('probe n=%d  different games=%d  y=%.3f  (%.0fs)' % (
        len(ys), len(np.unique(gid)), ys.mean(), time.time() - t0), flush=True)

    ok = ~np.isnan(qa)
    print('qa: 非 NaN %.1f%%  mean %.3f std %.3f  corr(qa,2y-1) %.3f  |qa|>0.95 占 %.1f%%' % (
        100 * ok.mean(), np.nanmean(qa), np.nanstd(qa),
        float(np.corrcoef(qa[ok], 2 * ys[ok] - 1)[0, 1]),
        100 * float(np.mean(np.abs(qa[ok]) > 0.95))), flush=True)

    net = vrp.mod.AlphaZeroNet()
    net.load_state_dict(torch.load(os.path.join(vrp.CK, 'weights_it%d_v24.pt' % GEN), map_location='cpu'))
    net.eval()
    maps, vs = trunk_maps(net, pos, lms)
    fold = group_folds(gid)

    pnet = (vs + 1) / 2
    print('\n=== 现 value 头 it%d ===' % GEN)
    print('  AUC %.3f  Brier %.4f  acc %.3f' % (auc(ys, vs), float(np.mean((pnet - ys) ** 2)),
                                               float(np.mean((pnet > .5) == (ys > .5)))))

    feats = {'pooled': maps.mean((2, 3)), 'g3': grid_pool(maps, 3), 'g4': grid_pool(maps, 4)}
    for name, X in feats.items():
        t1 = time.time()
        a, _, oof = ridge_cv(X, ys, fold)
        p = np.clip(oof, 0, 1)
        print('%-14s alpha=%-6g  AUC %.3f  Brier %.4f  acc %.3f  (%.0fs)' % (
            name, a, auc(ys, oof), float(np.mean((p - ys) ** 2)),
            float(np.mean((p > .5) == (ys > .5))), time.time() - t1), flush=True)

    # 按窗口分组看（早/中/近）
    print('\n按窗口（group-fold OOF 预测）：')
    for wi in sorted(set(wid)):
        m = wid == wi
        if m.sum() < 50:
            continue
        print('  win%-2d n=%-4d  net AUC %.3f' % (wi, int(m.sum()), auc(ys[m], vs[m])), flush=True)

    np.savez('/tmp/value_capacity2.npz', vs=vs, ys=ys, ply=ply, wid=wid)
    print('\n%.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
