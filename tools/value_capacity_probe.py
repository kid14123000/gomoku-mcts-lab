#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""⚠️ 已作废（未按局分组 CV + p 换算写错 → AUC 虚高 0.96）。请看 value_capacity_probe2.py。

value 头的容量体检：现有 value 头（29k 参数）在共享主干特征上，离"可读上限"还差多少？

四件事：
  A. 从主干（8×ResBlock 输出，128×15×15）取特征，拟合一个岭回归 head（CV 5 折）
     → 若线性口能打到与现 value 头相当/更好，说明 value 头不是瓶颈，瓶颈在特征或目标
  B. 同特征上一个 2 层 MLP 头（非线性）—— 看非线性读出能多挣多少
  C. 现 value 头 vs 这些「重读」的 AUC/Brier/acc 直接对比
  D. 标签噪声地板：同一个棋盘（去重）出现不同胜负的比例 → 任何模型都不可能低于的 Brier

用法: ~/AlphaZero_Gomoku_15x15_v24/.venv/bin/python -u tools/value_capacity_probe.py [gen]
"""
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

_spec = importlib.util.spec_from_file_location('vrp', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  'value_resolution_probe.py'))
vrp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vrp)
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 15
GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 536


def auc(y, s):
    return vrp.auc_score(y, s)


def load_net(gen):
    net = vrp.mod.AlphaZeroNet()
    net.load_state_dict(torch.load(os.path.join(vrp.CK, 'weights_it%d_v24.pt' % gen), map_location='cpu'))
    net.eval()
    return net


def trunk_features(net, pos, lms):
    """跑到 res_blocks 输出 → (feat_map (n,128,15,15) float32, v (n,))"""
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


def ridge_cv(X, y, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0), folds=5, seed=0):
    """岭回归（原始空间闭式解），返回 (best_alpha, oof_pred)"""
    n, d = X.shape
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    fold_id = np.zeros(n, dtype=int)
    for k in range(folds):
        fold_id[idx[k::folds]] = k
    best = (None, 1e9, None)
    Xc = X.astype(np.float32)
    yc = y.astype(np.float32)
    for a in alphas:
        oof = np.empty(n, dtype=np.float32)
        for k in range(folds):
            tr = fold_id != k
            te = ~tr
            XtX = Xc[tr].T @ Xc[tr] + a * np.eye(d, dtype=np.float32)
            w = np.linalg.solve(XtX, Xc[tr].T @ yc[tr])
            oof[te] = Xc[te] @ w
        mse = float(np.mean((oof - yc) ** 2))
        if mse < best[1]:
            best = (a, mse, oof)
    return best


def grid_pool(maps, g):
    """(n,128,15,15) -> (n,128*g*g) 规则网格均值池化"""
    n, c, h, w = maps.shape
    x = torch.from_numpy(maps)
    y = F.adaptive_avg_pool2d(x, (g, g))
    return y.reshape(n, -1).numpy()


def mlp_cv(Xtr_shape, pooled, y, seed=0):
    """在 pooled 特征上训练小 MLP 头（80/20 留出）"""
    torch.manual_seed(seed)
    n, d = pooled.shape
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    cut = int(n * 0.8)
    tr, te = idx[:cut], idx[cut:]
    X = torch.tensor(pooled, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(300):
        opt.zero_grad()
        p = net(X[tr]).reshape(-1)
        loss = F.mse_loss(p, Y[tr])
        loss.backward(); opt.step()
    with torch.no_grad():
        pte = net(X[te]).reshape(-1).numpy()
    return pte, te


def main():
    t0 = time.time()
    print('build probe ...', flush=True)
    pos, ys, lms, ply, wid = vrp.build_probe()
    print('probe n=%d  y=%.3f  (%.0fs)' % (len(ys), ys.mean(), time.time() - t0), flush=True)

    net = load_net(GEN)
    maps, vs = trunk_features(net, pos, lms)
    print('trunk features done (%.0fs)' % (time.time() - t0), flush=True)

    p_net = (vs + 1) / 2
    print('\n=== 现 value 头（it%d） ===' % GEN)
    print('  AUC %.3f  Brier %.4f  acc %.3f' % (auc(ys, vs), float(np.mean((p_net - ys) ** 2)),
                                               float(np.mean((p_net > 0.5) == (ys > 0.5)))))

    # A. 岭回归：主干特征的几种读出（global pool 128 维 → 4x4 网格 2048 维）
    pooled = maps.mean(axis=2).mean(axis=2)
    g3 = grid_pool(maps, 3)
    g4 = grid_pool(maps, 4)
    print('\n特征形状: pooled %s  g3 %s  g4 %s' % (pooled.shape, g3.shape, g4.shape), flush=True)

    for name, X in [('linear@pooled', pooled), ('linear@g3', g3), ('linear@g4', g4)]:
        t1 = time.time()
        a, mse, oof = ridge_cv(X, ys.astype(np.float64))
        p = (oof + 1) / 2
        print('%-16s alpha=%-6g  AUC %.3f  Brier %.4f  acc %.3f  (%.0fs)' % (
            name, a, auc(ys, oof), float(np.mean((p - ys) ** 2)),
            float(np.mean((p > 0.5) == (ys > 0.5))), time.time() - t1), flush=True)

    # B. MLP 头（非线性） on pooled
    pte, te = mlp_cv(None, pooled, ys)
    print('%-16s AUC %.3f  Brier %.4f  acc %.3f  (n_test=%d)' % (
        'MLP@pooled', auc(ys[te], pte), float(np.mean(((pte + 1) / 2 - ys[te]) ** 2)),
        float(np.mean((((pte + 1) / 2) > 0.5) == (ys[te] > 0.5))), len(te)), flush=True)

    # D. 标签噪声地板：同棋盘不同胜负
    key = {}
    for b, y in zip(pos, ys):
        k = b.tobytes()
        key.setdefault(k, []).append(y)
    dup = {k: v for k, v in key.items() if len(v) > 1}
    print('\n=== 标签噪声地板 ===')
    print('  总局面 %d / 不同棋盘 %d / 出现>1次的棋盘 %d' % (len(pos), len(key), len(dup)))
    if dup:
        conf = sum(1 for v in dup.values() if len(set(v)) > 1)
        n_conf = sum(len(v) for v in dup.values() if len(set(v)) > 1)
        print('  其中胜负矛盾（同一棋盘既赢又输）%d 个棋盘 / %d 局面' % (conf, n_conf))
        print('  ⇒ 这些矛盾局面构成不可约噪声，任何模型的 Brier 下界 ≈ %.4f' % (
            n_conf / len(pos) * 0.25))
    else:
        print('  没有重复棋盘 → 无法从重复直接估标签噪声（自对弈每盘只走一次同局面）')

    np.savez('/tmp/value_capacity.npz', vs=vs, ys=ys, ply=ply, wid=wid,
             pooled=pooled.astype(np.float32))
    print('\nsaved /tmp/value_capacity.npz  (%.0fs)' % (time.time() - t0))


if __name__ == '__main__':
    main()
