#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并行 MCTS + 虚拟损失（virtual loss, VL）演示层

目的：把「同一棵树、N 个线程并发 playout」这件事真的跑起来，看
  ① 不挂 VL 时线程会不会撞车（都选同一个最高 PUCT 的点 → 排队同一个叶子）
  ② 挂 VL 之后选点怎么被掰开（公式逐项算给你看）
  ③ 这台机器上多线程到底能不能换到吞吐

选点公式 = v24 的 PUCT（ub = q + coef * P，coef 含 1/(1+N)），
VL 部分照 KataGo `searchexplorehelpers.cpp:115-150`:

    w_vl  = vl * vl_per_thread                (KataGo 默认 3.0)
    frac  = w_vl / (w_vl + max(0.25, N))      ← 0.25 是地板, 权重再小也不会 100% 变最坏
    Q_eff = Q + (U_worst − Q) * frac          (U_worst = −1.0; 我们 value 是 ±1)
    N_eff = N + w_vl
    PUCT  = Q_eff + coef0 * P / (1 + N_eff)

与 KataGo 的差别（写清楚，别假装一模一样）:
  - 它把 VL 挂在节点上（SearchNode::virtualLosses），我们也是（PNode.vl）
  - 它的 childWeight 是 weightSum，我们的等价物是访问数 N
  - U_worst 它取 ±utilityRadius(1.3)，我们取 −1.0（value 头就是 ±1）
  - 它用 STATE_EVALUATING 让撞车的线程「放弃这条 playout 重来」，我们抄这个行为

⚠️ 与本仓库 vendor/Gomoku-v0_pt_v24.py 的一处**结构性**差异（不是 bug）：
  v24 的树按 canonical 棋盘字节存（policy/count/q/winner 都是 dict 以 board bytes 为 key），
  所以它是 DAG —— 不同落子顺序到达同一局面会共享同一个节点的统计（转置共享）。
  本演示是一棵严格树（按路径存），不做转置共享。
  实测后果：同一局面 799 sim 单线程，根 N10 的访问数 237(这里) vs 244(v24)，
  全树首个分歧在第 285 次模拟 —— 由转置共享造成，非公式差异（公式逐项对齐过）。
  要消掉这 7 次误差就得把自己改成 DAG，演示层不追求这个。

用法：
  python tools/parallel_mcts_demo.py --threads 1,2,4,6 --batch 0,4 --sims 800
  python tools/parallel_mcts_demo.py --vl 0 --threads 6        # 看撞车
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import threading
import time
import queue
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch
import gym

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 15
LET = 'ABCDEFGHIJKLMNO'
C_INIT = 1.25
C_BASE = 19652.0
VL_PER_THREAD = 3.0      # KataGo searchparams.cpp:92  numVirtualLossesPerThread(3.0)
VL_FLOOR = 0.25          # KataGo 里的 std::max(0.25, childWeight)


def co(r, c):
    return LET[c] + str(N - r)


# ──────────────────────────────────────────────────────────────────────
# 五连检测（只看刚落的那个子的四个方向，够用且便宜）
# ──────────────────────────────────────────────────────────────────────
def five_at(board, r, c):
    """board: 1=落子方, -1=对手, 0=空。判断 (r,c) 处是否形成五连"""
    v = board[r, c]
    if v != 1:
        return False
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            rr, cc = r + dr * s, c + dc * s
            while 0 <= rr < N and 0 <= cc < N and board[rr, cc] == v:
                cnt += 1
                rr += dr * s
                cc += dc * s
        if cnt >= 5:
            return True
    return False


class PNode:
    """树节点。n/q 按动作存（和 v24 的 count[s]/q[s] 同口径：从本节点玩家视角）"""
    __slots__ = ('canon', 'last_move', 'pi', 'n', 'q', 'vl', 'children',
                 'winner', 'expanded', 'evaluating')

    def __init__(self, canon, last_move):
        self.canon = canon              # (15,15) int8, 1=本节点要走的一方
        self.last_move = last_move      # (r,c) 或 None → ch3
        self.pi = None                  # 先验 (225,)
        self.n = np.zeros(N * N, np.int64)      # 与 v24 同 dtype(float64/int)，别用 float32，会让并列判定漂移
        self.q = np.zeros(N * N, np.float64)
        self.vl = 0                     # ★ 虚拟损失计数（节点级）
        self.children = {}
        self.winner = None              # 已分胜负 → 本节点玩家的价值 (-1)
        self.expanded = False
        self.evaluating = False

    @property
    def visits(self):
        return int(self.n.sum())


class EvalServer:
    """把 N 个线程的叶子请求攒成一个 batch 送网络（KataGo nneval.cpp 的 server 线程套路）"""

    def __init__(self, predict_fn, batch_size):
        self.predict_fn = predict_fn      # (canon_batch, last_moves_list) -> (logpi (B,225), v (B,))
        self.batch_size = batch_size
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.batch_sizes = []
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        B = self.batch_size
        while not self.stop.is_set():
            try:
                first = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            batch = [first]
            # 攒批：先把现成的都取走，再等一小会儿看还有没有
            while len(batch) < B:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    if len(batch) >= 1 and B > len(batch):
                        time.sleep(0.0002)
                        try:
                            batch.append(self.q.get_nowait())
                        except queue.Empty:
                            break
                    else:
                        break
            with self.lock:
                self.batch_sizes.append(len(batch))
            canon = np.stack([b[0] for b in batch])
            lms = [b[1] for b in batch]
            try:
                logpi, v = self.predict_fn(canon, lms)
                for i, item in enumerate(batch):
                    item[2].set_result((logpi[i], float(v[i])))
            except Exception as e:      # noqa
                for item in batch:
                    item[2].set_error(e)

    def submit(self, canon, last_move):
        ev = _Result()
        self.q.put((canon, last_move, ev))
        return ev.result()

    def close(self):
        self.stop.set()


class _Result:
    def __init__(self):
        self.ev = threading.Event()
        self.r = None
        self.e = None

    def set_result(self, r):
        self.r = r
        self.ev.set()

    def set_error(self, e):
        self.e = e
        self.ev.set()

    def result(self):
        self.ev.wait()
        if self.e is not None:
            raise self.e
        return self.r


def run_parallel(agent, root_canon, root_last, root_player,
                 sims=800, threads=1, batch=0,
                 vl=True, vl_per_thread=VL_PER_THREAD, seed=0,
                 snapshot_actions=None, max_nodes=None, seq_log=None, keep_root=False,
                 trace=None, snap_sims=None):
    """跑一次并行搜索。返回结果 dict（含根层逐动作数值，给前端画图用）"""
    root = PNode(root_canon.copy(), root_last)
    lock = threading.Lock()
    stats = {'aborts': 0, 'evals': 0, 'vl_adds': 0, 'collisions': 0,
             'vl_seen_max': 0, 'nodes': 0}
    done = [0]
    batch_sizes = []
    snap = {'taken': False, 'rows': None, 'at': None}

    def predict_fn(canon_b, lms):
        logpi, v = agent.predict(canon_b, last_moves=lms, players=None)
        return np.asarray(logpi), np.asarray(v).reshape(-1)

    def single_predict(canon, lm):
        logpi, v = agent.predict(canon[None], last_moves=[lm], players=None)
        return np.asarray(logpi)[0], float(np.asarray(v).reshape(-1)[0])

    server = EvalServer(predict_fn, batch) if batch and batch > 1 else None

    def do_eval(canon, lm):
        if server is not None:
            return server.submit(canon, lm)
        return single_predict(canon, lm)

    def expand(node, logpi, v):
        """写节点先验 / 价值；返回该节点的初始价值（本节点玩家视角）"""
        # 逐位对齐 v24 的 search(): 全部在 float32 里做（np.exp(f32)→f32, 求和也是 f32 累加）
        pi = np.exp(np.asarray(logpi).astype(np.float32)).reshape(N, N)
        valid = (node.canon == 0).astype(np.float32)
        masked = pi * valid
        tot = np.sum(masked)
        if tot <= 0:
            masked = valid
            tot = np.sum(masked)
        node.pi = (masked / tot).reshape(-1)          # float32
        node.expanded = True
        node.evaluating = False
        return float(v)

    # 根先展开（一次网络前向）
    r_logpi, r_v = single_predict(root.canon, root.last_move)
    expand(root, r_logpi, r_v)

    def select_and_descend():
        """选点（锁内）+ 打 VL。返回 (path, leaf_or_terminal)"""
        node = root
        path = []
        while True:
            with lock:
                if node.winner is not None:
                    return path, node, 'terminal'
                if not node.expanded:
                    if node.evaluating:
                        return path, node, 'busy'
                    node.evaluating = True
                    return path, node, 'leaf'
                # ── 选点 ──
                cs = node.visits
                coef0 = (C_INIT + math.log1p((1.0 + cs) / C_BASE)) * math.sqrt(cs)   # 同 v24
                legal = node.canon.reshape(-1) == 0
                pi = node.pi
                # 有效 Q / 有效 N（VL 公式，逐项照抄）
                na = node.n.astype(np.float64)
                qa = node.q.astype(np.float64)
                w = np.zeros(N * N)
                for a, ch in node.children.items():
                    if ch.vl > 0:
                        w[a] = ch.vl * vl_per_thread
                if vl and w.any():
                    frac = w / (w + np.maximum(VL_FLOOR, na))
                    qa = qa + (-1.0 - qa) * frac
                    na = na + w
                # 运算顺序同 v24: coef = coef0/(1+n) 先算, 再乘 prior（(A*p)/(1+n) 与 (A/(1+n))*p 末位会差）
                ub = qa + (coef0 / (1.0 + na)) * pi
                ub = np.where(legal, ub, -np.inf)
                best = float(ub.max())
                cand = np.where(ub >= best)[0]        # 与 v24 一致: 精确并列才需要掰开
                if len(cand) > 1:                       # 并列按先验取（uctie 同口径）
                    a = int(cand[np.argmax(pi[cand])])
                else:
                    a = int(cand[0])
                r, c = divmod(a, N)
                child = node.children.get(a)
                if child is None:
                    nb = np.where(node.canon == 0, 0, -node.canon).astype(np.int8)
                    nb[r, c] = -1                        # 落子后换手：本步的 1 变成下一手的 -1
                    child = PNode(nb, (r, c))
                    stats['nodes'] += 1
                    # 胜负：落子方（= 本节点的玩家）成五 ⇒ 子节点玩家输
                    mover = node.canon.copy()
                    mover[r, c] = 1
                    if five_at(mover, r, c):
                        child.winner = -1
                        child.expanded = True
                    node.children[a] = child
                if child.vl > 0:
                    stats['collisions'] += 1             # 另一个线程已在这条路上
                child.vl += 1
                stats['vl_adds'] += 1
                stats['vl_seen_max'] = max(stats['vl_seen_max'], child.vl)
                if trace is not None and len(path) <= 2:
                    top3 = np.argsort(-ub)[:3]
                    trace.append({'depth': len(path),
                                  'path': [bb for (_, bb, _) in path],
                                  'node_id': id(node),
                                  'top': [(int(x), float(ub[x]), int(node.n[x]), float(node.q[x]),
                                           float(node.pi[x])) for x in top3],
                                  'pick': a, 'coef0': coef0, 'cs': cs})
                path.append((node, a, child))
                node = child

    def unwind(path):
        with lock:
            for (_, _, ch) in path:
                ch.vl -= 1

    def snapshot_root():
        """在搜索中途记一次根层快照（此刻别的线程挂在上面的 VL 还没撤）
        ⚠️ 只能在已持有 lock 的上下文里调用（commit 内部）—— lock 是普通 Lock，再进一次就死锁"""
        if True:
            if snap['taken']:
                return
            snap['taken'] = True
            cs = root.visits
            coef0 = (C_INIT + math.log1p((1.0 + cs) / C_BASE)) * math.sqrt(cs)
            legal = root.canon.reshape(-1) == 0
            rows = []
            for a, ch in root.children.items():
                vlc = ch.vl
                if vlc <= 0:
                    continue
                na = float(root.n[a]); qa = float(root.q[a])
                wv = vlc * vl_per_thread
                frac = wv / (wv + max(VL_FLOOR, na))
                qeff = qa + (-1.0 - qa) * frac
                neff = na + wv
                ub_no_vl = qa + (coef0 / (1.0 + na)) * float(root.pi[a])
                ub_vl = qeff + (coef0 / (1.0 + neff)) * float(root.pi[a])
                rows.append({'coord': co(*divmod(a, N)), 'vl': int(vlc), 'n': int(root.n[a]),
                             'q': round(qa, 4), 'prior': round(float(root.pi[a]), 5),
                             'w_vl': round(wv, 2), 'frac': round(frac, 4),
                             'q_eff': round(qeff, 4), 'n_eff': round(neff, 2),
                             'puct_no_vl': round(ub_no_vl, 4), 'puct_vl': round(ub_vl, 4),
                             'drop': round(ub_vl - ub_no_vl, 4)})
            rows.sort(key=lambda r: -r['vl'])
            snap['at'] = cs
            snap['rows'] = rows[:8]
            snap['n_holders'] = sum(r['vl'] for r in rows)

    def commit(path, v_leaf):
        """回溯：把 v_leaf（最后节点的玩家视角）逐层翻号回填"""
        with lock:
            v = v_leaf
            for (parent, a, ch) in reversed(path):
                ch.vl -= 1
                v = -v
                parent.n[a] += 1
                parent.q[a] = parent.q[a] + (v - parent.q[a]) / parent.n[a]
            done[0] += 1
            if snap_sims is not None and done[0] == snap_sims:
                snapshot_root()

    def worker():
        while True:
            with lock:
                if done[0] >= sims:
                    return
            path, node, kind = select_and_descend()
            if kind == 'busy':
                unwind(path)
                with lock:
                    stats['aborts'] += 1
                continue
            if kind == 'terminal':
                if seq_log is not None and path:
                    seq_log.append(path[0][1])
                commit(path, float(node.winner))
                continue
            # leaf: 需要网络
            logpi, v = do_eval(node.canon, node.last_move)
            with lock:
                stats['evals'] += 1
            v = expand(node, logpi, v)
            if seq_log is not None and path:
                seq_log.append(path[0][1])
            commit(path, v)

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    dt = time.perf_counter() - t0
    if server is not None:
        batch_sizes = list(server.batch_sizes)
        server.close()

    # ── 统计 ──
    cs = root.visits
    pi = root.pi
    legal = root.canon.reshape(-1) == 0
    p = root.n.astype(np.float64) / max(1, cs)
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    order = np.argsort(-root.n)
    top1 = int(order[0]) if cs > 0 else -1
    top5 = [int(x) for x in order[:5]]

    # 根层逐动作：把 VL 公式的每一项也算出来（给前端展示）
    coef0 = (C_INIT + math.log1p((1.0 + cs) / C_BASE)) * math.sqrt(cs)
    rows = []
    for a in range(N * N):
        r, c = divmod(a, N)
        ch = root.children.get(a)
        vlc = ch.vl if ch is not None else 0
        na = float(root.n[a])
        qa = float(root.q[a])
        if vlc > 0 and vl:
            wv = vlc * vl_per_thread
            frac = wv / (wv + max(VL_FLOOR, na))
            qeff = qa + (-1.0 - qa) * frac
            neff = na + wv
        else:
            frac = 0.0
            qeff, neff = qa, na
        rows.append({
            'a': a, 'r': r, 'c': c, 'coord': co(r, c),
            'prior': round(float(pi[a]), 6),
            'n': int(root.n[a]), 'q': round(qa, 5),
            'vl': int(vlc), 'vl_w': round(float(vlc * vl_per_thread), 2),
            'frac': round(float(frac), 4),
            'q_eff': round(qeff, 5), 'n_eff': round(neff, 3),
            'puct': round(qeff + coef0 * float(pi[a]) / (1.0 + neff), 5),
            'legal': bool(legal[a]),
        })
    rows = [x for x in rows if x['legal']]
    rows.sort(key=lambda x: (-x['puct'], -x['prior']))

    res = {
        'ok': True, 'sims': sims, 'threads': threads, 'batch': batch,
        'vl': bool(vl), 'vl_per_thread': vl_per_thread,
        'ms': round(dt * 1000, 1), 'sim_per_s': round(sims / max(dt, 1e-9), 1),
        'root_visits': cs,
        'entropy': round(ent, 3), 'top1_share': round(float(p[top1]), 4) if cs > 0 else 0,
        'top1': co(*divmod(top1, N)) if top1 >= 0 else None,
        'top5': [co(*divmod(a, N)) for a in top5],
        'chosen_idx': top1,
        'chosen': [top1 // N, top1 % N] if top1 >= 0 else None,
        'nodes': stats['nodes'] + 1,
        'evals': stats['evals'], 'aborts': stats['aborts'],
        'collisions': stats['collisions'], 'vl_seen_max': stats['vl_seen_max'],
        'batch_mean': round(float(np.mean(batch_sizes)), 2) if batch_sizes else 1.0,
        'batch_hist': {str(k): int(v) for k, v in
                       zip(*np.unique(batch_sizes, return_counts=True))} if batch_sizes else {},
        'coef0': round(coef0, 4),
        'snapshot': {'at': snap['at'], 'rows': snap['rows'],
                     'n_holders': snap.get('n_holders', 0)} if snap['taken'] else None,
        'rows': rows[:24],
        'all_rows': rows,
    }
    if keep_root:
        res['_root'] = root
    return res


def load_agent(weight=None):
    spec = importlib.util.spec_from_file_location('v24', os.path.join(REPO, 'vendor', 'Gomoku-v0_pt_v24.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.device = torch.device('cpu')
    env = gym.make('Gomuku-v0')
    ag = m.AlphaZeroAgent(env=env, kwargs=dict(conv_filters=[128], residual_filters=[[128, 128]] * 8),
                          sim_count=1, batches=1, batch_size=1, disable_compile=True)
    wp = weight or os.path.join(REPO, 'weights', 'weights_it277_v24.pt')
    ag.net.load_state_dict(torch.load(wp, map_location='cpu'))
    ag.net.eval()
    return ag


def root_from_stones(stones, player):
    b = np.zeros((N, N), np.int8)
    for r, c, v in stones:
        b[r, c] = v
    canon = (player * b).astype(np.int8)
    last = (stones[-1][0], stones[-1][1]) if stones else None
    return canon, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pos', default='题目:VCF题')
    ap.add_argument('--sims', type=int, default=800)
    ap.add_argument('--threads', default='1,2,4,6')
    ap.add_argument('--batch', default='0,4')
    ap.add_argument('--vl', default='1')
    ap.add_argument('--snap', type=int, default=0, help='在第 N 次模拟后抓一次 VL 现场快照')
    ap.add_argument('--json', default='')
    a = ap.parse_args()

    items = json.load(open(os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json')))
    pos = [x for x in items if x.get('name') == a.pos][0]
    stones = [(s['r'], s['c'], s['v']) for s in pos['stones']]
    nb = sum(1 for s in stones if s[2] == 1)
    player = 1 if nb == len(stones) - nb else -1
    canon, last = root_from_stones(stones, player)
    print(f'局面 {a.pos}  子数 {len(stones)}  轮到 {"黑" if player == 1 else "白"}  sims={a.sims}')

    ag = load_agent()
    out = []
    for th in [int(x) for x in a.threads.split(',')]:
        for bs in [int(x) for x in a.batch.split(',')]:
            for vl in [v.strip() in ('1', 'true', 'True') for v in a.vl.split(',')]:
                r = run_parallel(ag, canon, last, player, sims=a.sims, threads=th,
                                 batch=bs, vl=vl, snap_sims=a.snap or None)
                r.pop('all_rows', None)
                out.append(r)
                print(f"  th={th} batch={bs} vl={int(vl)} | {r['sim_per_s']:>6.1f} sim/s "
                      f"{r['ms']:>7.0f}ms | top1={r['top1']} share={r['top1_share']:.3f} "
                      f"H={r['entropy']:.2f} nodes={r['nodes']:>4} evals={r['evals']:>4} "
                      f"aborts={r['aborts']:>4} coll={r['collisions']:>4} vlmax={r['vl_seen_max']:>2} "
                      f"batch~{r['batch_mean']:.1f}")
    if a.json:
        json.dump(out, open(a.json, 'w'), ensure_ascii=False, indent=1)
        print('saved', a.json)


if __name__ == '__main__':
    main()
