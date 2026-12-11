#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exam.py —— 把棋谱库里的「题目」全部考一遍，出一张命中表

用法:
    python tools/exam.py                        # 考当前默认权重(127.0.0.1:5055)
    python tools/exam.py --sim 800 --filter VCF # 只考题名含 VCF 的
    LAB=http://127.0.0.1:5056 python tools/exam.py   # 另一个端口的权重(对照用)

口径与 lab 一致、必须守的几件事:
  * sim 默认 800 = 训练口径
  * ch3(上一步位置) 必须填 = 该局面最后一子，否则网络吃分布外输入
    (实测同一局面漏填 ch3: K11 的 N 从 375 掉到 161)
  * reuse=False，每题独立建树，避免前一题的树污染
  * 命中 = 模型选点落在答案集合里；另外单独报「标注点拿到几次访问」，
    用来区分「算到了但没选」和「压根没算」
"""
import argparse
import json
import os
import sys
import urllib.request

import numpy as np

LET = 'ABCDEFGHIJKLMNO'
N = 15
co = lambda r, c: f"{LET[c]}{N - r}"


def post(base, path, payload, timeout=1200):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim', type=int, default=800)
    ap.add_argument('--filter', default='', help='只考题名含该子串的')
    ap.add_argument('--answers-only', action='store_true', default=True)
    ap.add_argument('--positions', default=os.environ.get('POSITIONS_FILE')
                    or os.path.expanduser('~/AlphaZero_Gomoku_15x15_v24/web/positions.json'))
    a = ap.parse_args()
    base = os.environ.get('LAB', 'http://127.0.0.1:5055').rstrip('/')

    items = json.load(open(os.path.expanduser(a.positions)))
    qs = [x for x in items
          if (x.get('name') or '').startswith('题目')
          and x.get('answer') and a.filter in (x.get('name') or '')]
    if not qs:
        print('没有匹配的题目'); return 1

    try:
        w = post(base, '/api/status', {}) if False else json.load(
            urllib.request.urlopen(base + '/api/status', timeout=10))
        print(f"权重: {w.get('weights')}   sim={a.sim}   题目 {len(qs)} 道\n")
    except Exception as e:
        print(f"连不上 {base}: {e}"); return 1

    hit = 0
    rows = []
    for x in qs:
        st = x['stones']; last = st[-1]
        ans = [(s['r'], s['c']) for s in x['answer']]
        r = post(base, '/api/analyze', {
            'stones': st, 'sim': a.sim, 'noise': False, 'reuse': False,
            'last_move': [last['r'], last['c']],
        })
        if r.get('terminal'):
            print(f"{x['name']:<22s} 终局跳过"); continue
        cnt = np.array(r['count']).reshape(N, N)
        o = tuple(r['chosen'])
        best = max(ans, key=lambda p: cnt[p])
        ok = o in ans
        hit += ok
        rows.append(dict(name=x['name'], ans=[co(*p) for p in ans], chosen=co(*o),
                         n=int(cnt[o]), ans_n=int(cnt[best]), v=r['root']['v_root'],
                         visited=int((cnt > 0).sum()), hit=bool(ok)))
        print(f"{x['name']:<22s} 标注 {','.join(co(*p) for p in ans):<12s} "
              f"选 {co(*o):<5s} N={int(cnt[o]):>4d} 标注点N={int(cnt[best]):>4d} "
              f"v={r['root']['v_root']:>8.4f} 覆盖{int((cnt>0).sum()):>3d}点 "
              f"{'✓' if ok else '✗'}")

    print(f"\n命中 {hit}/{len(rows)}")
    miss = [r for r in rows if not r['hit']]
    if miss:
        print("\n未中的分两类:")
        for r in miss:
            kind = '压根没算(先验锁死)' if r['ans_n'] < 5 else \
                   '算到了但没选' if r['ans_n'] >= 0.1 * a.sim else '算到了, 权重不够'
            print(f"  {r['name']:<22s} {kind}  标注点只拿到 {r['ans_n']} 次访问")
    return 0


if __name__ == '__main__':
    sys.exit(main())
