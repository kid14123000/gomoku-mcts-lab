# KataGo 的虚拟损失（virtual loss）与并行 MCTS —— 调研笔记

来源：lightvector/KataGo 仓库 `master`（commit `7c2d949c`, 2026-12-25；最新 release v1.19.0, 2026-12-17）。
所有引用行号按该 commit。读取方式：`gh api repos/lightvector/KataGo/contents/<path> -H "Accept: application/vnd.github.raw"`。

## 1. 为什么需要它

KataGo 是「多线程去搜索同一棵树」：`numSearchThreads`（`gtp_example.cfg` 示例给 6）个线程各自跑
playout（下降→叶子展开→回溯）。叶子要等神经网络前向，`NNEvaluator::evaluate()` 是**阻塞**的
（`nneval.cpp:1240` `queryQueue.forcePush(&buf)` 后等条件变量），后台 server 线程把队列里的请求攒成一批：
`queryQueue.waitPopUpToN(resultBufs, desiredBatchSize)`（`nneval.cpp:915`，`desiredBatchSize = min(maxBatchSize, …)`，
`nnMaxBatchSize` 默认约等于 numSearchThreads）。

于是所有线程在「选点」那一刻看到的是**同一份还没更新的树**：如果没人标记「这条路我已经在走了」，
6 个线程会同时选到同一个最高 PUCT 的子节点、排同一个叶子的队 → 批量白填、树的长势也变歪。
虚拟损失就是这句标记：**我正走这条路，读的时候把它当成已经走完且输了**。

（AZ 论文里的并行搜索用的是同一个 idea；Leela Zero 也有一份独立实现，见 §5。）

## 2. 公式（代码实际在算什么）

下降时把选中子节点的 `virtualLosses` 原子加 1，回溯时减 1：

- `search.cpp:1467` 新建子节点后 `child->virtualLosses.fetch_add(1)`
- `search.cpp:1505` 已有子节点 `child->virtualLosses.fetch_add(1)`
- 撤销：`search.cpp:1545 / 1562`，失败/回滚路径 `1484 / 1495 / 1512`
- 一致性断言：搜索跑完所有节点 `numVirtualLosses == 0`（`search.cpp:1116-1118`）

选点时（`searchexplorehelpers.cpp:115-150`）把它折算成「权重 + 效用」两件事：

```cpp
int32_t childVirtualLosses = child->virtualLosses.load();
if (childVirtualLosses > 0) {
  double virtualLossWeight = childVirtualLosses * searchParams.numVirtualLossesPerThread; // 每线程 3.0
  double utilityRadius = winLossUtilityFactor + staticScoreUtilityFactor + dynamicScoreUtilityFactor; // 1.0+0.3+0 = 1.3
  double virtualLossUtility = (parent.nextPla == P_WHITE ? -utilityRadius : utilityRadius);  // 对刚走这手的一方 = 最坏
  double virtualLossWeightFrac = virtualLossWeight / (virtualLossWeight + std::max(0.25, childWeight));
  childUtility = childUtility + (virtualLossUtility - childUtility) * virtualLossWeightFrac;
  childWeight += virtualLossWeight;
}
```

随后 explore 项用被加大的 `childWeight`：
`exploreComponent = exploreScaling * nnPolicyProb / (1.0 + childWeight)`（`searchexplorehelpers.cpp:48`），
`exploreScaling = cpuct(totalChildWeight) * sqrt(totalChildWeight + 0.01) * parentUtilityStdevFactor`（同文件 `:22-28`，`TOTALCHILDWEIGHT_PUCT_OFFSET = 0.01` 在 `:20`）。

换成我们能读的写法（记 `w_vl = 3.0 · vl`）：

```
Q_eff  = Q + (U_worst − Q) · w_vl / (w_vl + max(0.25, W))
W_eff  = W + w_vl            ← W 是 child 的 weight，不是 visits
PUCT   = Q_eff + c(W_eff) · P / (1 + W_eff)
```

要点：

- 不是「减 N」，而是**把 Q 朝最坏值混合**，同时**把分母加大**，两件事一起做。
  混合比例分母带 `max(0.25, W)` 地板 ⇒ **权重再小也不会 100% 变成最坏**：
  `W=0` 时 frac = 3/(3+0.25) = 0.923，留 7.7% 的 fpu 值。
- 「最坏」的量级不是 1.0，是 `utilityRadius = 1.3`（含 score utility 的标度）。
- 挂在**节点**上（`SearchNode::virtualLosses`，原子 int32，`searchnode.cpp:135`），不是挂在边上；
  graph search 里节点被多处共享时，这一份标记对所有父节点都生效。
- 只在选点里起作用：**visits 不会因为虚拟损失而增加**，落盘的统计、报告的 policy 都不含它。
- 另一处用到：`selectChildToMatchVisitCapSnapshot()`（`searchexplorehelpers.cpp:360`）把
  `virtualLosses * numVirtualLossesPerThread` 加进 childWeight 再比「欠多少」。

## 3. 默认参数

| 参数 | 代码默认 | 说明 |
|---|---|---|
| `numThreads`(`numSearchThreads`) | `1`（`searchparams.cpp:93`） | **单线程时虚拟损失永远不触发** ⇒ 单线程 KataGo 就是纯 PUCT |
| `numVirtualLossesPerThread` | `3.0`（`searchparams.cpp:92`） | 每个挂起线程按 3.0 权重算 |
| winLossUtilityFactor / staticScore / dynamicScore | `1.0 / 0.3 / 0.0`（`searchparams.cpp:14-16`） | utilityRadius = 1.3 |

⚠️ 文档不一致：`gtp_example.cfg:801-802` 的注释写 `# numVirtualLossesPerThread = 1`，
那只是**注释掉的示例值**，代码默认是 3.0；`docs/KataGoMethods.md` 里压根没提虚拟损失
（grep `virtual` 零命中）。

## 4. 历史（公式变过）

v1.4.5（`cpp/search/search.cpp:1250-1257`）：

```cpp
if(childVirtualLosses > 0) {
  childVisits += childVirtualLosses;                      // 直接 +1 次访问
  double virtualLossVisitFrac = (double)childVirtualLosses / childVisits;
  childUtility = childUtility + (virtualLossUtility - childUtility) * virtualLossVisitFrac;
}
```

即**一个挂起线程 = 1 次访问的权重**，没有 `numVirtualLossesPerThread`。
到 v1.10.0 已经是 `numVirtualLossesPerThread(3.0)` + `max(0.25, childWeight)` 的版本。当前（v1.19）同 v1.10。

## 5. 对照 Leela Zero（同一个 idea 的另一种写法）

`leela-zero/src/UCTNode.h:51` `VIRTUAL_LOSS_COUNT = 3`；`UCTNode.cpp:203` `m_virtual_loss += 3`；
`UCTNode.cpp:270-282`：

```cpp
auto visits = get_visits() + virtual_loss;
auto blackeval = get_blackevals();
if (tomove == FastBoard::WHITE) blackeval += virtual_loss;   // 给对手记 vl 个满分
return blackeval / visits;   // 再翻成「轮到谁」的视角
```

= 「加 3 次访问，并且这 3 次全算输」。和 KataGo 的差别在两点：
LZ 是把 losses 真加进平均里（`W=0` 时 100% 最坏），KataGo 用 `max(0.25, W)` 留下一点 fpu 余量；
LZ 的虚拟损失只当 visits 用，KataGo 还把它乘 3.0 当 weight。AZ 论文的做法最朴素：虚拟损失记 1 次失败。

## 6. 和我们 v24 的关系（能不能用）

- **现状用不上**：`vendor/Gomoku-v0_pt_v24.py` 的 800 sim 是单线程顺序跑（`decide()` 里 `for _ in range(sim_count): search(...)`），
  一棵树同一时刻只有一个 playout，没有「同时在路上」的兄弟 ⇒ 虚拟损失无处生效。
  训练侧的并行是 **6 个工兵各跑各的局**（各自一棵树、各 800 sim，靠文件交换），不是同一棵树的多线程。
  `batches/batch_size`（v24 的 `AlphaZeroAgent.__init__`）是**训练 minibatch**，不是搜索批。
- **要它有用，前提是先有「同一棵树多线程」**：那样才需要虚拟损失防撞车。
  这时顺手能拿到的加速来自把每个线程的叶子请求攒成一个 batch 送网络 —— 这一点我在这台机器上量了（单线程 torch）：

  | batch | CPU 单线程·每位置 | MPS·每位置 |
  |---|---|---|
  | 1 | 4.64 ms | 4.44 ms |
  | 4 | 5.45 ms (0.85×) | 1.31 ms (3.39×) |
  | 8 | 5.32 ms (0.87×) | 0.90 ms (4.94×) |
  | 16 | 10.49 ms (0.44×) | 0.61 ms (7.27×) |

  ⇒ **CPU 上批起来没收益**（每位置反而更慢），**MPS 上 batch 8 有 ~5×**。
  我们 6 个工兵用 CPU、训练进程用 MPS，所以「并行 MCTS + 虚拟损失」只在给搜索单独上 MPS 时才划算，
  而且它改的是探索过程（800 sim 的统计会变），属于要单独做对照实验的改动，不是白捡。
- 如果要演示：lab 的 `_traced_search` 是单线程包装，加个「N 个并发 playout + 节点上打 virtual loss 计数」的
  模拟层就能把 §2 的公式演出来；但那是**演示**，不代表我们的搜索真的在用它。
