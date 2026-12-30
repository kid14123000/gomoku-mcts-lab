# KataGo 的 FPU（First Play Urgency）是怎么实现的

读的是 `lightvector/KataGo` master（2026-12 抓的），文件 `cpp/search/searchexplorehelpers.cpp`。
（本机 `~/ref_engines/KataGomo` 是旧版 fork：核心公式一样，少一个 `fpuParentWeightByVisitedPolicy`。）

## 1. 一句话

**未访问过的子节点，估值不用 0，用「父节点的估值 − fpuReductionMax·√已访问 policy 质量」。**
即：**默认「没搜过的点比父节点平均水平还差一点」**（悲观先验），而不是 AlphaZero 的「没搜过的点 = 0（中性）」。

## 2. 代码路径

| 位置 | 做什么 |
|---|---|
| `searchexplorehelpers.cpp:463-497` | 统计 `policyProbMassVisited = Σ_{已展开子} policyProbs[movePos]` |
| `searchexplorehelpers.cpp:592` | 每个节点选子前调 `getFpuValueForChildrenAssumeVisited(...)` |
| `searchexplorehelpers.cpp:265-321` | FPU 本体（下面公式） |
| `:132` | 已展开但 `childVisits<=0` 的子：`childUtility = fpuValue` |
| `:211` | 全新的子（还没建节点）：`childUtility = fpuValue` |
| `:44-56` | 打分：`exploreScaling·P/(1+childWeight) + (±childUtility)` |

## 3. 公式（`searchexplorehelpers.cpp:300-318`）

```
parentUtility            = node.stats.utilityAvg        （父节点自己的回传均值）
policyProbMassVisited    = Σ 已访问子节点的 nnPolicyProb

（可选）fpuParentWeightByVisitedPolicy：
    avgWeight = min(1, policyProbMassVisited ^ fpuParentWeightByVisitedPolicyPow)
    parentUtilityForFPU = avgWeight·parentUtility + (1−avgWeight)·NN(父节点)
（可选）fpuParentWeight：parentUtilityForFPU = w·NN + (1−w)·parentUtility

reduction = fpuReductionMax * sqrt(policyProbMassVisited)
fpuValue  = 白走 ? parentUtilityForFPU − reduction : parentUtilityForFPU + reduction
fpuValue += (lossValue − fpuValue) * fpuLossProp          （可选，往必败拉）
```
（KataGo 的 utility 是白方视角，`fpuValue` 是白方视角，最后 `:52` 再转成走子方视角；
所以换成「走子方视角」就是 `fpu = 父估值 − reduction`。）

## 4. 参数默认（`searchparams.cpp`）

| 参数 | SearchParams 默认 | gtp/analysis 配置 | selfplay 配置（训练） |
|---|---|---|---|
| `fpuReductionMax` | **0.2** | 0.2 | 0.2 |
| `rootFpuReductionMax` | 0.2 | **0.1** | **0.0** |
| `fpuLossProp` | 0.0 | – | – |
| `fpuParentWeight` | 0.0 | – | – |
| `fpuParentWeightByVisitedPolicy` | false | **true** | **true** (pow 2.0) |

量纲：`fpuReductionMax` 是 utility 单位，`winLossUtilityFactor=1.0` ⇒ 跟我们 ±1 的胜负标尺是同一个单位。

## 5. 三个要点（为什么这么设计）

1. **reduction 随 `√已访问质量` 涨**：`mass=0`（刚展开、什么都没搜）→ reduction=0 → 未访问子 = 父估值本身，
   不会平白被罚；越往后（top 手都搜过了、mass→1）→ 未访问子被压 `0.2`。**"先不罚，越搜越罚"**。
2. **方向是「悲观」**：未访问子比父平均**差**，所以搜索**不会**因为"没搜过所以 Q=0"而到处乱逛；
   跟 UCB 的"乐观"（没试过的都当好的）相反。
3. **父值选择**：老版本 `fpuParentWeight` 是父均值 vs 父 NN 值线性插值；新版
   `fpuParentWeightByVisitedPolicy=true` 时用「已访问质量」做权重——mass 小（没搜开）时信 NN 值，
   mass 大（搜开了）时信回传均值。

## 6. 我们的 v24 是什么

**v24 = FPU 0（AlphaZero 式）**：`q[s]` 是零矩阵，未访问子 `Q=0` → ub 里成"中性平局值"。
KataGo 的 fpuValue 在 v24 里没有对应物（v24 没有 node 级 utilityAvg 储备，也没有 policyProbMassVisited）。

## 7. 装到 v24 上的实测（it536，800 sim，8 局面，`tools/fpu_probe.py`）

不用改 v24：wrapper 在每次进入节点时把未访问子的 `q` 预置成 FPU 值
（count=0 时首次访问 `q += (v−q)/1 = v` 会把它冲掉 ⇒ 只影响"第一次选谁"）。
三组：**A 基线(未访问=0) / B FPU R=0.2（KataGo 默认） / C FPU R=0（只换成父值、不减）**

| ply | A 基线 | B FPU | C 只换父值 |
|---|---|---|---|
| 7 | H9 .24 熵3.43 nvis218 根Q−.845 | H9 .91 熵0.55 nvis29 −.632 | H9 .73 熵1.82 nvis150 −.718 |
| 5 | I8 .19 3.62 220 −.773 | H8 .74 1.06 22 −.213 | H8 .37 2.01 53 −.402 |
| 21 | J6 .43 2.76 204 −.963 | F10 .50 0.90 7 −.879 | J6 .40 2.20 161 −.896 |
| 24 | L3 1.00 0.00 1 +.994 | L3 1.00 0.00 1 +.998 | L3 1.00 0.00 1 +.994 |
| 35 | L8 .13 4.38 190 −.978 | H4 .47 1.77 40 −.887 | G3 .40 3.13 190 −.922 |
| 27 | C6 .75 1.86 198 −.888 | C6 1.00 0.01 2 −.562 | C6 .96 0.29 31 −.643 |
| 43 | N6 .08 4.66 182 −.998 | O9 .17 3.40 54 −.997 | O9 .08 4.64 182 −.998 |
| 49 | F5 .94 0.30 6 +.706 | M12 .44 1.47 19 +.744 | F5 .74 1.29 33 +.741 |

均值：

| 量 | A 基线 | B FPU R=.2 | C R=0 |
|---|---|---|---|
| top1 占比 | 0.471 | 0.655 | 0.586 |
| 熵 | 2.626 | 1.145 | 1.922 |
| nvis（访问过的点数） | 152.4 | **21.8** | 100.1 |
| 只访问 1 次的占比 | 0.506 | 0.219 | 0.553 |
| 根 Q | −0.468 | −0.303 | −0.355 |
| 着法 vs 基线 | – | **5/8 变了** | 3/8 变了 |

**读法**：基线（FPU=0）在大半是败势的局面里（根 Q −0.77~−0.998）**把 800 次搜索摊到 152~220 个点上**，
每个点 1 次左右（1访占比 .51）——因为未访问子 Q=0 比已访问的 −0.9 好看太多。
上了 FPU 后收成 **21.8 个点**、top1 从 .47 → .66。FPU 里"只换父值"（C）已经拿了大头，
`reduction √mass` 那一项再额外收紧（C→B 的差）。

## 8. 要小心的话

- **FPU 是启发式，不是"更正确"**：它把未访问的当"略差"，会被罚掉真正的好手（所以 KataGo 的
  `fpuLossProp` 默认 0、并且用 `√mass` 让早期不罚）。
- 我们 v24 的"摊大饼"还有第二个原因：**prior 很平**（这几局面 top1 才 0.04~0.75）+
  `c_init=1.25` 的 exploration 项在 N=800 时 `coef≈36`，`36·prior` 轻松盖过 ±1 的 Q。
  所以 FPU 是在"prior 平 + Q 全负"时最见效。
- 判 FPU 是否更好要看**对局/题库**（如 VCF 题、胜率），不能凭"看起来更集中"。
