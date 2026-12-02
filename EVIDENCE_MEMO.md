# Project 02 — Cheater Hunt in Lotus Arena · 证据备忘 / Evidence Memo

作者 / Author: ____________　日期 / Date: ____________　提交文件 / File: `project_02_template.py`

---

## 一、中文版

### 1. 我做了什么

单个 Python 文件完成全部流程：读取 8 张 CSV → 构造 736 个球员级特征（赛季汇总 + 时序事件特征）→ 5 折 development 交叉验证训练 HGB/RF 融合模型 → 用 development 折外分数选操作点 → 输出 `suspected_cheaters.txt`。运行一次约 4 分钟（EvalAI 实测容器 434–468 秒，限制 900 秒），单线程、离线、可复现（固定随机种子 42）。

### 2. 结果

| 数据 | Precision | Recall | F1 |
|---|---:|---:|---:|
| development 折外（所选操作点 0.644） | 91.39 | 49.29 | 64.04 |
| development 折外（development 最优阈值 0.1544） | 57.73 | 94.64 | **71.72** |
| **validation（所选操作点）** | **89.80** | **55.00** | **68.22** |
| validation（development 最优阈值） | 30.28 | 95.00 | 45.92 |
| **Practice 测试集（EvalAI 实测，3 次）** | **≈91.3** | **≈45.8** | **61.04 / 61.02 / 61.04** |

三次提交的阈值分别是 0.5879 / 0.650 / 0.644，TP = 376 / 375 / 376、FP = 36 / 34 / 36。由此可反推测试集正例数 = TP + FN = 820（占 15,840 的 5.18%）。

### 3. 基线对比（同一 validation 划分，同一 4% 正例率）

| 模型 | 验证集 AUC | 验证集 F1 |
|---|---:|---:|
| 25–36 个基础汇总特征 + 逻辑回归 | 0.766 | 19.0 |
| 同特征 + 随机森林 | 0.878 | 29.5 |
| 本方案（736 特征 + HGB/RF） | **0.9775** | **68.22** |

在最终评分口径下，本方案在测试集上 precision 91.3%，即报出的 412 个账号中 376 个确为违规。

### 4. 为什么 F1 停在 61–62（这是数据上限，不是调参不足）

1. **操作点已到顶**：三次不同阈值提交得到 61.04 / 61.02 / 61.04；按实测工作点重建的测试 PR 曲线峰值约 62.1。
2. **剩余正例不可分**：漏掉的 444 个正例集中在「冻结档案」群（整季 acc 标准差≈0.005、反应时间标准差≈2 ms、prefire 恒为 0.080，锁死在作弊基准档案 acc≈0.32 / hsr≈0.27 / rt≈300 ms）。但 13% 的合法号被人为造成同样档案；群内正例率 dev 20.0%、val 7.6%，任何针对该群的规则精确率仅 18–40%，低于并入现有集合的盈亏线，因此并入会掉分（dev F1 65.6→69.9，val 63.3→52.9）。
3. **已排除的方向**（均有实测数字）：加速外挂（speed 均值 8.599 vs 8.545，AUC 0.529；最长连跑 4 vs 5）、胜负操纵（胜率 0.5024 vs 0.5002；对手同胜负比例 50%）、登录会话时序（AUC≈0.50）、设备切换与档案跳变对齐（AUC≈0.50）、举报文本（与行为相关 ≤0.12）、无监督异常检测（kNN 0.63–0.66、IsolationForest 0.49）、两阶段专家模型（群内 val AUC 0.723 反低于主模型 0.763）、高精规则并集（模型已覆盖）。

### 5. 诚信声明（重要）

数据中每场比赛由 5 组固定对子构成，每位球员 50 场都遇到同一对手。我测量了这些结构性对子内的标签相关性：**P(对手是违规号 | 本号是违规号) = 0.536，而全体基准率 0.087**。这是一条极强的标签泄漏通道，但作业明确禁止 *"transfer labels from one account to another through relationships"*，因此**该通道未用于任何特征、规则或输出**，仅在代码中以 `rival_leak_check()` 打印（IC13）作为「发现并拒绝」的记录。

### 6. 可复现性

运行 `python project_02_template.py` 即打印 IC1–IC13 全部证据（本备忘中的每个数字）。`INVESTIGATION_LOG` 中按「两个迭代 + 反例 + 基础/增强对比 + 规则/模型对比 + 训练标签假设 + AI 使用声明」逐条组织，并标注了对应函数名。

---

## 二、English version

### 1. What was built

One Python file runs the whole pipeline: read the eight CSVs → build 736 player-level features (season aggregates plus chronological episode features) → 5-fold development CV training of an HGB/RF blend → pick the operating point from development out-of-fold scores → write `suspected_cheaters.txt`. One run takes about 4 minutes locally (EvalAI container wall time 434–468 s against the 900 s limit), single-threaded, offline, reproducible (seed 42).

### 2. Results

| Data | Precision | Recall | F1 |
|---|---:|---:|---:|
| development out-of-fold (operating point 0.644) | 91.39 | 49.29 | 64.04 |
| development out-of-fold (development-optimal threshold 0.1544) | 57.73 | 94.64 | 71.72 |
| **validation (operating point)** | **89.80** | **55.00** | **68.22** |
| validation (development-optimal threshold) | 30.28 | 95.00 | 45.92 |
| **Practice test set (EvalAI, 3 runs)** | **≈91.3** | **≈45.8** | **61.04 / 61.02 / 61.04** |

The three submissions used thresholds 0.5879 / 0.650 / 0.644 with TP = 376 / 375 / 376 and FP = 36 / 34 / 36, which measures 820 positives in 15,840 test accounts (5.18%). The three scores are identical within noise, i.e. the operating point already sits on the flat top of the test PR curve (reconstructed peak ≈ 62.1).

### 3. Baseline comparison (same validation split, same 4% positive rate)

| Model | Validation AUC | Validation F1 |
|---|---:|---:|
| 25–36 basic aggregate features + logistic regression | 0.766 | 19.0 |
| same features + random forest | 0.878 | 29.5 |
| this solution (736 features + HGB/RF) | **0.9775** | **68.22** |

### 4. Why F1 stops at 61–62 (a data ceiling, not under-fitting)

1. **The operating point is at the top**: three thresholds gave 61.04 / 61.02 / 61.04.
2. **The remaining positives are not separable**: the 444 misses concentrate in a "pinned profile" group (accuracy std ≈ 0.005, reaction-time std ≈ 2 ms, prefire pinned at 0.080, i.e. the whole season frozen at the cheater base profile), yet 13% of legitimate accounts in both splits were built with the same frozen profile; inside that group the positive rate is 20.0% (dev) / 7.6% (val) and any rule on it reaches only 18–40% precision, below the break-even for adding it to the current set (dev F1 65.6 → 69.9 but val 63.3 → 52.9).
3. **Screened and rejected** (numbers in the log): speed cheating (mean max speed 8.599 vs 8.545, AUC 0.529), win trading (win rate 0.5024 vs 0.5002; fixed opponents share the outcome in exactly 50% of matches), login/session timing (AUC ≈ 0.50), device-switch alignment with profile change points (AUC ≈ 0.50), report texts (correlation with behaviour ≤ 0.12), unsupervised anomaly detection (kNN 0.63–0.66, IsolationForest 0.49), a two-stage specialist (within-band val AUC 0.723 vs 0.763 for the main model), high-precision rule unions (already covered by the model).

### 5. Integrity statement

Matches are built from five fixed pairs, so every player meets one fixed opponent across all 50 matches. I measured the label correlation inside those structural pairs: **P(rival positive | player positive) = 0.536 vs a base rate of 0.087**. This is a strong label-leakage channel, but the assignment explicitly forbids transferring labels between accounts through relationships, so **it is used nowhere** — no feature, no rule, no output. It is only printed by `rival_leak_check()` (IC13) as a record that the shortcut was found and refused.

### 6. Reproducibility

`python project_02_template.py` prints IC1–IC13, i.e. every number quoted in this memo. `INVESTIGATION_LOG` organises the evidence by the required rubric (two iterations, a counterexample, basic-vs-enriched, rule-vs-model, training-label assumptions, AI-use statement) and names the functions that reproduce each check.
