# 电影推荐系统 · MovieLens Hybrid Recommender

[![CI](https://github.com/Fyw101/MovieRecommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/Fyw101/MovieRecommendation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-orange)

基于 **MovieLens ml-latest-small** 的混合电影推荐系统：手写带偏置的矩阵分解（ALS）与 Item-CF，叠加类型/标签内容相似度做融合排序，配完整的离线评估协议、FastAPI 服务与零依赖前端。

`协同过滤` · `矩阵分解` · `TF-IDF 内容召回` · `NDCG@10` · `FastAPI` · `pytest` · `GitHub Actions`

---

## 1. 为什么值得看一眼

| 关注点 | 这个仓库怎么做的 |
| --- | --- |
| **不套库** | Item-CF、ALS 矩阵分解、偏置基线、内容相似全部自己实现（`numpy` + `scipy.sparse`，四路模型约 420 行），没有用 `surprise` / `lightfm` |
| **评估诚实** | 按**用户时间序**留出每人最后 3 条评分，而不是随机切分；同一模型在随机切分下指标通常高出一截，这里刻意报告更难的协议下的数字 |
| **工程可行** | 9742×9742 的相似度矩阵**逐行取 top-k**，不展开稠密数组；全流程（含四路训练 + 权重搜索 + 离线评估）单机 **约 2.7 分钟**跑完 |
| **融合有依据** | 四路分数先各自在候选集内做 **z-score 标准化**再加权，避免 MF 的绝对量级吞掉内容信号；权重是网格搜出来的（`--tune-weights`），不是拍脑袋 |
| **冷启动有兜底** | 无 ≥4 星历史的用户退化为「正残差投票」；完全无历史退化为热度榜；无标签电影退化为纯类型相似——都不会抛异常 |
| **可解释** | 每条推荐返回 `reasons`：Item-CF 邻居（含你给的星级）、内容近邻（含相似度）、命中的偏好类型 |
| **CI 可复现** | 72 个单元测试**全部基于合成数据**，不需要下载数据集即可跑 CI；另有一个端到端训练冒烟流水线，把指标写进 Actions Summary |

---

## 2. 快速开始

```bash
# 1) 安装（Python 3.10+，本地验证于 3.12）
pip install -r requirements.txt

# 2) 下载数据（约 1 MB，免 API key）
python scripts/fetch_data.py

# 3) 训练 + 离线评估 + 融合权重搜索，产物写入 artifacts/
python -m movierec.train --tune-weights

# 4) 启动服务
uvicorn movierec.api:app --reload --port 8000
```

打开 <http://127.0.0.1:8000/> 看推荐页，<http://127.0.0.1:8000/docs> 看交互式接口文档。

跑测试：

```bash
pytest -v
```

---

## 3. 目录结构

```text
MovieRecommendation/
├── src/movierec/
│   ├── config.py          # 路径与默认超参（frozen dataclass）
│   ├── dataset.py         # 加载/标题年份解析/user-item 索引/时间序切分
│   ├── collaborative.py   # GlobalMean、Baseline(mu+bu+bi)、BiasedMF(ALS)、ItemCF
│   ├── content.py         # 类型 one-hot(稀有降权) + 标签 TF-IDF → 分块 top-k 近邻
│   ├── hybrid.py          # RecommenderEngine：四路 z-score 融合 + 解释 + 冷启动兜底
│   ├── evaluate.py        # RMSE/MAE + P@K/R@K/NDCG@K/MAP@K/coverage/novelty
│   ├── train.py           # 训练入口（--tune 网格搜 MF 超参，--tune-weights 搜融合权重）
│   └── api.py             # FastAPI 服务 + 静态前端挂载
├── static/                # index.html / app.js / styles.css，原生实现无构建步骤
├── tests/                 # 合成数据 fixture，覆盖数据层/模型层/引擎/指标/接口
├── notebooks/             # eda_and_analysis.ipynb：稀疏度、长尾、偏置来源、邻居抽检
├── scripts/fetch_data.py  # 可复现的数据下载
├── .github/workflows/ci.yml
└── data/raw/              # 数据集（.gitignore，不入库）
```

---

## 4. 系统设计

```mermaid
flowchart LR
    A["ratings.csv / movies.csv / tags.csv"] --> B["dataset.py<br/>索引 + 按用户时间序切分"]
    B --> C0["Baseline 预测<br/>mu + bu + bi（带收缩）"]
    C0 --> C1["BiasedMF (ALS)<br/>显式评分预测"]
    C0 --> C2["ItemCF<br/>残差余弦 top-k 邻居"]
    B --> C3["Content<br/>类型 one-hot + 标签 TF-IDF"]
    C1 --> D["hybrid.py<br/>候选集内 z-score → 加权融合"]
    C2 --> D
    C3 --> D
    C0 --> D
    D --> E["evaluate.py<br/>P/R/NDCG/MAP/coverage/novelty"]
    D --> F["api.py FastAPI"]
    F --> G["static/ 前端"]
```

### 4.1 数据与切分

- 100,836 条评分、610 位用户、9,742 部电影、3,683 条标签，稀疏度 **1.70%**；单用户平均只看 165 部，覆盖率天花板 1.7%，所以必须做个性化而不是热门榜。
- `temporal_split`：每个用户按 `timestamp` 排序，**最后 3 条**进测试集。同一个 `(user, movie)` 不会同时出现在两边。
- 标题解析：`Toy Story (1995)` → `title="Toy Story"`、`year=1995`；`links.csv` 的 `imdbId` 因为有缺失值会被 pandas 读成 `114709.0`，统一格式化成 `tt0114709` 给前端做外站跳转。

### 4.2 三层评分模型

| 模型 | 公式 / 做法 | 用途 |
| --- | --- | --- |
| Baseline | `r̂ = μ + b_u + b_i`，偏置带阻尼（除以 `n + reg`） | 消除「用户手松手紧 / 电影整体好坏」的主效应，冷启动物品自动退回 `μ + b_u` |
| BiasedMF | 最小化 `Σ(r_ui − μ − b_u − b_i − p_u·q_i)² + λ(‖p‖²+‖q‖²)`，ALS 交替闭式解 | 打分主力，测试集 **RMSE 最低**；`rank_scores = Q·p_u + b_i` 也用于排序 |
| ItemCF | 在**残差矩阵** `r − baseline` 上算余弦，`shrinkage` 抑制低频对，逐行 top-k 后取 `max(sim, simᵀ)` 保证方向一致 | 排序主力，NDCG 高于 MF；同时为解释提供「你看过的哪部片导致了这条推荐」 |

> **踩坑记录**：残差 Item-CF 打分（RMSE 0.984）**不如**纯 Baseline（0.962）——当某个物品的 top-k 邻居与用户历史交集很小时，加权平均被少数噪声邻居主导。结论是分工：**MF 负责打分，ItemCF 负责排序**，各取所长。

### 4.3 内容侧与融合

- 特征 = 类型 one-hot（按出现次数 `1/√count` 降权，避免两部冷门黑色电影被判「完全相似」） + 标签 TF-IDF（`sublinear_tf`，最多 800 维），行归一化后分块算余弦。
- 标签只覆盖 16% 的电影，因此内容路单独排序几乎不可用（NDCG 见下表）；它的价值在于**续集/同系列召回**与**冷启动**，例如 `Toy Story → Toy Story 2`。为了让「同为 Crime/Drama 但相隔 40 年」的两部电影不再被判为完全相似，内容特征里加了年代 one-hot。
- 融合：`score = w·z(·)` 四路加权，每一路先在**候选集**（剔除已看）内做 z-score 标准化，常数列安全置零；权重由 `--tune-weights` 在留出集上网格搜出（搜索表见 `artifacts/metrics.json` 的 `tune.weights`），默认值即搜索结果。

---

## 5. 离线评估结果

协议：对每位用户，在「训练集未看过的约 9,580 部」（9,742 − 人均 162 部）里取 Top-10，测试集中 `rating ≥ 4` 视为正样本；`train = 99,006 / test = 1,830`。

**排序指标（NDCG@10 主看）**

| 策略 | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Coverage |
| --- | --- | --- | --- | --- | --- |
| popularity | 0.0087 | 0.0390 | 0.0256 | 0.0151 | 0.63% |
| content | 0.0012 | 0.0040 | 0.0033 | 0.0019 | **19.04%** |
| mf | 0.0109 | 0.0499 | 0.0311 | 0.0179 | 5.31% |
| item_cf | 0.0143 | 0.0668 | 0.0454 | 0.0292 | 10.09% |
| **hybrid** | **0.0177** | **0.0850** | **0.0545** | **0.0342** | 6.99% |

**评分预测指标（测试集 1,830 条）**

| 模型 | RMSE | MAE |
| --- | --- | --- |
| global_mean | 1.1096 | 0.9056 |
| baseline (μ+b_u+b_i) | 0.9615 | 0.7444 |
| **BiasedMF** | **0.9381** | **0.7236** |
| ItemCF(残差) | 0.9839 | 0.7376 |

三点结论：

1. 混合策略 NDCG@10 **0.0545**，比最强单路 ItemCF 高 **+20%**，比热门榜高 **+113%**，MAP 与 Recall 同样领先；
2. 内容路单独排序最差（0.0033）但 **coverage 19%**（最高，是混合策略的 2.7 倍）——它负责长尾与冷启动，因此只给 0.15 的权重；权重搜索表显示 `mf=0.35 / item_cf=0.40 / content=0.15 / pop=0.10` 最优，比默认起点 0.45/0.30 高 3.2%，说明**邻居投票比显式预测更适合做排序**；
3. 打分和排序是两件事：MF 在 RMSE 上最优、ItemCF 在 NDCG 上最优，所以引擎里两者并存而不是二选一。

> 复现命令：`python -m movierec.train --tune-weights`，产物 `artifacts/metrics.json` 含完整指标、超参与权重搜索表。由于 ALS 使用固定随机种子（`seed=42`），同版本依赖下结果可复现。

---

## 6. 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 服务与模型状态、数据集规模 |
| `GET` | `/api/metrics` | 训练产出的完整离线指标 |
| `GET` | `/api/users?limit=&offset=` | 可用用户及其评分数（610 位） |
| `GET` | `/api/users/{id}/recommendations?k=10&strategy=hybrid&exclude_seen=true` | 推荐列表，`strategy ∈ hybrid/mf/item_cf/content/popularity` |
| `GET` | `/api/users/{id}/profile` | 看过数量、平均分、偏好类型、高分片单 |
| `GET` | `/api/users/{id}/rating?movie_id=` | 预测评分 vs 真实评分 |
| `GET` | `/api/movies/{id}/similar?k=10&strategy=content\|cf` | 相似电影（内容 / 共现两种口径） |
| `GET` | `/api/search?q=&limit=` | 标题子串检索 |
| `GET` | `/api/movies/{id}` | 电影元信息 |

```bash
curl "http://127.0.0.1:8000/api/users/42/recommendations?k=3"
```

```json
[
  {
    "movie_id": 3160,
    "title": "Magnolia",
    "year": 1999,
    "genres": ["Drama"],
    "imdb_id": "tt0175880",
    "rank": 1,
    "score": 4.077,
    "predicted_rating": 5.0,
    "rating_count": 51,
    "mean_rating": 3.71,
    "reasons": [
      "你看过的《2001: A Space Odyssey》(5.0星) 与其高度相关",
      "你看过的《Platoon》(5.0星) 与其高度相关",
      "内容特征与《Scent of a Woman》相似(1.00)"
    ]
  }
]
```

`score` 是四路 z-score 的加权和，只有同一用户内部的相对意义（前端因此按列表内 min-max 画强度条，不展示原始值）；`rating_count` / `mean_rating` 来自**训练集**统计。

错误约定：未知用户/电影 `404`，非法参数 `422`，模型未训练 `503`（带下一步命令提示）。

---

## 7. 前端

`static/` 下三个文件，原生 HTML/CSS/JS，**没有构建步骤、没有外部依赖、不请求 CDN**。

- 用户 ID / 数量 / 策略可交互，五路策略切换用于直观对比「混合 vs 单路」的差异；
- 卡片强度条按**当前列表内**分数 min-max 归一（融合分只有相对意义，不展示绝对值）；
- 卡片上的 `★ 4.27 · 1.1k 人评分` 来自**训练集**统计，留出集信息不会透到前端；
- 相似电影区支持标题检索（datalist 走 `/api/search`），内容相似与共现相似口径并列可切换；
- 所有文本用 `textContent` 写入 DOM，不用 `innerHTML` 拼接用户数据。

---

## 8. 测试与 CI

```text
72 passed in ~1s  ·  tests/conftest.py 构造 50×60 的合成数据集（带真实的类型偏好与用户偏置信号）
```

覆盖点（节选）：

- 数据层：时间切分边界、`(user, movie)` 不重叠、标题年份解析、`imdbId` 浮点污染、缺失 `tags.csv`；
- 模型层：Baseline 能否还原植入的 `b_u/b_i`（相关系数 > 0.9）、ALS 是否优于 Baseline、Item-CF 孪生物品能否成为邻居而反向偏好物品必须被排除、`_topk_per_row` 的 self 剔除与正数过滤；
- 指标层：用 FakeEngine 手算 P@K / NDCG@K / MAP@K（命中在第 1 位与第 2 位的差别）、`rating ≥ threshold` 过滤、coverage 定义；
- 引擎层：`exclude_seen` 生效、结果确定性、常数列 z-score 安全、冷启动用户退化为热度榜、未知策略报错；
- 接口层：五种策略都能出结果、`404/422/503` 三类错误、OpenAPI 路由齐全、静态页可访问。

CI（`.github/workflows/ci.yml`）两个 job：`test`（Python 3.10 / 3.11 矩阵，**无需数据集**）与 `train`（下载数据 → 训练 → 把指标表写进 Actions Summary）。

---

## 9. 已知局限

- **只用显式评分做排序信号**：`rating ≥ 4` 当隐式正反馈，未把评分时间衰减纳入，近期偏好被历史淹没；
- **融合权重是全局一套**：对不同活跃度的用户用同一组权重，重度用户其实更该信 ItemCF；
- **没有向量召回与负采样**：ALS 只拟合观测到的评分，未做 BPR / 隐式 ALS，排序指标天花板受限；
- **推理是单机全库排序**：每次 `rank()` 对 9,742 个物品打分（本机实测 `k=20` 端到端约 33 ms），没有做倒排裁剪或近似最近邻，QPS 上不去；
- **数据集本身有选择偏差**：MovieLens 只包含用户主动评分的电影，NDCG 数值不能与全曝光日志场景的线上指标比较。

## 10. 后续计划

- [ ] 加入隐式 ALS / BPR 负采样，对比显式 MF 的 NDCG 提升幅度
- [ ] 融合层改为 Learning-to-Rank（用离线指标当标签学权重），替代手动网格
- [ ] 按用户活跃度分层的权重策略 + 时间衰减因子
- [ ] ANN 召回（Faiss/hnswlib）+ Redis 缓存，把单请求延迟压到 10 ms 内
- [ ] 线上协议：留出一段时间窗做「模拟上线」评估，报告位置偏差与新颖度权衡

---

## 11. 环境与许可

- 本地验证：Python 3.12.4 / numpy 1.26 / pandas 2.2 / scipy 1.13 / scikit-learn 1.4 / FastAPI 0.135，`requirements.txt` 记录实际验证过的最低版本。
- 数据：[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/)（GroupLens Research，研究用途许可）。数据集与训练产物均不入仓库，`data/raw/`、`artifacts/` 已在 `.gitignore` 中。
- 本项目为学习/作品集用途，代码 MIT 许可。
