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
| **能接受你自己的输入** | 录入电影、填写属性与片单都能立刻生效——新用户用 **fold-in 解 `pᵤ`**（不重训），新电影用内容近邻近似 `qᵢ`，并显式区分「模型推不动」与「产品给保量位」 |
| **CI 可复现** | 110 个单元测试**全部基于合成数据**，不需要下载数据集即可跑 CI；另有一个端到端训练冒烟流水线，把指标写进 Actions Summary |

---

## 2. 快速开始

```bash
# 1) 安装（Python 3.10+，本地验证于 3.12）
pip install -e ".[dev]"

# 2) 下载数据
python scripts/fetch_data.py --all      # ml-latest-small(1MB, 主数据集) + ml-1m(6MB, 人群先验用)
                                        # 只下主数据集也行，人群属性会自动降级为不参与打分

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
│   ├── content.py         # 类型 one-hot(稀有降权) + 标签 TF-IDF + 年代 → 分块 top-k 近邻
│   ├── hybrid.py          # RecommenderEngine：四路 z-score 融合 + 解释 + 冷启动兜底
│   ├── store.py           # SQLite：自定义电影、访客档案与评分
│   ├── catalog.py         # ExtendedCatalog：把用户录入的电影并入候选集（增量近邻）
│   ├── demographics.py    # ml-1m 人群→类型偏好先验（三层 backoff + 经验贝叶斯收缩）
│   ├── onboarding.py      # GuestRecommender：新用户 fold-in 折算 p_u + 先验路 + 保量位
│   ├── evaluate.py        # RMSE/MAE + P@K/R@K/NDCG@K/MAP@K/coverage/novelty
│   ├── train.py           # 训练入口（--tune 超参，--tune-weights 权重，构建人群先验表）
│   └── api.py             # FastAPI 服务 + 静态前端挂载
├── static/                # index.html / app.js / styles.css，原生实现无构建步骤
├── tests/                 # 合成数据 fixture，覆盖数据/模型/引擎/指标/存储/目录/接口
├── notebooks/             # eda_and_analysis.ipynb：稀疏度、长尾、偏置来源、邻居抽检
├── scripts/fetch_data.py  # 可复现的数据下载（--all 连 ml-1m 一起下）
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
    B --> C3["Content<br/>类型 one-hot + 标签 TF-IDF + 年代"]
    C1 --> D["hybrid.py<br/>候选集内 z-score → 加权融合"]
    C2 --> D
    C3 --> D
    C0 --> D
    D --> E["evaluate.py<br/>P/R/NDCG/MAP/coverage/novelty"]
    D --> F["api.py FastAPI"]
    F --> G["static/ 前端"]

    H["SQLite: 用户录入的电影 / 访客属性 / 片单"] --> I["catalog.py<br/>扩展候选集 + 增量近邻"]
    H --> J["onboarding.py<br/>fold-in 解 p_u"]
    C3 --> I
    C2 --> J
    C1 --> J
    K["ml-1m 人群先验<br/>demographics.py"] --> J
    I --> D
    J --> F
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
| `GET` | `/api/search?q=&limit=` | 标题子串检索（跨内置目录 + 自定义电影） |
| `GET` | `/api/movies/{id}` | 电影元信息（内置或自定义） |
| `POST` | `/api/movies` | 录入自定义电影：`{title, year, genres, tags}`，返回分配的 `movie_id` |
| `GET` | `/api/custom-movies` | 已录入的自定义电影 |
| `DELETE` | `/api/movies/{id}` | 删除自定义电影（同时回收候选集） |
| `POST` | `/api/visitors` | 创建访客：`{gender, age_bucket, education, favorite_genres, ratings[]}` |
| `POST` | `/api/visitors/{id}/ratings` | 追加评分（upsert，同一部不会重复计） |
| `GET` | `/api/visitors/{id}` | 访客档案 + fold-in 支持数 + 命中的人群格子 |
| `GET` | `/api/visitors/{id}/recommendations?k=10&use_demographics=true&cold_start_slots=0` | 新用户推荐，可关先验、可给新片保量位 |
| `GET` | `/api/demographics/options` | 前端表单选项 + 先验是否可用 + 代理变量说明 |
| `GET` | `/api/catalog` | 当前候选集规模（内置 / 自定义 / 总计）与库内统计 |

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

## 7. 自定义用户与电影（不重训也能用）

页面上可以直接玩两件事：**录入一部自己的电影**、**用一个全新用户的属性和片单要推荐**。

### 7.1 新用户：fold-in 而不是重训

固定训练好的物品矩阵 `Q`，对这个用户的评分显式解一次岭回归：

```
min_p  Σ_(i∈他的片单) (r_ui − μ − b_u − b_i − p·q_i)² + λ‖p‖²
```

即 ALS 里「只更新一行」，交替更新 `b_u` 与 `p` 四次即可收敛。因此新用户体验与老用户走同一套 MF 打分逻辑；测试 `test_fold_in_recovers_trained_user_vector` 会拿某个训练用户自己的评分做 fold-in，断言得到的向量与 ALS 学出来那一行的**余弦相似度 > 0.6**。

### 7.2 人群先验：为什么需要 ml-1m

主数据集 `ml-latest-small` **不包含任何人口属性**，只用它学不出「什么人群偏好什么类型」，年龄/性别就退化成人工规则。所以额外借一份 `ml-1m`（两个子集**共享同一套 movieId**）统计人群→类型的 log-lift：

```
lift(g|group) = log( share(group 的评分中类型 g 的占比) / share(全局占比) ) × n/(n+30)
```

- 乘 `n/(n+30)` 是经验贝叶斯式收缩，样本少的组自动往「无偏好」拉；
- 查询时三层 **backoff**：`(gender, age, edu)` → `(gender, age)` → `(age)` → 全局，样本不足 25 人不上跳；
- 产出一张 78 格 / 18 类型的表（`artifacts/demographics.json`，构建一次约 20 秒，之后毫秒级加载）。

**诚实边界**：ml-1m 也没有 `education` 字段，学历是用职业做的**代理变量**（其中 code 4 本身就是 "college/grad student"）。接口 `/api/demographics/options` 与 README 都明确标注，不声称是从学历学出来的。

实测（同一片单、同一候选集，只换属性）：18-24 女性研究生与 56 岁以上男性给出的列表顺序不同；把 `use_demographics=false` 关掉后，同属性用户的列表也会变化——这两条对比都在测试里断言过。

### 7.3 新电影：能进候选集，但要认清它缺什么

| 打分路 | 自定义电影能拿到分数吗 | 原因 |
| --- | --- | --- |
| 内容相似 | ✅ 精确 | 类型/年代/标签都在你的输入里 |
| MF 预测 | ⚠️ 近似 | 用内容近邻的物品向量加权折叠出一个 `q`，并乘 0.5 收缩——是 cold-start 近似，不是学出来的 |
| ItemCF | ❌ 恒为 0 | 没有任何共现记录 |
| 热度 | ❌ 恒为 0 | 没人评过 |

因为四路里只有两路有信号，纯模型分数下新片会排在**中游偏后**（合成数据实测：内容完全一致的克隆片排第 43/60）。我没有偷偷给它加权，而是做成了显式的**新片保量位** `cold_start_slots`：

```bash
curl "http://127.0.0.1:8000/api/visitors/1/recommendations?k=8&cold_start_slots=1"
```

保证本页内至少 1 个名额给新内容，从榜尾挤掉普通结果——这是工业界对新内容的常规做法（探索流量/扶持位），把它建模化反而会掩盖「模型确实推不动零交互物品」这个事实。测试 `test_new_movie_needs_exploration_boost` 同时断言「不给配额时它排得靠后」和「给了配额就一定出现」，把模型行为和产品决策分开验证。

### 7.4 存储与实现位置

- SQLite 落在 `data/app.db`（已 gitignore），表结构见 [store.py](src/movierec/store.py)：`custom_movies / visitors / visitor_ratings`；
- 自定义电影 ID 从 `1_000_001` 起编号，与 MovieLens 的 `movieId`（最大 49530）永不冲突；
- 录入新片时**不重算 n×n 相似度矩阵**：`ContentModel.add_items()` 只算新列并把每个老物品的邻居表做 top-k 合并，`O(n·k)`，实测加一部片 < 100ms；
- 前端「录入我的电影」「新用户模拟」两个面板，人群属性、片单、保量位、先验开关都可交互，`visitorMeta` 会回显这次用的哪个格子、支持人数多少、top 偏好类型。

## 8. 前端

`static/` 下三个文件，原生 HTML/CSS/JS，**没有构建步骤、没有外部依赖、不请求 CDN**。

- 用户 ID / 数量 / 策略可交互，五路策略切换用于直观对比「混合 vs 单路」的差异；
- 卡片强度条按**当前列表内**分数 min-max 归一（融合分只有相对意义，不展示绝对值）；
- 卡片上的 `★ 4.27 · 1.1k 人评分` 来自**训练集**统计，留出集信息不会透到前端；
- 相似电影区支持标题检索（datalist 走 `/api/search`），内容相似与共现相似口径并列可切换；
- 所有文本用 `textContent` 写入 DOM，不用 `innerHTML` 拼接用户数据。

---

## 9. 测试与 CI

```text
110 passed in ~5s  ·  tests/conftest.py 构造 50×60 的合成数据集（带真实的类型偏好与用户偏置信号）
```

覆盖点（节选）：

- 数据层：时间切分边界、`(user, movie)` 不重叠、标题年份解析、`imdbId` 浮点污染、缺失 `tags.csv`；
- 模型层：Baseline 能否还原植入的 `b_u/b_i`（相关系数 > 0.9）、ALS 是否优于 Baseline、Item-CF 孪生物品能否成为邻居而反向偏好物品必须被排除、`_topk_per_row` 的 self 剔除与正数过滤；
- 指标层：用 FakeEngine 手算 P@K / NDCG@K / MAP@K（命中在第 1 位与第 2 位的差别）、`rating ≥ threshold` 过滤、coverage 定义；
- 引擎层：`exclude_seen` 生效、结果确定性、常数列 z-score 安全、冷启动用户退化为热度榜、未知策略报错；
- 存储层：自定义 ID 不与 MovieLens 冲突、评分 upsert 不重复、跨连接持久化、删除访客级联清评分；
- 目录扩展层：新片进入候选集、内容近邻可查、CF 口径对新片返回空、删除后索引完整回滚、`sync()` 幂等；
- 新用户层：fold-in 向量与 ALS 训练行的余弦 > 0.6、无片单也能出结果、人群属性/先验开关会改变排序、格子样本不足时按 backoff 上跳；
- 接口层：五种策略都能出结果、`404/422/503` 三类错误、OpenAPI 路由齐全、静态页可访问、访客全流程。

CI（`.github/workflows/ci.yml`）两个 job：`test`（Python 3.10 / 3.11 矩阵，**无需任何数据集**）与 `train`（下载数据 → 训练 → 把指标表写进 Actions Summary）。

---

## 10. 已知局限

- **只用显式评分做排序信号**：`rating ≥ 4` 当隐式正反馈，未把评分时间衰减纳入，近期偏好被历史淹没；
- **融合权重是全局一套**：对不同活跃度的用户用同一组权重，重度用户其实更该信 ItemCF；
- **没有向量召回与负采样**：ALS 只拟合观测到的评分，未做 BPR / 隐式 ALS，排序指标天花板受限；
- **推理是单机全库排序**：每次 `rank()` 对 9,742 个物品打分（本机实测 `k=20` 端到端约 33 ms），没有做倒排裁剪或近似最近邻，QPS 上不去；
- **数据集本身有选择偏差**：MovieLens 只包含用户主动评分的电影，NDCG 数值不能与全曝光日志场景的线上指标比较；
- **人群先验是「旁路」不是「特征交叉」**：它只在类型维度上抬降分数，无法表达「这个年龄段的这个人偏好这位导演」这种交叉；且**学历是职业代理变量**，ml-1m 没有真实 education 字段；
- **新电影不进训练矩阵**：`q_i` 由内容近邻折叠近似、ItemCF 分数恒为 0，要靠保量位才能在首页露出，真实上线需要增量训练或双塔泛化；
- **单机 SQLite**：`data/app.db` 没有并发写入设计与用户鉴权，自定义电影是全局共享的（任何人录入都会进所有人的候选集），多人场景需要加归属字段与隔离。

## 11. 后续计划

- [ ] 加入隐式 ALS / BPR 负采样，对比显式 MF 的 NDCG 提升幅度
- [ ] 双塔（PyTorch）+ Faiss ANN 召回，报告 recall@100 与延迟对照
- [ ] 融合层改为 Learning-to-Rank（用离线指标当标签学权重），替代手动网格
- [ ] 按用户活跃度分层的权重策略 + 时间衰减因子
- [ ] 新用户 onboarding 冷启动：先选 5 部片再进入推荐，并把属性从旁路升级为特征交叉
- [ ] 线上协议：留出一段时间窗做「模拟上线」评估，报告位置偏差与新颖度权衡

---

## 12. 环境与许可

- 本地验证：Python 3.12.4 / numpy 1.26 / pandas 2.2 / scipy 1.13 / scikit-learn 1.4 / FastAPI 0.135，`requirements.txt` 记录实际验证过的最低版本。
- 数据：[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/)（主数据集）+ [ml-1m](https://grouplens.org/datasets/movielens/1m/)（仅用于人群属性先验），均由 GroupLens Research 提供，限非商业研究用途。数据集、训练产物与 `data/app.db` 均不入仓库。
- 本项目为学习/作品集用途，代码 MIT 许可。
