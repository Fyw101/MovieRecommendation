# data/

数据目录不入库（见根目录 `.gitignore`），克隆后需要自己准备：

```bash
python scripts/fetch_data.py          # 下载到 data/raw/ml-latest-small/
```

期望结构：

```text
data/raw/ml-latest-small/
├── ratings.csv   # userId,movieId,rating,timestamp
├── movies.csv    # movieId,title,genres
├── tags.csv      # userId,movieId,tag,timestamp
└── links.csv     # movieId,imdbId,tmdbId
```

- 数据集：MovieLens ml-latest-small（100,836 条评分 / 610 位用户 / 9,742 部电影），由 GroupLens Research 提供，仅限非商业研究用途。
- 如果要用更大的 ml-1m / ml-25m，把 `--data-dir` 指向对应目录即可，代码不做规模假设（`BiasedMF` 的 ALS 在百万级评分上会变慢，建议改用隐式 ALS 或分批）。
