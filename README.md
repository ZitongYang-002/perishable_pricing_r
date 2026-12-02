# 烘焙鲜品动态定价：第一次作业数据包

主题：基于强化学习的烘焙鲜品动态定价决策研究——考虑保质期与需求不确定性的降价清仓优化

本目录包含第一次作业的完整可复现材料：两个真实数据源、一份校准仿真定价日志（20,160 行）、
数据字典与校验报告、论文插图、LaTeX 源文件与编译好的 PDF（10 页，单栏）。

## 1. 目录结构

```
perishable_pricing/
├── data/
│   ├── raw/                       # 原始真实数据（未修改）
│   │   ├── french_bakery.csv      # 法国烘焙店交易日志 234,005 行
│   │   ├── store_daily.csv        # 德国两店"门店-SKU-日"面板 3,249 行
│   │   └── tree1.json, tree2.json # 来源仓库文件清单（溯源用）
│   └── processed/
│       ├── bakery_pricing_log.csv # 主数据集：20,160 行 × 36 列
│       ├── sim_params.json        # 仿真参数（可审计）
│       ├── sim_summary.json       # 生成汇总
│       ├── sim_validation.json    # 质量校验与弹性回收结果
│       ├── raw_profile.json       # 真实数据画像
│       ├── price_variation.json   # 价格变动检验（证明无法识别弹性）
│       ├── refs_meta.json         # 参考文献元数据核验
│       └── tables/
│           ├── data_dictionary.csv # 36 个字段的中文释义
│           ├── sku_summary.csv     # 分 SKU 描述统计
│           └── slot_profile.csv    # 分时段折扣与销量
├── figures/
│   ├── fig_calibration.png        # 图 1：时段形态校准 + 折扣分布
│   └── fig_elasticity.png         # 图 2：价格-需求弹性 + 折扣时间结构
├── paper/
│   ├── main.tex                   # LaTeX 源文件（ctexart，单栏）
│   ├── main.pdf                   # 编译结果，10 页
│   └── main.log                   # 编译日志
├── scripts/
│   ├── 01_inspect_raw.py          # 原始数据结构检查
│   ├── 02_profile_raw.py          # 真实数据画像
│   ├── 03_crossref_check.py       # Crossref 文献核验（网络受限时失败）
│   ├── 03b_crossref.ps1           # Crossref 备用脚本（429 限流）
│   ├── 03c_openalex.ps1           # OpenAlex 文献核验（可用）
│   ├── 03d_refs_meta.ps1          # DOI 元数据回查
│   ├── 03e_refs_openalex.ps1      # OpenAlex 批量回查（400，未采用）
│   ├── 04_price_variation.py      # 价格变动检验
│   ├── 05_simulate.py             # 仿真数据生成器
│   ├── 06_validate_sim.py         # 数据质量与校准校验
│   └── 07_figures.py              # 论文插图
└── README.md
```

## 2. 真实数据来源

| 数据集 | 内容 | 规模 | 来源 |
|---|---|---|---|
| 法国烘焙店交易日志 | 逐笔交易：时间戳、商品、数量、单价 | 234,005 行 / 136,451 单 / 149 SKU / 600 天 | Kaggle *French Bakery Daily Sales*（matthieugimbert），GitHub 镜像 `letyrsl/bakery-sales-analysis` |
| 德国双店日报面板 | 门店×SKU×日：销量、报废量、单价 | 3,249 行 / 5 SKU / 2 店 / 359 天 | GitHub `suraj5424/Bakery-Sales-Analysis-Dashboard-and-Prediction` |

下载地址（2026-11 核验可访问）：

- https://raw.githubusercontent.com/letyrsl/bakery-sales-analysis/main/bakery-sales-dataset.csv
- https://raw.githubusercontent.com/suraj5424/Bakery-Sales-Analysis-Dashboard-and-Prediction/main/data.csv

许可说明：两个仓库均为公开研究数据，仓库本身未声明统一许可证。**仅用于课程作业的方法验证，
正式发表或商业使用前请回到原始数据集页面核对许可条款。** 原始文件已原样保存在 `data/raw/`，
未做任何改写。

## 3. 为什么需要仿真数据

真实数据能刻画"卖了多少"，但不能回答"如果降价会卖多少"：

- 47.65% 的 SKU 只有一个价格点；头部 SKU 价格变异系数 3.0%–5.1%；
- 传统法棍分时均价从 7 时 1.242 欧元降至 20 时 1.200 欧元，全天价差仅 3.4%，更像年度调价；
- 两个数据集都没有库存、剩余保质期、折扣标记；
- 没有反事实，价格由店长内生决定。

因此采用"真实数据校准形态、仿真数据承载决策"的路线。仿真器的参数全部写在
`data/processed/sim_params.json`，可逐项审计。

## 4. 主数据集

`data/processed/bakery_pricing_log.csv`（UTF-8 BOM，Excel 可直接打开）

- 规模：20,160 行 × 36 列 = 2 店 × 8 SKU × 180 天 × 7 时段
- 日期：2024-03-01 至 2024-08-27
- 划分：train 13,440 行（前 120 天）/ val 3,360 行 / test 3,360 行
- 每个"门店-SKU-日"组合恰好 7 行，无缺失、无重复主键

关键校验（详见 `sim_validation.json`）：

| 项目 | 结果 |
|---|---|
| 账实差异（上架 − 售出 − 报废） | 0 |
| 上架 / 售出 / 报废 | 100,159 / 90,334 / 9,825 件 |
| 报废率 | 9.81%（真实面板 13.03%） |
| 收入 / 利润 / 毛利率 | 821,669 元 / 441,517 元 / 53.73% |
| 售罄率 / 需求截断率 / 服务水平 | 9.79% / 7.68% / 91.94% |
| 时段份额相关系数（对真实） | 0.986 |
| 弹性（潜在需求 OLS） | −1.559（设计真值 −1.769） |
| 弹性（实际销量 OLS） | −1.285（缺货截断导致低估 17.6%） |

字段释义见 `data/processed/tables/data_dictionary.csv`。

## 5. 复现步骤

环境：Windows，Python 3.12，TeX Live 2025（XeTeX），pandas 3.1 / numpy 2.5 / matplotlib 3.11。

```powershell
# 在仓库根目录执行（perishable_pricing 的上一级）
python perishable_pricing/scripts/01_inspect_raw.py
python perishable_pricing/scripts/02_profile_raw.py
python perishable_pricing/scripts/04_price_variation.py
python perishable_pricing/scripts/05_simulate.py       # 生成主数据集
python perishable_pricing/scripts/06_validate_sim.py   # 质量校验
python perishable_pricing/scripts/07_figures.py        # 生成插图

cd perishable_pricing/paper
xelatex main.tex
xelatex main.tex                                       # 第二遍解析交叉引用
```

仿真器使用固定随机种子 `20240301`，重复运行结果一致。若需重新下载真实数据，
使用第 2 节的 URL，并保证文件名为 `french_bakery.csv` 与 `store_daily.csv`。

## 6. 论文

`paper/main.pdf`：10 页，单栏，XeLaTeX 编译。

- 第 1 节 应用场景
- 第 2 节 建模与指标讨论（含 2.3 机器学习的作用与边界）
- 第 3 节 数据描述（真实数据、价格变动检验、仿真机制、质量校验）
- 第 4 节 拟用什么方法解决（基线、DQN/PPO/SAC、评估与消融）

## 7. 已知局限

1. 主数据集是**校准仿真数据**，不是真实交易；弹性、促销提升、成本率、安全库存均为显式假设。
2. 绝对价格按中国社区门店水平设定（6–22 元），SKU 间相对价格参照真实数据。
3. 未纳入竞品定价、消费者策略性等待、跨店库存调拨。
4. 测试集需求均值（4.51）低于训练集（5.01），源于 8 月季节性回落，是有意的分布漂移。
5. 法国门店午后闭店导致 13–15 时交易近乎为零，时段份额采用"经验 ×0.5 + 均匀 ×0.5"平滑，
   该处理已在论文与 `sim_params.json` 中注明。
