"""Figures for assignment 2 (read results, no hard-coded numbers)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments2"
FIG = ROOT / "figures"
BLUE, GREY, ORANGE = "#2C5F8A", "#9AA5B1", "#C0713C"

main = pd.read_csv(OUT / "tables" / "main_results.csv")
samp = pd.read_csv(OUT / "sample_size.csv")
grp = pd.read_csv(OUT / "group_errors.csv")
summary = json.load(open(OUT / "results.json", encoding="utf-8"))
local = summary["best_local_by_val"]

# ---- Figure 1: main MAE + sample size
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
ax = axes[0]
order = main.sort_values("test_MAE")
ax.bar(order.model, order.test_MAE, color=[BLUE if m == "GBM" else GREY for m in order.model], width=0.6)
for i, v in enumerate(order.test_MAE):
    ax.text(i, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("测试集 MAE（件/时段）")
ax.set_title("（a）四种需求估计方法", loc="left")
ax.set_ylim(0, order.test_MAE.max() * 1.18)

ax = axes[1]
for m, style in [("GBM", "-o"), ("KNN", "--s"), ("KERNEL", "-.^"), ("PART", ":d")]:
    s = samp[samp.model == m].sort_values("train_days")
    if len(s):
        ax.plot(s.train_days, s.test_MAE, style, ms=3.2, lw=1.1, label=m)
ax.set_xlabel("训练天数")
ax.set_ylabel("测试集 MAE")
ax.set_title("（b）样本规模", loc="left")
ax.legend(frameon=False, ncol=2)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_pred.png", bbox_inches="tight")
plt.close(fig)

# ---- Figure 2: group MAE by SKU
sku = grp[grp.group_by == "sku_id"]
piv = sku.pivot(index="group", columns="model", values="MAE").sort_values("GBM")
fig, ax = plt.subplots(figsize=(6.4, 2.4))
x = np.arange(len(piv))
ax.bar(x - 0.19, piv["GBM"], 0.36, color=BLUE, label="全局 GBM")
ax.bar(x + 0.19, piv[local], 0.36, color=ORANGE, label=f"局部 {local}")
ax.set_xticks(x); ax.set_xticklabels(piv.index)
ax.set_ylabel("MAE（件/时段）")
ax.set_title("分 SKU 误差：全局模型与验证集选出的局部模型", loc="left")
ax.legend(frameon=False)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_sku.png", bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: pricing replay
pr = pd.read_csv(OUT / "pricing_results.csv")
order = pr.sort_values("profit", ascending=False)
fig, ax = plt.subplots(figsize=(6.4, 2.4))
names = {"logged": "行为策略", "status_quo": "现状 8 折", "myopic_gbm": "短视+GBM",
         "myopic_knn": "短视+KNN", "myopic_kernel": "短视+核", "myopic_part": "短视+分割"}
ax.bar([names.get(p, p) for p in order.policy], order.profit / 1000, color=BLUE, width=0.6)
for i, v in enumerate(order.profit / 1000):
    ax.text(i, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("30 天累计利润（千元）")
ax.set_title("定价回放：同库存、同随机数、同约束", loc="left")
ax.set_ylim(0, (order.profit.max() / 1000) * 1.15)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_pricing.png", bbox_inches="tight")
print("figures saved", local)
