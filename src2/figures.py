"""Figures for assignment 2: main comparison, sample size, group errors."""
from __future__ import annotations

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

BLUE, GREY, ORANGE = "#2C5F8A", "#9AA5B1", "#C0713C"
OUT = "perishable_pricing/experiments2"

main = pd.read_csv(f"{OUT}/tables/main_results.csv")
samp = pd.read_csv(f"{OUT}/sample_size.csv")
grp = pd.read_csv(f"{OUT}/group_errors.csv")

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
    ax.plot(s.train_days, s.test_MAE, style, ms=3.2, lw=1.1, label=m)
ax.set_xlabel("训练天数")
ax.set_ylabel("测试集 MAE")
ax.set_title("（b）样本规模", loc="left")
ax.legend(frameon=False, ncol=2)
fig.tight_layout(pad=0.5)
fig.savefig("perishable_pricing/figures/fig2_pred.png", bbox_inches="tight")
plt.close(fig)

sku = grp[grp.group_by == "sku_id"]
piv = sku.pivot(index="group", columns="model", values="MAE")
piv = piv.sort_values("GBM")
fig, ax = plt.subplots(figsize=(6.6, 2.4))
x = np.arange(len(piv))
ax.bar(x - 0.19, piv["GBM"], 0.36, color=BLUE, label="全局 GBM")
ax.bar(x + 0.19, piv.iloc[:, 1], 0.36, color=ORANGE, label=f"{piv.columns[1]}")
ax.set_xticks(x); ax.set_xticklabels(piv.index)
ax.set_ylabel("MAE（件/时段）")
ax.set_title("分 SKU 误差：全局模型与最优局部方法", loc="left")
ax.legend(frameon=False)
fig.tight_layout(pad=0.5)
fig.savefig("perishable_pricing/figures/fig2_sku.png", bbox_inches="tight")
print("saved", main.to_dict("records"))
