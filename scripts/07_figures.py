"""Paper figures: calibration check, discount structure, elasticity, shelf-life effects."""
from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

BLUE = "#2C5F8A"
GREY = "#9AA5B1"
ORANGE = "#C0713C"
DARK = "#333333"

df = pd.read_csv("perishable_pricing/data/processed/bakery_pricing_log.csv", encoding="utf-8-sig")
val = json.load(open("perishable_pricing/data/processed/sim_validation.json", encoding="utf-8"))
valid = df[df.action_valid == 1]

# ------------------------------------------------------------------ Figure 1
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))

ax = axes[0]
x = np.arange(7)
labels = ["07–09", "09–11", "11–13", "13–15", "15–17", "17–19", "19–21"]
real = np.array(val["slot_share_real"])
sim = np.array(val["slot_share_sim"])
tgt = np.array(val["slot_share_target"])
ax.bar(x - 0.19, real, 0.36, color=GREY, label="真实交易（法国店）")
ax.bar(x + 0.19, sim, 0.36, color=BLUE, label="仿真日志")
ax.plot(x, tgt, "o--", color=ORANGE, ms=3.2, lw=1.0, label="校准目标")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=35, ha="right")
ax.set_ylabel("销量份额")
ax.set_title("（a）时段需求形态：真实 vs 仿真", loc="left")
ax.legend(frameon=False, loc="upper right")
ax.set_ylim(0, max(real.max(), sim.max()) * 1.35)

ax = axes[1]
d = valid.discount_rate.value_counts(normalize=True).sort_index()
ax.bar([f"{v:.1f}" for v in d.index], d.values * 100, color=BLUE, width=0.62)
for i, v in enumerate(d.values):
    ax.text(i, v * 100 + 0.8, f"{v*100:.1f}", ha="center", va="bottom", fontsize=6.5, color=DARK)
ax.set_xlabel("折扣率（1.0 = 原价）")
ax.set_ylabel("有效决策行占比（%）")
ax.set_title("（b）行为策略的折扣分布", loc="left")
ax.set_ylim(0, d.max() * 100 * 1.22)

fig.tight_layout(pad=0.6)
fig.savefig("perishable_pricing/figures/fig_calibration.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))

ax = axes[0]
samp = valid.sample(n=min(6000, len(valid)), random_state=7)
ax.scatter(np.log(samp.price), np.log1p(samp.demand_realized),
           s=3, alpha=0.18, color=BLUE, edgecolors="none")
b = val["elasticity_demand_realized"]
xr = np.linspace(np.log(valid.price.min()), np.log(valid.price.max()), 50)
y0 = np.log1p(valid.demand_realized).mean() - b * (np.log(valid.price).mean())
ax.plot(xr, y0 + b * xr, color=ORANGE, lw=1.4,
        label=f"OLS 斜率 = {b:.2f}")
ax.set_xlabel("ln(成交价)")
ax.set_ylabel("ln(1 + 潜在需求)")
ax.set_title("（a）价格–需求关系与弹性估计", loc="left")
ax.legend(frameon=False, loc="lower left")
ax.text(0.02, 0.96, f"设计真值 = −{val['design_elasticity_weighted']:.2f}",
        transform=ax.transAxes, fontsize=7, va="top", color=DARK)

ax = axes[1]
g = valid.groupby("slot_id").agg(disc=("discount_rate", "mean"),
                                 so=("stockout_flag", "mean")).reset_index()
ax.bar(g.slot_id, (1 - g.disc) * 100, color=BLUE, width=0.6, label="平均降价幅度")
ax.set_xlabel("决策时段")
ax.set_ylabel("平均降价幅度（%）", color=BLUE)
ax.set_xticks(g.slot_id)
ax.set_xticklabels(labels, rotation=35, ha="right")
ax.tick_params(axis="y", colors=BLUE)
ax.set_ylim(0, 23)

ax2 = ax.twinx()
ax2.plot(g.slot_id, g.so * 100, "o-", color=ORANGE, ms=3.2, lw=1.2, label="售罄率")
ax2.set_ylabel("售罄率（%）", color=ORANGE)
ax2.tick_params(axis="y", colors=ORANGE)
ax2.set_ylim(0, 25)
ax2.spines["top"].set_visible(False)

ax.set_title("（b）折扣深度与售罄率的时间结构", loc="left")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")

fig.tight_layout(pad=0.6)
fig.savefig("perishable_pricing/figures/fig_elasticity.png", bbox_inches="tight")
plt.close(fig)

print("saved figures")
print("elasticity (demand):", val["elasticity_demand_realized"], "design:", val["design_elasticity_weighted"])
print("slot discount:", [round(v, 3) for v in (1 - g.disc)])
print("stockout by slot:", [round(v, 3) for v in g.so])
