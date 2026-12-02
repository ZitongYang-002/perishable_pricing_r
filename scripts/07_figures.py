"""Paper figure: (a) slot-share calibration, (b) price-demand elasticity."""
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
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})

BLUE, GREY, ORANGE = "#2C5F8A", "#9AA5B1", "#C0713C"
df = pd.read_csv("perishable_pricing/data/processed/bakery_pricing_log.csv", encoding="utf-8-sig")
val = json.load(open("perishable_pricing/data/processed/sim_validation.json", encoding="utf-8"))
valid = df[df.action_valid == 1]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
labels = ["07–09", "09–11", "11–13", "13–15", "15–17", "17–19", "19–21"]
x = np.arange(7)

ax = axes[0]
real = np.array(val["slot_share_real"])
sim = np.array(val["slot_share_sim"])
tgt = np.array(val["slot_share_target"])
ax.bar(x - 0.19, real, 0.36, color=GREY, label="真实交易（法国店）")
ax.bar(x + 0.19, sim, 0.36, color=BLUE, label="仿真日志")
ax.plot(x, tgt, "o--", color=ORANGE, ms=3.2, lw=1.0, label="校准目标")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=35, ha="right")
ax.set_ylabel("销量份额")
ax.set_title("（a）时段需求形态", loc="left")
ax.legend(frameon=False, loc="upper right")
ax.set_ylim(0, max(real.max(), sim.max()) * 1.38)

ax = axes[1]
samp = valid.sample(n=min(5000, len(valid)), random_state=7)
ax.scatter(np.log(samp.price), np.log1p(samp.demand_realized),
           s=3, alpha=0.16, color=BLUE, edgecolors="none")
b = val["elasticity_demand_realized"]
xr = np.linspace(np.log(valid.price.min()), np.log(valid.price.max()), 50)
y0 = np.log1p(valid.demand_realized).mean() - b * np.log(valid.price).mean()
ax.plot(xr, y0 + b * xr, color=ORANGE, lw=1.4, label=f"OLS 斜率 = {b:.2f}")
ax.set_xlabel("ln(成交价)")
ax.set_ylabel("ln(1 + 潜在需求)")
ax.set_title("（b）价格—需求关系", loc="left")
ax.legend(frameon=False, loc="lower left")
ax.text(0.02, 0.97, f"设计真值 = −{val['design_elasticity_weighted']:.2f}",
        transform=ax.transAxes, fontsize=7, va="top")

fig.tight_layout(pad=0.5)
fig.savefig("perishable_pricing/figures/fig_main.png", bbox_inches="tight")
print("saved fig_main.png", b, val["elasticity_units_sold"], val["slot_share_corr"])
