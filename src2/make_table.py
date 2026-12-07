import pandas as pd

d = pd.read_csv("perishable_pricing/experiments2/results_all.csv").sort_values(["family", "val_MAE"])
lines = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{全部配置的验证集与测试集 MAE}", r"\label{tab:all}",
         r"\footnotesize", r"\begin{tabular}{@{}llcc@{}}", r"\toprule",
         r"配置 & 参数 & 验证 MAE & 测试 MAE \\", r"\midrule"]
for _, r in d.iterrows():
    name = str(r["model"]).replace("_", r"\_")
    par = str(r["params"]).replace("_", r"\_").replace("%", r"\%")
    lines.append(f"{name} & {par} & {r['val_MAE']:.3f} & {r['test_MAE']:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("perishable_pricing/paper2/tab_all.tex", "w", encoding="utf-8").write("\n".join(lines))
print("rows", len(d))
