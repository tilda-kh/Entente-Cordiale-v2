# fairness check: which innocent ships end up in the top 5% of scores? (type, size, cable, flag state)
# logistic regression, with errors clustered by ship bc the same ships cross loads of times
# run: python scripts/07_who_gets_wrongly_flagged.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from helper_score_and_intervals import *

# first three digits of the MMSI give the flag state (ITU list)
FLAGS = {"Finland": [230], "Estonia": [276], "Russia": [273],
         "other Europe": [211, 218, 219, 220, 226, 231, 232, 235, *range(238, 242), 244, 245, 246, 247, 253, 255,
                          257, 258, 259, 261, 263, 265, 266, 275, 277],
         "open registry": [209, 210, 212, 215, 229, 236, 248, 249, 256, 304, 305, *range(308, 313), 314, 319, 341,
                           *range(351, 358), *range(370, 377), 518, 538, 577, 613, 620, 636]}

d = load()
d["flagged"] = (d.score >= d.score.quantile(0.95)).astype(int)
lookup = {code: name for name, codes in FLAGS.items() for code in codes}
d["flag"] = (d.mmsi // 1_000_000).map(lookup).fillna("other")
d = d[d.length_m > 0].assign(log_length=lambda x: np.log(x.length_m))

for column in ["cls", "flag"]:
    print((d.groupby(column).flagged.agg(crossings="size", percent_flagged="mean") * [1, 100]).round(1), "\n")

model = smf.logit("flagged ~ C(cls, Treatment('cargo')) + log_length + C(cable_id, Treatment('balticconnector_fi'))"
                  " + C(flag, Treatment('Finland'))", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.mmsi})
odds = np.exp(pd.concat([model.params, model.conf_int()], axis=1))
odds.columns = ["odds_ratio", "low", "high"]
odds["p"] = model.pvalues
odds.index = [i.split("(")[1].split(",")[0] + ": " + i.split("[T.")[1][:-1] if "[T." in i else i for i in odds.index]
odds = odds.drop("Intercept")
print(odds.round(3).to_string())
flag_terms = [i for i, name in enumerate(model.params.index) if name.startswith("C(flag")]
test = model.wald_test(np.eye(len(model.params))[flag_terms], scalar=True)
print(f"\nDoes flag state matter after adjusting for the rest? Wald chi2 = {test.statistic:.1f}, p = {test.pvalue:.4f}")

y = range(len(odds))
plt.errorbar(odds.odds_ratio, y, xerr=[odds.odds_ratio - odds.low, odds.high - odds.odds_ratio], fmt="o", color=BLUE)
plt.axvline(1, color=GREY, lw=1)
plt.xscale("log")
plt.yticks(y, odds.index)
plt.gca().invert_yaxis()
plt.xlabel("odds ratio of a top 5% score (vs cargo ship, Finnish flag, Balticconnector), 95% CI")
plt.savefig(f"{OUT}/07_who_gets_flagged.png", dpi=150, bbox_inches="tight")
