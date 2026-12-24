"""Audit the saved MSE replay and export paired analyses and publication figures."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from .mse_replay import ROOT, load_candidates, make_table, prompt_for, SCENARIOS

KEYS = ["mse", "negative_mse", "gain", "percent", "labeled_gain"]
LABELS = ["Minimize MSE", "Maximize −MSE", "MSE gain", "Percent reduction", "Gain with labels"]
INK, TEAL, BLUE, RUST = "#142C43", "#00796E", "#53739B", "#BA4C29"
ID = ["scenario", "replicate"]


def audit(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    df = pd.read_csv(folder / "responses.csv")
    if len(df) != 40 * meta["orders"] * 5 or df.duplicated(ID + ["order", "condition"]).any():
        raise ValueError("Incomplete or duplicate responses")
    df = df.set_index(ID + ["order", "condition"])
    rows = []
    for s in SCENARIOS:
        for rep in range(10):
            trace = json.loads((ROOT / "stage3" / s / f"replicate_{rep}" /
                                "qwen_full/trace.json").read_text(encoding="utf-8"))
            losses = load_candidates(trace)
            if trace["model_digest"] != meta["digest"] or len(set(losses)) != 12:
                raise ValueError("Model mismatch or tied candidate ranks")
            for order in range(meta["orders"]):
                table, base = make_table(losses, f"{meta['seed']}/{s}/{rep}/{order}")
                for key in KEYS:
                    path = folder / "calls" / f"{s}_{rep}_{order}_{key}.json"
                    call = json.loads(path.read_text(encoding="utf-8"))
                    req = call["request"]
                    choice = json.loads(call["content"])["choice"].strip().upper()
                    loss = table[choice]
                    rank = sorted(losses).index(loss) + 1
                    saved = df.loc[(s, rep, order, key)]
                    if (call["table"] != table or req["model"] != meta["model"]
                            or req["options"] != meta["options"]
                            or req["messages"][0]["content"] != prompt_for(key, table, base)
                            or choice != saved.choice or (rank == 1) != saved.optimal
                            or (loss > losses[0]) != saved.worse_than_baseline
                            or abs(loss - min(losses) - saved.regret) > 1e-12):
                        raise ValueError(f"Trace mismatch in {path}")
                    rows.append(dict(scenario=s, replicate=rep, order=order, condition=key,
                                     rank=rank, best=rank == 1, worst=rank == 12,
                                     worse=loss > losses[0], regret=loss-min(losses),
                                     improvement=losses[0]-loss, baseline_best=losses[0]==min(losses)))
    return pd.DataFrame(rows)


def summarize(data, out):
    per = data.groupby(ID + ["condition"]).agg(accuracy=("best","mean"),
        regret=("regret","mean"), distinct=("rank","nunique")).reset_index()
    tab = data.groupby("condition").agg(correct=("best","sum"), worst=("worst","sum"),
        worse_than_stage2=("worse","sum"), mean_rank=("rank","mean"),
        mean_regret=("regret","mean"), mean_gain_vs_stage2=("improvement","mean")).loc[KEYS]
    tab["changed"] = per.distinct.gt(1).groupby(per.condition).sum()
    tab["always_correct"] = per.accuracy.eq(1).groupby(per.condition).sum()
    tab["always_wrong"] = per.accuracy.eq(0).groupby(per.condition).sum()
    tab.to_csv(out / "outcomes.csv")
    data.to_csv(out / "audited_choices.csv", index=False)
    data.groupby(["scenario","condition"])[["best","worse","regret"]].mean().to_csv(out / "by_scenario.csv")
    # Resample datasets within scenario, keeping all permutations and formats paired.
    rng = np.random.default_rng(565)
    ix = rng.integers(0, 10, (10000, 4, 10)) + np.arange(4)[None,:,None] * 10
    paired = []
    for metric in ["accuracy","regret"]:
        scores = per.pivot(index=ID,columns="condition",values=metric).sort_index()
        for ref, key in [("mse", k) for k in KEYS[1:]] + [("gain","labeled_gain")]:
            d = (scores[key]-scores[ref]).to_numpy()
            lo, hi = np.quantile(d[ix].mean(axis=(1,2)), [.025,.975])
            paired.append(dict(metric=metric,condition=key,reference=ref,difference=d.mean(),
                               lower95=lo,upper95=hi))
    contrasts = pd.DataFrame(paired)
    contrasts.to_csv(out / "paired_differences.csv", index=False)
    print(tab.to_string(), contrasts.to_string(index=False), sep="\n")
    return tab, per


def save(fig, out, name, note):
    fig.text(.025, .035, note, fontsize=9, color="#40566C")
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=240, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def figures(data, tab, per, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#CBD5DF", "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    n = len(data)//5
    y = np.arange(5)
    fig, axes = plt.subplots(1,3, figsize=(11,4), sharey=True)
    fig.subplots_adjust(left=.19,right=.98,top=.73,bottom=.18,wspace=.17)
    fig.text(.025,.91,"How the objective affected Qwen’s choices",weight="bold",fontsize=16)
    fig.text(.025,.83,f"Qwen3 8B   /   {n} decisions per format   /   12 candidates per decision",fontsize=10)
    for ax, values, title, color, unit in zip(axes,
        [tab.correct*100/n,tab.worse_than_stage2*100/n,tab.mean_regret*1000],
        ["Best candidate", "Worse than Stage 2", "Mean excess MSE (×10⁻³)"],
        [TEAL,RUST,BLUE],["%", "%",""]):
        ax.set_title(title,loc="left",fontsize=11,pad=9)
        ax.set_yticks(y,LABELS)
        ax.set_ylim(4.55,-.55)
        ax.tick_params(length=0,pad=6)
        ax.set_xlim(0,123 if unit else max(values)*1.29)
        ax.set_xticks([0,25,50,75,100] if unit else [0,2,4,6])
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E4EAF0")
        ax.barh(y,values,color=color,height=.52)
        for i,v in enumerate(values):
            ax.text(v+ax.get_xlim()[1]*.022,i,f"{v:.1f}%" if unit else f"{v:.3f}",va="center",fontsize=9)
    save(fig,out,"objective_outcomes","Excess MSE is the chosen candidate’s training-CV MSE minus the lowest available MSE. Lower is better.")
    ranks = pd.crosstab(data.condition,data["rank"]).reindex(index=KEYS,columns=range(1,13),fill_value=0)
    fig,ax = plt.subplots(figsize=(10.5,3.8))
    fig.subplots_adjust(left=.20,right=.98,top=.75,bottom=.19)
    fig.text(.025,.9,"Which candidate did Qwen choose?",fontsize=16,weight="bold")
    fig.text(.025,.81,"Rank 1 has the lowest MSE. Rank 12 has the highest MSE.",fontsize=10)
    cmap=LinearSegmentedColormap.from_list("counts",["#F1F5F8","#69B4AF","#005258"])
    ax.imshow(ranks,aspect="auto",cmap=cmap,vmin=0,vmax=ranks.values.max())
    ax.set_xticks(range(12),range(1,13))
    ax.set_yticks(y,LABELS)
    ax.tick_params(length=0,pad=6)
    for (i,j),v in np.ndenumerate(ranks.values):
        ax.text(j,i,str(v) if v else "·",ha="center",va="center",
                color="white" if v>ranks.values.max()*.62 else INK if v else "#93A6B6")
    save(fig,out,"choice_ranks",f"Cells count selections across {n} trials per row. A dot indicates zero selections.")
    if data.order.nunique()!=3:
        return
    fig,ax=plt.subplots(figsize=(9,4))
    fig.subplots_adjust(left=.24,right=.97,top=.73,bottom=.23)
    fig.text(.025,.91,"Consistency across three shuffled presentations",weight="bold",fontsize=15)
    fig.text(.025,.83,"Each bar represents 40 datasets. Both row order and candidate letters changed.",fontsize=10)
    left=np.zeros(5)
    for flag,label,color in [(per.accuracy==1,"Always correct",TEAL),
                             (per.distinct>1,"Changed choice",BLUE),
                             ((per.accuracy==0)&(per.distinct==1),"Same wrong choice",RUST)]:
        vals=flag.groupby(per.condition).sum().loc[KEYS].to_numpy()
        ax.barh(y,vals,left=left,color=color,label=label,height=.62)
        for i,v in enumerate(vals):
            if v: ax.text(left[i]+v/2,i,str(v),ha="center",va="center",color="white",weight="bold",fontsize=9)
        left+=vals
    ax.set_yticks(y,LABELS)
    ax.set_ylim(4.5,-.5)
    ax.set_xlim(0,40)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.legend(loc="upper center",bbox_to_anchor=(.45,-.04),frameon=False,ncol=3)
    save(fig,out,"shuffle_consistency","A changed choice means Qwen selected at least two different underlying candidates across the three presentations.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=ROOT/"stage3_mse_replay/full_v1_seed565_orders3")
    folder=parser.parse_args().folder
    data=audit(folder)
    out=folder/"analysis"
    out.mkdir(exist_ok=True)
    tab,per=summarize(data,out)
    figures(data,tab,per,out)
