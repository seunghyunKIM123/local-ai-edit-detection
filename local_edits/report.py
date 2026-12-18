"""Render the five tables and two response figures from the same aggregate schema."""
from collections import Counter
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark import AREAS, GENERATORS, METHODS, NEGATIVES, TASKS, read_csv, sources, write_csv

PANELS = dict(zip(GENERATORS, ["SDXL", "FLUX Fill"]))
CONTROLS = ("blur_s2", "noise_s50", "jpeg_q75")


def response_figures(rate, out):
    labels = ["Retain", "Change", "Color", "Material", "Pattern", "Remove", "Blur", "Noise"]
    colors = ["#2479b3", "#e08327", "#508d43"]
    angles = np.arange(len(labels)) * 2 * np.pi / len(labels)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), subplot_kw={"projection": "polar"})
    for ax, (generator, title) in zip(axes, PANELS.items()):
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=7)
        ax.set_rlabel_position(28)
        ax.set_xticks(angles, labels, fontsize=8)
        ax.tick_params(axis="x", pad=5)
        ax.grid(alpha=0.35)
        ax.set_title(title, pad=22, fontsize=11)
        for j in (6, 7):
            ax.get_xticklabels()[j].set_color("#a44218")
        for method, color in zip(METHODS[:3], colors):
            values = [rate("Full", "all", method, generator, t) for t in TASKS]
            values += [rate("Full", "all", method, "none", t) for t in CONTROLS[:2]]
            ax.plot(np.r_[angles, angles[0]], values + values[:1], color=color,
                    lw=1.7, marker="o", markersize=3, label=method)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.025), fontsize=8)
    fig.subplots_adjust(wspace=0.45, bottom=0.18, top=0.83)
    fig.savefig(out / "response_radar.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    plt.style.use("default")
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True)
    for ax, (generator, title) in zip(axes, PANELS.items()):
        for method in METHODS[:3]:
            values = [mean(rate("Full", a, method, generator, t) for t in TASKS) for a in AREAS]
            ax.plot([a.title() for a in AREAS], values, marker="o", label=method)
        ax.set_title(title)
        ax.set_xlabel("Edited area size")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper left")
    fig.suptitle("Detectors' reaction by size of the edited area.")
    axes[0].set_ylabel("Images with increased AI score (%)")
    # Keep the paper layout stable across FreeType versions.
    fig.subplots_adjust(left=0.0553927951, bottom=0.121412037, right=0.98828125,
                        top=0.863888889, wspace=0.033828139)
    fig.savefig(out / "response_by_size.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)


def render(inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    manifest = sources()
    for name in ("development", "initial_evaluation", "new", "evaluation", "all"):
        source_counts = Counter(r.area_bin for r in manifest
                                if name in (r.split, "all") or (name == "evaluation" and r.split != "development"))
        counts.append({"split": name, **{a: source_counts[a] for a in AREAS}, "total": sum(source_counts.values())})
    write_csv(out / "table1_sources.csv", counts)
    increases = {}
    for row in read_csv(inputs / "score_increases.csv"):
        key = tuple(row[k] for k in ("cohort", "area", "method", "generator", "condition"))
        increases[key] = 100 * int(row["increased"]) / int(row["sources"])

    def rate(*key):
        return increases[key]

    levels = sorted(NEGATIVES[1:], key=lambda c: ("blur", "noise", "jpeg").index(c.split("_")[0]))
    rows = [{"control": c, **{m: f"{rate('Full', 'all', m, 'none', c):.1f}" for m in METHODS[:3]}}
            for c in levels]
    write_csv(out / "table2_controls.csv", rows)

    auc = {(r["method"], r["negative"]): r for r in read_csv(inputs / "auroc_intervals.csv")
           if r["cohort"] == "Evaluation" and r["area"] == "all" and r["generator"] == "all"}
    paired = {r["method"]: float(r["percent"]) for r in read_csv(inputs / "paired_diagnostics.csv")
              if r["cohort"] == "Evaluation" and r["generator"] == "Both" and r["measure"] == "AI above blur_s2"}
    table = []
    print("3,510 evaluation photographs | paired score increases (%) and mean AUROC")
    print(f"{'Detector':<20} {'SDXL':>6} {'FLUX':>6} {'Blur':>6} {'AI>blur':>8} {'AUROC':>6}")
    for method in METHODS:
        row = {"method": method}
        for gen in GENERATORS:
            value = mean(rate("Evaluation", "all", method, gen, t) for t in TASKS)
            row[gen + "_pct"] = f"{value:.1f}"
        for c in CONTROLS:
            row[c + "_pct"] = f"{rate('Evaluation', 'all', method, 'none', c):.1f}"
        row["ai_above_blur_pct"] = f"{paired[method]:.2f}"
        for neg in ("reference", *CONTROLS, "macro_all12"):
            row["auc_" + neg] = format(float(auc[method, neg]["auroc"]), ".3f")
        for key in ("ci_low", "ci_high"):
            value = auc[method, "macro_all12"][key]
            row[key] = format(float(value), ".3f") if value else ""
        table.append(row)
        print(f"{method:<20} {row['sdxl_pct']:>6} {row['flux_fill_pct']:>6} {row['blur_s2_pct']:>6}"
              f" {row['ai_above_blur_pct']:>8} {row['auc_macro_all12']:>6}")
    write_csv(out / "table3_comparison.csv", table)

    pools = {(r["autoencoder"], r["aggregation"], r["metric"]): float(r["value"])
             for r in read_csv(inputs / "pooling_ablation.csv")}
    rows = []
    for ae in PANELS.values():
        for rule in ("mean", "maximum"):
            fraction = pools[ae, rule, "AI above blur fraction"]
            row = {"VAE": ae, "pooling": rule, "ai_above_blur_pct": f"{100*fraction:.2f}"}
            for neg in ("reference", "blur", "mean"):
                row[neg + "_auroc"] = format(pools[ae, rule, neg + " AUROC"], ".3f")
            rows.append(row)
    write_csv(out / "table4_pooling.csv", rows)
    coverage = {(r["area"], r["comparison"]): float(r["percent"])
                for r in read_csv(inputs / "window_coverage.csv")}
    fields = ("Reference", "Blur", "SDXL", "FLUX Fill", "Most overlap possible")
    rows = [{"area": a, **{c: f"{coverage[a,c]:.1f}" for c in fields}} for a in (*AREAS, "all")]
    write_csv(out / "table5_coverage.csv", rows)
    response_figures(rate, out)
    print(f"Tables and figures written to {out}.")
