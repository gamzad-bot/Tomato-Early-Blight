from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path.home() / "Tomato_Research"
out = root / "three_seed_results"

raw = pd.read_csv(out / "individual_seed_results.csv")
summary = pd.read_csv(out / "mean_standard_deviation.csv")

graphs = out / "graphs"
graphs.mkdir(exist_ok=True)

metrics = ["Accuracy", "Precision", "Recall", "F1", "Macro_F1"]

for metric in metrics:

    pivot = raw.pivot(
        index="Model",
        columns="Seed",
        values=metric
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75
    )

    ax.set_ylabel(metric + " (%)")
    ax.set_xlabel("Model")
    ax.set_title(metric + " Across Three Random Seeds")
    ax.legend(title="Random Seed")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(
        graphs / f"{metric}_three_seeds.png",
        dpi=300
    )
    plt.close()

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        summary["Model"],
        summary[f"{metric}_mean"],
        yerr=summary[f"{metric}_std"],
        capsize=5
    )

    ax.set_ylabel(metric + " (%)")
    ax.set_title(metric + " — Mean and Standard Deviation")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(
        graphs / f"{metric}_mean_sd.png",
        dpi=300
    )
    plt.close()

print("ALL THREE-SEED STATISTICAL GRAPHS GENERATED")
print("Graph directory:", graphs)
