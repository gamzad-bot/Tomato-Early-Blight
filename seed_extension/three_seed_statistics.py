from pathlib import Path
import pandas as pd
import json

root = Path.home() / "Tomato_Research"

runs = {
    42: root / "full_replication_100epochs_cpu/outputs",
    43: root / "seed43/outputs",
    44: root / "seed44/outputs"
}

reference = pd.read_csv(
    runs[42] / "tables/dataset_manifest.csv"
)

rows = []

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Macro_F1"
]

for seed, folder in runs.items():

    if seed != 42:

        status = folder / "seed_complete.json"

        if not status.exists():
            raise RuntimeError(
                f"Seed {seed} has not completed training"
            )

        info = json.loads(status.read_text())

        assert info["completed"]
        assert info["seed"] == seed
        assert info["epochs"] == 100
        assert info["baseline_epochs"] == 10

    current = pd.read_csv(
        folder / "tables/dataset_manifest.csv"
    )

    pd.testing.assert_frame_equal(reference, current)

    df = pd.read_csv(
        folder / "tables/table08_09_metrics.csv"
    )

    df = df[df["Scope"] == "validation"].copy()

    assert len(df) == 5
    assert (df["N"] == 397).all()

    baseline = pd.read_csv(
        folder / "tables/table12_baseline.csv"
    )

    baseline = baseline[
        baseline["Model"] == "Baseline MobileNet"
    ].copy()

    assert len(baseline) == 1

    combined = pd.concat(
        [
            df[["Model"] + metrics],
            baseline[["Model"] + metrics]
        ],
        ignore_index=True
    )

    combined["Seed"] = seed

    rows.append(combined)

raw = pd.concat(rows, ignore_index=True)

assert len(raw) == 18
assert raw.groupby("Model")["Seed"].nunique().eq(3).all()

summary = raw.groupby("Model")[metrics].agg(
    ["mean", "std"]
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

formatted = pd.DataFrame()
formatted["Model"] = summary["Model"]

for metric in metrics:

    formatted[metric] = [
        f"{m:.3f} +/- {s:.3f}"
        for m, s in zip(
            summary[f"{metric}_mean"],
            summary[f"{metric}_std"]
        )
    ]

out = root / "three_seed_results"
out.mkdir(exist_ok=True)

raw.to_csv(
    out / "individual_seed_results.csv",
    index=False
)

summary.to_csv(
    out / "mean_standard_deviation.csv",
    index=False
)

formatted.to_csv(
    out / "journal_ready_results.csv",
    index=False
)

print("\nINDIVIDUAL RANDOM-SEED RESULTS\n")
print(raw.to_string(index=False))

print("\nFINAL MEAN AND STANDARD DEVIATION\n")
print(formatted.to_string(index=False))

print("\nRESULTS SAVED TO:", out)
