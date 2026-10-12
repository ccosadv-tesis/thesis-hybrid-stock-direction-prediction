#!/usr/bin/env python3

from pathlib import Path
import contextlib
import hashlib
import io
import json
import runpy

import numpy as np
import pandas as pd


ROOT = Path.cwd()

SOURCE_SCRIPT = (
    ROOT
    / "src/scientific"
    / "run_aligned_configuration_sensitivity.py"
)

BASELINE_FILE = (
    ROOT
    / "artifacts/scientific/baseline_walk_forward"
    / "baseline_walk_forward_t1_predictions.csv"
)

OUT = (
    ROOT
    / "artifacts/scientific/results"
    / "exhaustive_formula_search/exhaustive_20260728_053912"
    / "34_aligned_semantic_financial_sensitivity_2026"
)

EXPECTED_BASELINE_SHA256 = (
    "09acaa1ca7c8023d17fc706856958165"
    "e69db8a542d49927a1c681d6675dd493"
)

FROZEN_CONFIG = "K20_A70"
EXPECTED_2026_ROWS = 1290


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(
        ((y_true == 1) & (y_pred == 1)).sum()
    )
    tn = int(
        ((y_true == 0) & (y_pred == 0)).sum()
    )
    fp = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )
    fn = int(
        ((y_true == 1) & (y_pred == 0)).sum()
    )

    accuracy = float(
        (tp + tn) / len(y_true)
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    ba = (
        (recall + specificity) / 2
        if np.isfinite(specificity)
        else np.nan
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(ba),
        "f1": float(f1),
    }


# ============================================================
# 1. VALIDACIONES
# ============================================================

if not SOURCE_SCRIPT.exists():
    raise FileNotFoundError(SOURCE_SCRIPT)

if not BASELINE_FILE.exists():
    raise FileNotFoundError(BASELINE_FILE)

if sha256_file(BASELINE_FILE) != EXPECTED_BASELINE_SHA256:
    raise RuntimeError(
        "El baseline canónico cambió."
    )


# ============================================================
# 2. REUTILIZAR EXACTAMENTE EL EXPERIMENTO ORIGINAL
#
# Se suprime su salida para no llenar la terminal.
# ============================================================

buffer = io.StringIO()

with contextlib.redirect_stdout(buffer):
    namespace = runpy.run_path(
        str(SOURCE_SCRIPT),
        run_name="__configuration_robustness_audit__",
    )


required_objects = [
    "daily_by_config",
    "configs",
]

for name in required_objects:
    if name not in namespace:
        raise RuntimeError(
            f"El script original no expuso {name}."
        )


daily_by_config = namespace["daily_by_config"]
configs = namespace["configs"]


# ============================================================
# 3. BASELINE 2026
# ============================================================

baseline = pd.read_csv(
    BASELINE_FILE,
    low_memory=False,
)

baseline["ticker"] = (
    baseline["ticker"]
    .astype(str)
    .str.upper()
    .str.strip()
)

baseline["reference_date"] = pd.to_datetime(
    baseline["reference_date"],
    errors="raise",
).dt.normalize()

baseline["y_true_direction"] = pd.to_numeric(
    baseline["y_true_direction"],
    errors="coerce",
)

baseline["y_pred_direction"] = pd.to_numeric(
    baseline["y_pred_direction"],
    errors="coerce",
)


base = baseline.loc[
    baseline["reference_date"].dt.year.eq(2026)
    & baseline["y_true_direction"].isin([0, 1])
    & baseline["y_pred_direction"].isin([0, 1]),
    [
        "ticker",
        "reference_date",
        "y_true_direction",
        "y_pred_direction",
    ],
].copy()


base.rename(
    columns={
        "reference_date": "date",
        "y_true_direction": "target",
        "y_pred_direction": "baseline_prediction",
    },
    inplace=True,
)

base["target"] = base["target"].astype(int)
base["baseline_prediction"] = (
    base["baseline_prediction"].astype(int)
)


if len(base) != EXPECTED_2026_ROWS:
    raise RuntimeError(
        f"Baseline 2026 inesperado: {len(base):,}"
    )

if base.duplicated(
    ["ticker", "date"]
).any():
    raise RuntimeError(
        "Baseline duplicado por empresa-fecha."
    )


baseline_full_metrics = metrics(
    base["target"],
    base["baseline_prediction"],
)


# ============================================================
# 4. EVALUAR LAS 15 CONFIGURACIONES
#
# IMPORTANTE:
# esto NO vuelve a seleccionar configuración.
# ============================================================

records = []

for cfg in configs:

    cid = cfg["config_id"]
    k = int(cfg["k"])
    alpha = float(cfg["alpha"])

    daily = daily_by_config[cid].copy()

    daily["date"] = pd.to_datetime(
        daily["date"],
        errors="raise",
    ).dt.normalize()

    daily2026 = daily.loc[
        daily["date"].dt.year.eq(2026)
    ].copy()

    daily2026["semantic_prediction"] = (
        pd.to_numeric(
            daily2026["semantic_prediction"],
            errors="raise",
        ).astype(int)
    )


    activated = base.merge(
        daily2026[
            [
                "ticker",
                "date",
                "semantic_prediction",
            ]
        ],
        on=["ticker", "date"],
        how="inner",
        validate="one_to_one",
    )


    baseline_active = metrics(
        activated["target"],
        activated["baseline_prediction"],
    )

    semantic_active = metrics(
        activated["target"],
        activated["semantic_prediction"],
    )


    overlay = base.merge(
        daily2026[
            [
                "ticker",
                "date",
                "semantic_prediction",
            ]
        ],
        on=["ticker", "date"],
        how="left",
        validate="one_to_one",
    )

    overlay["activated"] = (
        overlay["semantic_prediction"].notna()
    )

    overlay["overlay_prediction"] = np.where(
        overlay["activated"],
        overlay["semantic_prediction"],
        overlay["baseline_prediction"],
    ).astype(int)


    overlay_metrics = metrics(
        overlay["target"],
        overlay["overlay_prediction"],
    )


    changed = (
        activated["semantic_prediction"]
        != activated["baseline_prediction"]
    )

    improved = (
        changed
        & (
            activated["semantic_prediction"]
            == activated["target"]
        )
    )

    harmed = (
        changed
        & (
            activated["baseline_prediction"]
            == activated["target"]
        )
    )


    records.append(
        {
            "config_id":
                cid,

            "frozen_primary":
                cid == FROZEN_CONFIG,

            "k":
                k,

            "alpha_semantic":
                alpha,

            "alpha_financial":
                1.0 - alpha,

            "signals_2026":
                len(activated),

            "coverage_2026":
                len(activated) / len(base),

            "baseline_active_ba":
                baseline_active[
                    "balanced_accuracy"
                ],

            "semantic_active_ba":
                semantic_active[
                    "balanced_accuracy"
                ],

            "delta_active_ba":
                semantic_active[
                    "balanced_accuracy"
                ]
                - baseline_active[
                    "balanced_accuracy"
                ],

            "baseline_full_ba":
                baseline_full_metrics[
                    "balanced_accuracy"
                ],

            "overlay_ba":
                overlay_metrics[
                    "balanced_accuracy"
                ],

            "delta_overlay_ba":
                overlay_metrics[
                    "balanced_accuracy"
                ]
                - baseline_full_metrics[
                    "balanced_accuracy"
                ],

            "delta_overlay_accuracy":
                overlay_metrics[
                    "accuracy"
                ]
                - baseline_full_metrics[
                    "accuracy"
                ],

            "delta_overlay_f1":
                overlay_metrics[
                    "f1"
                ]
                - baseline_full_metrics[
                    "f1"
                ],

            "changed_baseline":
                int(changed.sum()),

            "improved":
                int(improved.sum()),

            "harmed":
                int(harmed.sum()),

            "net_correct":
                int(
                    improved.sum()
                    - harmed.sum()
                ),
        }
    )


results = pd.DataFrame(records)

if len(results) != 15:
    raise RuntimeError(
        f"Se esperaban 15 configuraciones; "
        f"se obtuvieron {len(results)}."
    )


# ============================================================
# 5. GUARDAR
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

results.sort_values(
    [
        "alpha_semantic",
        "k",
    ],
    inplace=True,
)

results.to_csv(
    OUT
    / "configuration_robustness_2026_t1.csv",
    index=False,
)


manifest = {
    "artifact":
        "configuration_robustness_audit_2026_t1",

    "purpose":
        (
            "post-hoc robustness audit only; "
            "not configuration reselection"
        ),

    "frozen_primary_configuration":
        FROZEN_CONFIG,

    "configuration_count":
        15,

    "2026_outcomes_used":
        True,

    "2026_used_to_change_primary_configuration":
        False,

    "reselection_performed":
        False,

    "baseline_sha256":
        EXPECTED_BASELINE_SHA256,
}


(
    OUT
    / "configuration_robustness_manifest_t1.json"
).write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
)


# ============================================================
# 6. SALIDA CORTA
# ============================================================

print("=" * 84)
print("ROBUSTEZ 2026 — 15 CONFIGURACIONES")
print("AUDITORÍA POST-HOC, NO RESELECCIÓN")
print("=" * 84)

display = results[
    [
        "config_id",
        "k",
        "alpha_semantic",
        "signals_2026",
        "delta_overlay_ba",
        "delta_overlay_accuracy",
        "delta_overlay_f1",
        "net_correct",
    ]
].copy()

display["ΔBA_pp"] = (
    display["delta_overlay_ba"] * 100
)

display["ΔAcc_pp"] = (
    display["delta_overlay_accuracy"] * 100
)

display["ΔF1_pp"] = (
    display["delta_overlay_f1"] * 100
)

display.drop(
    columns=[
        "delta_overlay_ba",
        "delta_overlay_accuracy",
        "delta_overlay_f1",
    ],
    inplace=True,
)

print(
    display.to_string(
        index=False,
        formatters={
            "alpha_semantic":
                lambda x: f"{x:.2f}",
            "ΔBA_pp":
                lambda x: f"{x:+.2f}",
            "ΔAcc_pp":
                lambda x: f"{x:+.2f}",
            "ΔF1_pp":
                lambda x: f"{x:+.2f}",
        },
    )
)

positive = int(
    (
        results["delta_overlay_ba"] > 0
    ).sum()
)

print("")
print(
    "Configuraciones con ΔBA positivo:",
    f"{positive} / {len(results)}",
)

print("")
print("SOLO PESO 70/30 — EFECTO DE K")

a70 = results.loc[
    np.isclose(
        results["alpha_semantic"],
        0.70,
    )
].sort_values("k")

for _, row in a70.iterrows():
    marker = (
        "  <-- CONGELADA"
        if row["config_id"] == FROZEN_CONFIG
        else ""
    )

    print(
        f"K={int(row['k']):2d}: "
        f"ΔBA={row['delta_overlay_ba']*100:+.2f} pp, "
        f"net={int(row['net_correct']):+d}"
        f"{marker}"
    )

print("")
print("CONTROLES")
print("K20_A70 sustituida: NO")
print("Reselección con 2026: NO")
print("Uso de resultados: auditoría de robustez")
print("")
print("OK: auditoría completada.")
