from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CALIBRATION_RUN_ID = "calibration_20260727_231117"

CALIBRATION_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results"
    / "calibration"
    / CALIBRATION_RUN_ID
)

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

ANNOTATION_DIRECTORY = (
    CALIBRATION_DIRECTORY
    / "01_annotation"
    / "reproducible_annotation_t1"
)

ANNOTATED_FILE = (
    ANNOTATION_DIRECTORY
    / (
        "episode_motif_calibration_annotation_t1_"
        "annotated_by_code.csv"
    )
)

ANNOTATION_MANIFEST_FILE = (
    ANNOTATION_DIRECTORY
    / (
        "episode_motif_calibration_annotation_t1_"
        "annotation_manifest.json"
    )
)

ANALYSIS_KEY_FILE = (
    CALIBRATION_DIRECTORY
    / "02_analysis"
    / "episode_motif_calibration_analysis_key_t1.csv.gz"
)

PARAMETER_DIRECTORY = (
    CALIBRATION_DIRECTORY
    / "03_parameter_selection"
    / "reproducible_parameter_selection_t1"
)

SELECTED_PARAMETERS_FILE = (
    PARAMETER_DIRECTORY
    / "selected_semantic_parameters_t1.json"
)

PARAMETER_MANIFEST_FILE = (
    PARAMETER_DIRECTORY
    / "semantic_parameter_selection_manifest_t1.json"
)

OUTPUT_PARENT = (
    CALIBRATION_DIRECTORY
    / "04_parameter_stability"
)

FINAL_DIRECTORY = (
    OUTPUT_PARENT
    / "reproducible_stability_audit_t1"
)

STAGING_DIRECTORY = (
    OUTPUT_PARENT
    / ".staging_reproducible_stability_audit_t1"
)

GLOBAL_PER_TICKER_NAME = (
    "global_and_per_ticker_metrics_t1.csv"
)

LOTO_EPISODE_NAME = (
    "leave_one_ticker_out_episode_t1.csv"
)

LOTO_MOTIF_NAME = (
    "leave_one_ticker_out_motif_t1.csv"
)

EPISODE_SENSITIVITY_NAME = (
    "local_sensitivity_episode_t1.csv"
)

MOTIF_SENSITIVITY_NAME = (
    "local_sensitivity_motif_t1.csv"
)

SUMMARY_NAME = (
    "semantic_parameter_stability_summary_t1.json"
)

REPORT_NAME = (
    "semantic_parameter_stability_report_t1.txt"
)

MANIFEST_NAME = (
    "semantic_parameter_stability_manifest_t1.json"
)

EXPECTED_ROWS = 200

EXPECTED_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AVGO",
    "TSLA",
    "AMD",
    "NFLX",
]

EPISODE_THRESHOLD_GRID = [
    value / 100
    for value in range(50, 100)
]

EPISODE_GAP_GRID = [
    0,
    1,
    2,
    3,
    5,
    10,
]

MOTIF_THRESHOLD_GRID = [
    value / 100
    for value in range(40, 100)
]

EPISODE_REQUIRED_PRECISION = 0.95
MOTIF_REQUIRED_PRECISION = 0.90


def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


def utc_iso() -> str:
    return utc_now().isoformat()


def relative(
    path: Path,
) -> str:
    return str(
        path.relative_to(ROOT)
    )


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json_write(
    path: Path,
    payload: dict,
) -> None:
    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def atomic_csv_write(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    temporary = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    temporary.replace(path)


def safe_float(
    value: object,
) -> float | None:
    number = float(value)

    if not math.isfinite(number):
        return None

    return number


def validate_required_files() -> None:
    required = [
        CONFIG_FILE,
        ANNOTATED_FILE,
        ANNOTATION_MANIFEST_FILE,
        ANALYSIS_KEY_FILE,
        SELECTED_PARAMETERS_FILE,
        PARAMETER_MANIFEST_FILE,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Faltan archivos requeridos:\n"
            + "\n".join(missing)
        )


def validate_hash_from_manifest(
    *,
    path: Path,
    expected_hash: str,
    description: str,
) -> None:
    actual_hash = sha256_file(
        path
    )

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"El hash de {description} no coincide. "
            f"Esperado={expected_hash}; "
            f"encontrado={actual_hash}."
        )


def load_and_validate_inputs() -> tuple[
    dict,
    dict,
    dict,
    pd.DataFrame,
]:
    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    annotation_manifest = json.loads(
        ANNOTATION_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    parameter_manifest = json.loads(
        PARAMETER_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    selected_parameters = json.loads(
        SELECTED_PARAMETERS_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        annotation_manifest[
            "status"
        ]
        != "validated"
    ):
        raise RuntimeError(
            "La anotación reproducible no "
            "está validada."
        )

    if (
        parameter_manifest[
            "status"
        ]
        != "validated_and_frozen"
    ):
        raise RuntimeError(
            "La selección de parámetros no "
            "está validada y congelada."
        )

    if (
        selected_parameters[
            "status"
        ]
        != "selected_and_frozen"
    ):
        raise RuntimeError(
            "El archivo de parámetros no "
            "está congelado."
        )

    if (
        selected_parameters[
            "calibration_run_id"
        ]
        != CALIBRATION_RUN_ID
    ):
        raise RuntimeError(
            "El calibration_run_id de los "
            "parámetros no coincide."
        )

    expected_annotated_hash = (
        annotation_manifest[
            "outputs"
        ][
            "annotated_file"
        ][
            "sha256"
        ]
    )

    validate_hash_from_manifest(
        path=ANNOTATED_FILE,
        expected_hash=expected_annotated_hash,
        description="archivo anotado",
    )

    expected_key_hash = (
        parameter_manifest[
            "sources"
        ][
            "analysis_key"
        ][
            "sha256"
        ]
    )

    validate_hash_from_manifest(
        path=ANALYSIS_KEY_FILE,
        expected_hash=expected_key_hash,
        description="clave de análisis",
    )

    expected_selected_hash = (
        parameter_manifest[
            "outputs"
        ][
            "selected_parameters"
        ][
            "sha256"
        ]
    )

    validate_hash_from_manifest(
        path=SELECTED_PARAMETERS_FILE,
        expected_hash=expected_selected_hash,
        description="parámetros seleccionados",
    )

    annotation = pd.read_csv(
        ANNOTATED_FILE,
        dtype="string",
        keep_default_na=False,
    )

    analysis_key = pd.read_csv(
        ANALYSIS_KEY_FILE,
        low_memory=False,
    )

    if len(annotation) != EXPECTED_ROWS:
        raise RuntimeError(
            "El archivo anotado no contiene "
            f"{EXPECTED_ROWS} filas."
        )

    if len(analysis_key) != EXPECTED_ROWS:
        raise RuntimeError(
            "La clave no contiene "
            f"{EXPECTED_ROWS} filas."
        )

    required_key_columns = [
        "pair_id",
        "ticker",
        "cosine_similarity",
        "session_gap",
        "calibration_stratum",
        "stratum_population",
        "stratum_sample_count",
        "sampling_weight",
    ]

    missing_key_columns = sorted(
        set(required_key_columns)
        - set(analysis_key.columns)
    )

    if missing_key_columns:
        raise RuntimeError(
            "Faltan columnas en la clave:\n"
            + "\n".join(
                missing_key_columns
            )
        )

    merged = annotation.merge(
        analysis_key[
            required_key_columns
        ],
        on=[
            "pair_id",
            "ticker",
        ],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_ROWS:
        raise RuntimeError(
            "La unión no conservó los "
            "200 pares."
        )

    for column in [
        "cosine_similarity",
        "session_gap",
        "sampling_weight",
    ]:
        merged[column] = pd.to_numeric(
            merged[column],
            errors="coerce",
        )

        if merged[column].isna().any():
            raise RuntimeError(
                f"Hay valores inválidos en "
                f"{column}."
            )

    if (
        merged[
            "sampling_weight"
        ]
        .le(0)
        .any()
    ):
        raise RuntimeError(
            "Hay pesos no positivos."
        )

    if (
        merged[
            "session_gap"
        ]
        .lt(0)
        .any()
    ):
        raise RuntimeError(
            "Hay gaps negativos."
        )

    if (
        merged[
            "session_gap"
        ]
        .mod(1)
        .ne(0)
        .any()
    ):
        raise RuntimeError(
            "Hay gaps no enteros."
        )

    merged[
        "session_gap"
    ] = merged[
        "session_gap"
    ].astype(
        np.int64
    )

    observed_tickers = sorted(
        merged[
            "ticker"
        ]
        .unique()
        .tolist()
    )

    if observed_tickers != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo de tickers inesperado: "
            f"{observed_tickers}"
        )

    semantic_config = config[
        "semantic_calibration"
    ]

    selected_episode = (
        selected_parameters[
            "episode"
        ]
    )

    selected_motif = (
        selected_parameters[
            "motif"
        ]
    )

    consistency_checks = {
        "episode_threshold":
            math.isclose(
                float(
                    semantic_config[
                        "episode_similarity_threshold"
                    ]
                ),
                float(
                    selected_episode[
                        "similarity_threshold"
                    ]
                ),
                abs_tol=1e-12,
            ),

        "episode_gap":
            int(
                semantic_config[
                    "episode_maximum_session_gap"
                ]
            )
            == int(
                selected_episode[
                    "maximum_session_gap"
                ]
            ),

        "motif_threshold":
            math.isclose(
                float(
                    semantic_config[
                        "motif_similarity_threshold"
                    ]
                ),
                float(
                    selected_motif[
                        "similarity_threshold"
                    ]
                ),
                abs_tol=1e-12,
            ),

        "financial_unused":
            selected_parameters[
                "methodological_controls"
            ][
                "financial_data_read"
            ]
            is False,

        "baseline_unused":
            selected_parameters[
                "methodological_controls"
            ][
                "baseline_read"
            ]
            is False,
    }

    failed = [
        name
        for name, passed
        in consistency_checks.items()
        if not passed
    ]

    if failed:
        raise RuntimeError(
            "Fallaron controles de consistencia: "
            f"{failed}"
        )

    return (
        config,
        parameter_manifest,
        selected_parameters,
        merged,
    )


def calculate_metrics(
    frame: pd.DataFrame,
    *,
    actual_column: str,
    predicted_column: str,
) -> dict[str, object]:
    if frame.empty:
        return {
            "eligible_pairs": 0,
            "positive_pairs": 0,
            "negative_pairs": 0,
            "predicted_positive_pairs": 0,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
            "true_negative": 0,
            "weighted_precision": None,
            "weighted_recall": None,
            "weighted_specificity": None,
            "weighted_accuracy": None,
            "weighted_balanced_accuracy": None,
            "weighted_f0_5": None,
        }

    actual = frame[
        actual_column
    ].to_numpy(
        dtype=np.int8
    )

    predicted = frame[
        predicted_column
    ].to_numpy(
        dtype=np.int8
    )

    weights = frame[
        "sampling_weight"
    ].to_numpy(
        dtype=float
    )

    tp_mask = (
        (actual == 1)
        & (predicted == 1)
    )

    fp_mask = (
        (actual == 0)
        & (predicted == 1)
    )

    fn_mask = (
        (actual == 1)
        & (predicted == 0)
    )

    tn_mask = (
        (actual == 0)
        & (predicted == 0)
    )

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    tn = int(tn_mask.sum())

    wtp = float(
        weights[tp_mask].sum()
    )

    wfp = float(
        weights[fp_mask].sum()
    )

    wfn = float(
        weights[fn_mask].sum()
    )

    wtn = float(
        weights[tn_mask].sum()
    )

    predicted_positive_weight = (
        wtp + wfp
    )

    actual_positive_weight = (
        wtp + wfn
    )

    actual_negative_weight = (
        wtn + wfp
    )

    total_weight = float(
        weights.sum()
    )

    precision = (
        wtp
        / predicted_positive_weight
        if predicted_positive_weight > 0
        else float("nan")
    )

    recall = (
        wtp
        / actual_positive_weight
        if actual_positive_weight > 0
        else float("nan")
    )

    specificity = (
        wtn
        / actual_negative_weight
        if actual_negative_weight > 0
        else float("nan")
    )

    accuracy = (
        (wtp + wtn)
        / total_weight
        if total_weight > 0
        else float("nan")
    )

    balanced_accuracy = (
        (recall + specificity) / 2
        if (
            math.isfinite(recall)
            and math.isfinite(
                specificity
            )
        )
        else float("nan")
    )

    f0_5 = (
        1.25
        * precision
        * recall
        / (
            0.25
            * precision
            + recall
        )
        if (
            math.isfinite(precision)
            and math.isfinite(recall)
            and (
                0.25
                * precision
                + recall
            ) > 0
        )
        else 0.0
    )

    return {
        "eligible_pairs":
            int(len(frame)),

        "positive_pairs":
            int(actual.sum()),

        "negative_pairs":
            int(
                len(actual)
                - actual.sum()
            ),

        "predicted_positive_pairs":
            int(predicted.sum()),

        "true_positive":
            tp,

        "false_positive":
            fp,

        "false_negative":
            fn,

        "true_negative":
            tn,

        "weighted_precision":
            safe_float(
                precision
            ),

        "weighted_recall":
            safe_float(
                recall
            ),

        "weighted_specificity":
            safe_float(
                specificity
            ),

        "weighted_accuracy":
            safe_float(
                accuracy
            ),

        "weighted_balanced_accuracy":
            safe_float(
                balanced_accuracy
            ),

        "weighted_f0_5":
            safe_float(
                f0_5
            ),
    }


def prepare_episode_frame(
    merged: pd.DataFrame,
) -> pd.DataFrame:
    frame = merged[
        merged[
            "episode_label"
        ]
        != "UNCERTAIN"
    ].copy()

    frame[
        "_actual"
    ] = (
        frame[
            "episode_label"
        ]
        == "SAME_EPISODE"
    ).astype(
        np.int8
    )

    return frame


def prepare_motif_frame(
    merged: pd.DataFrame,
) -> pd.DataFrame:
    frame = merged[
        (
            merged[
                "episode_label"
            ]
            == "DIFFERENT_EPISODE"
        )
        & (
            merged[
                "motif_label"
            ]
            != "UNCERTAIN"
        )
    ].copy()

    frame[
        "_actual"
    ] = (
        frame[
            "motif_label"
        ]
        == "SAME_MOTIF"
    ).astype(
        np.int8
    )

    return frame


def evaluate_episode(
    frame: pd.DataFrame,
    *,
    threshold: float,
    maximum_gap: int,
) -> dict[str, object]:
    working = frame.copy()

    working[
        "_predicted"
    ] = (
        (
            working[
                "cosine_similarity"
            ]
            >= threshold
        )
        & (
            working[
                "session_gap"
            ]
            <= maximum_gap
        )
    ).astype(
        np.int8
    )

    return calculate_metrics(
        working,
        actual_column="_actual",
        predicted_column="_predicted",
    )


def evaluate_motif(
    frame: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, object]:
    working = frame.copy()

    working[
        "_predicted"
    ] = (
        working[
            "cosine_similarity"
        ]
        >= threshold
    ).astype(
        np.int8
    )

    return calculate_metrics(
        working,
        actual_column="_actual",
        predicted_column="_predicted",
    )


def build_episode_grid(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for threshold in (
        EPISODE_THRESHOLD_GRID
    ):
        for gap in EPISODE_GAP_GRID:
            metrics = evaluate_episode(
                frame,
                threshold=threshold,
                maximum_gap=gap,
            )

            records.append(
                {
                    "similarity_threshold":
                        round(
                            threshold,
                            2,
                        ),

                    "maximum_session_gap":
                        gap,

                    **metrics,
                }
            )

    return pd.DataFrame(
        records
    )


def build_motif_grid(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for threshold in (
        MOTIF_THRESHOLD_GRID
    ):
        metrics = evaluate_motif(
            frame,
            threshold=threshold,
        )

        records.append(
            {
                "similarity_threshold":
                    round(
                        threshold,
                        2,
                    ),

                **metrics,
            }
        )

    return pd.DataFrame(
        records
    )


def select_episode_parameters(
    grid: pd.DataFrame,
) -> tuple[
    pd.Series,
    str,
]:
    feasible = grid[
        grid[
            "weighted_precision"
        ]
        .notna()
        & (
            grid[
                "weighted_precision"
            ]
            >= EPISODE_REQUIRED_PRECISION
        )
    ].copy()

    if not feasible.empty:
        selected = (
            feasible
            .sort_values(
                [
                    "weighted_recall",
                    "maximum_session_gap",
                    "similarity_threshold",
                ],
                ascending=[
                    False,
                    True,
                    False,
                ],
                kind="mergesort",
            )
            .iloc[0]
        )

        mode = (
            "primary_precision_constrained"
        )

    else:
        selected = (
            grid
            .sort_values(
                [
                    "weighted_f0_5",
                    "weighted_precision",
                    "weighted_recall",
                    "maximum_session_gap",
                    "similarity_threshold",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    True,
                    False,
                ],
                kind="mergesort",
            )
            .iloc[0]
        )

        mode = (
            "fallback_weighted_f0_5"
        )

    return selected, mode


def select_motif_parameter(
    grid: pd.DataFrame,
) -> tuple[
    pd.Series,
    str,
]:
    feasible = grid[
        grid[
            "weighted_precision"
        ]
        .notna()
        & (
            grid[
                "weighted_precision"
            ]
            >= MOTIF_REQUIRED_PRECISION
        )
    ].copy()

    if not feasible.empty:
        selected = (
            feasible
            .sort_values(
                [
                    "weighted_recall",
                    "similarity_threshold",
                ],
                ascending=[
                    False,
                    False,
                ],
                kind="mergesort",
            )
            .iloc[0]
        )

        mode = (
            "primary_precision_constrained"
        )

    else:
        selected = (
            grid
            .sort_values(
                [
                    "weighted_f0_5",
                    "weighted_precision",
                    "weighted_recall",
                    "similarity_threshold",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    False,
                ],
                kind="mergesort",
            )
            .iloc[0]
        )

        mode = (
            "fallback_weighted_f0_5"
        )

    return selected, mode


def build_global_and_per_ticker(
    episode_frame: pd.DataFrame,
    motif_frame: pd.DataFrame,
    *,
    episode_threshold: float,
    episode_gap: int,
    motif_threshold: float,
) -> pd.DataFrame:
    records = []

    scopes = [
        ("GLOBAL", None),
    ] + [
        (ticker, ticker)
        for ticker in EXPECTED_TICKERS
    ]

    for scope_name, ticker in scopes:
        if ticker is None:
            episode_subset = (
                episode_frame.copy()
            )

            motif_subset = (
                motif_frame.copy()
            )

        else:
            episode_subset = (
                episode_frame[
                    episode_frame[
                        "ticker"
                    ] == ticker
                ].copy()
            )

            motif_subset = (
                motif_frame[
                    motif_frame[
                        "ticker"
                    ] == ticker
                ].copy()
            )

        episode_metrics = (
            evaluate_episode(
                episode_subset,
                threshold=
                    episode_threshold,
                maximum_gap=
                    episode_gap,
            )
        )

        records.append(
            {
                "scope":
                    scope_name,

                "task":
                    "episode",

                "similarity_threshold":
                    episode_threshold,

                "maximum_session_gap":
                    episode_gap,

                **episode_metrics,
            }
        )

        motif_metrics = evaluate_motif(
            motif_subset,
            threshold=
                motif_threshold,
        )

        records.append(
            {
                "scope":
                    scope_name,

                "task":
                    "motif",

                "similarity_threshold":
                    motif_threshold,

                "maximum_session_gap":
                    pd.NA,

                **motif_metrics,
            }
        )

    return pd.DataFrame(
        records
    )


def build_leave_one_ticker_out_episode(
    episode_frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for held_out_ticker in (
        EXPECTED_TICKERS
    ):
        training = episode_frame[
            episode_frame[
                "ticker"
            ]
            != held_out_ticker
        ].copy()

        held_out = episode_frame[
            episode_frame[
                "ticker"
            ]
            == held_out_ticker
        ].copy()

        grid = build_episode_grid(
            training
        )

        selected, mode = (
            select_episode_parameters(
                grid
            )
        )

        threshold = float(
            selected[
                "similarity_threshold"
            ]
        )

        gap = int(
            selected[
                "maximum_session_gap"
            ]
        )

        training_metrics = (
            evaluate_episode(
                training,
                threshold=threshold,
                maximum_gap=gap,
            )
        )

        held_out_metrics = (
            evaluate_episode(
                held_out,
                threshold=threshold,
                maximum_gap=gap,
            )
        )

        record = {
            "held_out_ticker":
                held_out_ticker,

            "selected_similarity_threshold":
                threshold,

            "selected_maximum_session_gap":
                gap,

            "selection_mode":
                mode,
        }

        for key, value in (
            training_metrics.items()
        ):
            record[
                "training_" + key
            ] = value

        for key, value in (
            held_out_metrics.items()
        ):
            record[
                "held_out_" + key
            ] = value

        records.append(record)

    return pd.DataFrame(
        records
    )


def build_leave_one_ticker_out_motif(
    motif_frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for held_out_ticker in (
        EXPECTED_TICKERS
    ):
        training = motif_frame[
            motif_frame[
                "ticker"
            ]
            != held_out_ticker
        ].copy()

        held_out = motif_frame[
            motif_frame[
                "ticker"
            ]
            == held_out_ticker
        ].copy()

        if (
            training[
                "_actual"
            ].nunique()
            != 2
        ):
            raise RuntimeError(
                "El entrenamiento leave-one-out "
                f"de motivos para {held_out_ticker} "
                "no contiene ambas clases."
            )

        grid = build_motif_grid(
            training
        )

        selected, mode = (
            select_motif_parameter(
                grid
            )
        )

        threshold = float(
            selected[
                "similarity_threshold"
            ]
        )

        training_metrics = (
            evaluate_motif(
                training,
                threshold=threshold,
            )
        )

        held_out_metrics = (
            evaluate_motif(
                held_out,
                threshold=threshold,
            )
        )

        record = {
            "held_out_ticker":
                held_out_ticker,

            "selected_similarity_threshold":
                threshold,

            "selection_mode":
                mode,
        }

        for key, value in (
            training_metrics.items()
        ):
            record[
                "training_" + key
            ] = value

        for key, value in (
            held_out_metrics.items()
        ):
            record[
                "held_out_" + key
            ] = value

        records.append(record)

    return pd.DataFrame(
        records
    )


def build_local_episode_sensitivity(
    episode_frame: pd.DataFrame,
    *,
    selected_threshold: float,
    selected_gap: int,
) -> pd.DataFrame:
    records = []

    threshold_values = [
        threshold
        for threshold in (
            EPISODE_THRESHOLD_GRID
        )
        if abs(
            threshold
            - selected_threshold
        ) <= 0.05 + 1e-12
    ]

    gap_values = sorted(
        set(
            [
                selected_gap,
                max(
                    0,
                    selected_gap - 1,
                ),
                selected_gap + 1,
            ]
        )
        & set(
            EPISODE_GAP_GRID
        )
    )

    for threshold in threshold_values:
        for gap in gap_values:
            metrics = evaluate_episode(
                episode_frame,
                threshold=threshold,
                maximum_gap=gap,
            )

            records.append(
                {
                    "similarity_threshold":
                        round(
                            threshold,
                            2,
                        ),

                    "maximum_session_gap":
                        gap,

                    "is_selected_configuration":
                        (
                            math.isclose(
                                threshold,
                                selected_threshold,
                                abs_tol=1e-12,
                            )
                            and gap
                            == selected_gap
                        ),

                    **metrics,
                }
            )

    return (
        pd.DataFrame(records)
        .sort_values(
            [
                "maximum_session_gap",
                "similarity_threshold",
            ]
        )
        .reset_index(drop=True)
    )


def build_local_motif_sensitivity(
    motif_frame: pd.DataFrame,
    *,
    selected_threshold: float,
) -> pd.DataFrame:
    records = []

    threshold_values = [
        threshold
        for threshold in (
            MOTIF_THRESHOLD_GRID
        )
        if abs(
            threshold
            - selected_threshold
        ) <= 0.08 + 1e-12
    ]

    for threshold in threshold_values:
        metrics = evaluate_motif(
            motif_frame,
            threshold=threshold,
        )

        records.append(
            {
                "similarity_threshold":
                    round(
                        threshold,
                        2,
                    ),

                "is_selected_configuration":
                    math.isclose(
                        threshold,
                        selected_threshold,
                        abs_tol=1e-12,
                    ),

                **metrics,
            }
        )

    return pd.DataFrame(records)


def count_values(
    values: list[object],
) -> dict[str, int]:
    counter = Counter(
        str(value)
        for value in values
    )

    return dict(
        sorted(
            counter.items()
        )
    )


def finite_summary(
    series: pd.Series,
) -> dict[str, float | int | None]:
    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    values = values[
        np.isfinite(values)
    ]

    if values.empty:
        return {
            "valid_folds": 0,
            "minimum": None,
            "median": None,
            "mean": None,
            "maximum": None,
        }

    return {
        "valid_folds":
            int(len(values)),

        "minimum":
            float(values.min()),

        "median":
            float(values.median()),

        "mean":
            float(values.mean()),

        "maximum":
            float(values.max()),
    }


def main() -> None:
    started_at = utc_now()

    validate_required_files()

    if FINAL_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe la auditoría final:\n"
            f"{relative(FINAL_DIRECTORY)}\n"
            "No se sobrescribió."
        )

    if STAGING_DIRECTORY.exists():
        backup_staging = (
            STAGING_DIRECTORY.with_name(
                STAGING_DIRECTORY.name
                + ".backup_"
                + utc_now().strftime(
                    "%Y%m%d_%H%M%S"
                )
            )
        )

        STAGING_DIRECTORY.rename(
            backup_staging
        )

        print(
            "Staging previo respaldado:",
            relative(
                backup_staging
            ),
        )

    STAGING_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    (
        config,
        parameter_manifest,
        selected_parameters,
        merged,
    ) = load_and_validate_inputs()

    selected_episode = (
        selected_parameters[
            "episode"
        ]
    )

    selected_motif = (
        selected_parameters[
            "motif"
        ]
    )

    episode_threshold = float(
        selected_episode[
            "similarity_threshold"
        ]
    )

    episode_gap = int(
        selected_episode[
            "maximum_session_gap"
        ]
    )

    motif_threshold = float(
        selected_motif[
            "similarity_threshold"
        ]
    )

    episode_frame = (
        prepare_episode_frame(
            merged
        )
    )

    motif_frame = (
        prepare_motif_frame(
            merged
        )
    )

    print(
        "=== AUDITORÍA DE ESTABILIDAD "
        "DE PARÁMETROS SEMÁNTICOS T+1 ==="
    )

    print(
        "Umbral congelado de episodio:",
        episode_threshold,
    )

    print(
        "Gap congelado de episodio:",
        episode_gap,
    )

    print(
        "Umbral congelado de motivo:",
        motif_threshold,
    )

    print(
        "Pares de episodio:",
        len(episode_frame),
    )

    print(
        "Pares de motivo:",
        len(motif_frame),
    )

    print(
        "Calculando métricas globales "
        "y por ticker..."
    )

    global_per_ticker = (
        build_global_and_per_ticker(
            episode_frame,
            motif_frame,
            episode_threshold=
                episode_threshold,
            episode_gap=
                episode_gap,
            motif_threshold=
                motif_threshold,
        )
    )

    print(
        "Ejecutando leave-one-ticker-out "
        "para episodios..."
    )

    loto_episode = (
        build_leave_one_ticker_out_episode(
            episode_frame
        )
    )

    print(
        "Ejecutando leave-one-ticker-out "
        "para motivos..."
    )

    loto_motif = (
        build_leave_one_ticker_out_motif(
            motif_frame
        )
    )

    episode_sensitivity = (
        build_local_episode_sensitivity(
            episode_frame,
            selected_threshold=
                episode_threshold,
            selected_gap=
                episode_gap,
        )
    )

    motif_sensitivity = (
        build_local_motif_sensitivity(
            motif_frame,
            selected_threshold=
                motif_threshold,
        )
    )

    global_episode_row = (
        global_per_ticker[
            (
                global_per_ticker[
                    "scope"
                ] == "GLOBAL"
            )
            & (
                global_per_ticker[
                    "task"
                ] == "episode"
            )
        ]
        .iloc[0]
    )

    global_motif_row = (
        global_per_ticker[
            (
                global_per_ticker[
                    "scope"
                ] == "GLOBAL"
            )
            & (
                global_per_ticker[
                    "task"
                ] == "motif"
            )
        ]
        .iloc[0]
    )

    summary = {
        "artifact":
            "semantic_parameter_stability_summary_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "validated_diagnostic",

        "created_at_utc":
            utc_iso(),

        "frozen_parameters": {
            "episode_similarity_threshold":
                episode_threshold,

            "episode_maximum_session_gap":
                episode_gap,

            "motif_similarity_threshold":
                motif_threshold,
        },

        "global_metrics": {
            "episode": {
                "eligible_pairs":
                    int(
                        global_episode_row[
                            "eligible_pairs"
                        ]
                    ),

                "predicted_positive_pairs":
                    int(
                        global_episode_row[
                            "predicted_positive_pairs"
                        ]
                    ),

                "weighted_precision":
                    safe_float(
                        global_episode_row[
                            "weighted_precision"
                        ]
                    ),

                "weighted_recall":
                    safe_float(
                        global_episode_row[
                            "weighted_recall"
                        ]
                    ),

                "weighted_f0_5":
                    safe_float(
                        global_episode_row[
                            "weighted_f0_5"
                        ]
                    ),
            },

            "motif": {
                "eligible_pairs":
                    int(
                        global_motif_row[
                            "eligible_pairs"
                        ]
                    ),

                "predicted_positive_pairs":
                    int(
                        global_motif_row[
                            "predicted_positive_pairs"
                        ]
                    ),

                "weighted_precision":
                    safe_float(
                        global_motif_row[
                            "weighted_precision"
                        ]
                    ),

                "weighted_recall":
                    safe_float(
                        global_motif_row[
                            "weighted_recall"
                        ]
                    ),

                "weighted_f0_5":
                    safe_float(
                        global_motif_row[
                            "weighted_f0_5"
                        ]
                    ),
            },
        },

        "leave_one_ticker_out": {
            "episode_threshold_distribution":
                count_values(
                    loto_episode[
                        "selected_similarity_threshold"
                    ].tolist()
                ),

            "episode_gap_distribution":
                count_values(
                    loto_episode[
                        "selected_maximum_session_gap"
                    ].tolist()
                ),

            "episode_selection_mode_distribution":
                count_values(
                    loto_episode[
                        "selection_mode"
                    ].tolist()
                ),

            "episode_held_out_precision":
                finite_summary(
                    loto_episode[
                        "held_out_weighted_precision"
                    ]
                ),

            "episode_held_out_recall":
                finite_summary(
                    loto_episode[
                        "held_out_weighted_recall"
                    ]
                ),

            "motif_threshold_distribution":
                count_values(
                    loto_motif[
                        "selected_similarity_threshold"
                    ].tolist()
                ),

            "motif_selection_mode_distribution":
                count_values(
                    loto_motif[
                        "selection_mode"
                    ].tolist()
                ),

            "motif_held_out_precision":
                finite_summary(
                    loto_motif[
                        "held_out_weighted_precision"
                    ]
                ),

            "motif_held_out_recall":
                finite_summary(
                    loto_motif[
                        "held_out_weighted_recall"
                    ]
                ),
        },

        "interpretation_constraints": {
            "parameters_changed":
                False,

            "configuration_changed":
                False,

            "financial_data_read":
                False,

            "financial_targets_used":
                False,

            "baseline_read":
                False,

            "baseline_errors_used":
                False,

            "post_evaluation_information_used":
                False,

            "blind_sample_used":
                False,

            "single_annotator_limitation":
                True,

            "predictive_improvement_evaluated":
                False,
        },
    }

    global_per_ticker_file = (
        STAGING_DIRECTORY
        / GLOBAL_PER_TICKER_NAME
    )

    loto_episode_file = (
        STAGING_DIRECTORY
        / LOTO_EPISODE_NAME
    )

    loto_motif_file = (
        STAGING_DIRECTORY
        / LOTO_MOTIF_NAME
    )

    episode_sensitivity_file = (
        STAGING_DIRECTORY
        / EPISODE_SENSITIVITY_NAME
    )

    motif_sensitivity_file = (
        STAGING_DIRECTORY
        / MOTIF_SENSITIVITY_NAME
    )

    summary_file = (
        STAGING_DIRECTORY
        / SUMMARY_NAME
    )

    report_file = (
        STAGING_DIRECTORY
        / REPORT_NAME
    )

    manifest_file = (
        STAGING_DIRECTORY
        / MANIFEST_NAME
    )

    atomic_csv_write(
        global_per_ticker_file,
        global_per_ticker,
    )

    atomic_csv_write(
        loto_episode_file,
        loto_episode,
    )

    atomic_csv_write(
        loto_motif_file,
        loto_motif,
    )

    atomic_csv_write(
        episode_sensitivity_file,
        episode_sensitivity,
    )

    atomic_csv_write(
        motif_sensitivity_file,
        motif_sensitivity,
    )

    atomic_json_write(
        summary_file,
        summary,
    )

    report_lines = [
        "AUDITORÍA DE ESTABILIDAD DE PARÁMETROS SEMÁNTICOS T+1",
        "",
        "PARÁMETROS CONGELADOS",
        (
            "Umbral de episodio: "
            f"{episode_threshold:.2f}"
        ),
        (
            "Gap máximo de episodio: "
            f"{episode_gap}"
        ),
        (
            "Umbral de motivo: "
            f"{motif_threshold:.2f}"
        ),
        "",
        "MÉTRICAS GLOBALES",
        (
            "Episodio precision ponderada: "
            f"{summary['global_metrics']['episode']['weighted_precision']}"
        ),
        (
            "Episodio recall ponderado: "
            f"{summary['global_metrics']['episode']['weighted_recall']}"
        ),
        (
            "Motivo precision ponderada: "
            f"{summary['global_metrics']['motif']['weighted_precision']}"
        ),
        (
            "Motivo recall ponderado: "
            f"{summary['global_metrics']['motif']['weighted_recall']}"
        ),
        "",
        "LEAVE-ONE-TICKER-OUT",
        (
            "Distribución de umbral de episodio: "
            f"{summary['leave_one_ticker_out']['episode_threshold_distribution']}"
        ),
        (
            "Distribución de gap de episodio: "
            f"{summary['leave_one_ticker_out']['episode_gap_distribution']}"
        ),
        (
            "Distribución de umbral de motivo: "
            f"{summary['leave_one_ticker_out']['motif_threshold_distribution']}"
        ),
        (
            "Precision held-out de episodio: "
            f"{summary['leave_one_ticker_out']['episode_held_out_precision']}"
        ),
        (
            "Recall held-out de episodio: "
            f"{summary['leave_one_ticker_out']['episode_held_out_recall']}"
        ),
        (
            "Precision held-out de motivo: "
            f"{summary['leave_one_ticker_out']['motif_held_out_precision']}"
        ),
        (
            "Recall held-out de motivo: "
            f"{summary['leave_one_ticker_out']['motif_held_out_recall']}"
        ),
        "",
        "CONTROLES",
        "Parámetros modificados: False",
        "Configuración modificada: False",
        "Datos financieros utilizados: False",
        "Baseline utilizado: False",
        "Información posterior utilizada: False",
        "Mejora predictiva evaluada: False",
        "",
        "Estado: DIAGNÓSTICO VALIDADO",
    ]

    report_file.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    final_global_per_ticker = (
        FINAL_DIRECTORY
        / GLOBAL_PER_TICKER_NAME
    )

    final_loto_episode = (
        FINAL_DIRECTORY
        / LOTO_EPISODE_NAME
    )

    final_loto_motif = (
        FINAL_DIRECTORY
        / LOTO_MOTIF_NAME
    )

    final_episode_sensitivity = (
        FINAL_DIRECTORY
        / EPISODE_SENSITIVITY_NAME
    )

    final_motif_sensitivity = (
        FINAL_DIRECTORY
        / MOTIF_SENSITIVITY_NAME
    )

    final_summary = (
        FINAL_DIRECTORY
        / SUMMARY_NAME
    )

    final_report = (
        FINAL_DIRECTORY
        / REPORT_NAME
    )

    final_manifest = (
        FINAL_DIRECTORY
        / MANIFEST_NAME
    )

    manifest = {
        "artifact":
            "semantic_parameter_stability_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "validated_diagnostic",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            utc_iso(),

        "sources": {
            "annotation_manifest": {
                "path":
                    relative(
                        ANNOTATION_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        ANNOTATION_MANIFEST_FILE
                    ),
            },

            "annotated_file": {
                "path":
                    relative(
                        ANNOTATED_FILE
                    ),

                "sha256":
                    sha256_file(
                        ANNOTATED_FILE
                    ),
            },

            "analysis_key": {
                "path":
                    relative(
                        ANALYSIS_KEY_FILE
                    ),

                "sha256":
                    sha256_file(
                        ANALYSIS_KEY_FILE
                    ),
            },

            "parameter_manifest": {
                "path":
                    relative(
                        PARAMETER_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        PARAMETER_MANIFEST_FILE
                    ),
            },

            "selected_parameters": {
                "path":
                    relative(
                        SELECTED_PARAMETERS_FILE
                    ),

                "sha256":
                    sha256_file(
                        SELECTED_PARAMETERS_FILE
                    ),
            },
        },

        "implementation": {
            "script":
                relative(
                    Path(
                        __file__
                    ).resolve()
                ),

            "script_sha256":
                sha256_file(
                    Path(
                        __file__
                    ).resolve()
                ),

            "validation_method":
                (
                    "global_per_ticker_and_"
                    "leave_one_ticker_out"
                ),

            "parameters_changed":
                False,
        },

        "outputs": {
            "global_and_per_ticker": {
                "path":
                    relative(
                        final_global_per_ticker
                    ),

                "sha256":
                    sha256_file(
                        global_per_ticker_file
                    ),
            },

            "leave_one_ticker_out_episode": {
                "path":
                    relative(
                        final_loto_episode
                    ),

                "sha256":
                    sha256_file(
                        loto_episode_file
                    ),
            },

            "leave_one_ticker_out_motif": {
                "path":
                    relative(
                        final_loto_motif
                    ),

                "sha256":
                    sha256_file(
                        loto_motif_file
                    ),
            },

            "episode_sensitivity": {
                "path":
                    relative(
                        final_episode_sensitivity
                    ),

                "sha256":
                    sha256_file(
                        episode_sensitivity_file
                    ),
            },

            "motif_sensitivity": {
                "path":
                    relative(
                        final_motif_sensitivity
                    ),

                "sha256":
                    sha256_file(
                        motif_sensitivity_file
                    ),
            },

            "summary": {
                "path":
                    relative(
                        final_summary
                    ),

                "sha256":
                    sha256_file(
                        summary_file
                    ),
            },

            "report": {
                "path":
                    relative(
                        final_report
                    ),

                "sha256":
                    sha256_file(
                        report_file
                    ),
            },
        },

        "methodological_controls":
            summary[
                "interpretation_constraints"
            ],
    }

    atomic_json_write(
        manifest_file,
        manifest,
    )

    STAGING_DIRECTORY.rename(
        FINAL_DIRECTORY
    )

    print("")
    print(
        "=== ESTABILIDAD DE PARÁMETROS "
        "SEMÁNTICOS T+1 AUDITADA ==="
    )

    print(
        "Distribución leave-one-out "
        "del umbral de episodio:",
        summary[
            "leave_one_ticker_out"
        ][
            "episode_threshold_distribution"
        ],
    )

    print(
        "Distribución leave-one-out "
        "del gap de episodio:",
        summary[
            "leave_one_ticker_out"
        ][
            "episode_gap_distribution"
        ],
    )

    print(
        "Precision held-out de episodio:",
        summary[
            "leave_one_ticker_out"
        ][
            "episode_held_out_precision"
        ],
    )

    print(
        "Recall held-out de episodio:",
        summary[
            "leave_one_ticker_out"
        ][
            "episode_held_out_recall"
        ],
    )

    print(
        "Distribución leave-one-out "
        "del umbral de motivo:",
        summary[
            "leave_one_ticker_out"
        ][
            "motif_threshold_distribution"
        ],
    )

    print(
        "Precision held-out de motivo:",
        summary[
            "leave_one_ticker_out"
        ][
            "motif_held_out_precision"
        ],
    )

    print(
        "Recall held-out de motivo:",
        summary[
            "leave_one_ticker_out"
        ][
            "motif_held_out_recall"
        ],
    )

    print(
        "Parámetros modificados:",
        False,
    )

    print(
        "Configuración modificada:",
        False,
    )

    print(
        "Datos financieros utilizados:",
        False,
    )

    print(
        "Baseline utilizado:",
        False,
    )

    print(
        "Información posterior utilizada:",
        False,
    )

    print(
        "Manifiesto:",
        relative(
            final_manifest
        ),
    )

    print(
        "SHA-256 del manifiesto:",
        sha256_file(
            final_manifest
        ),
    )

    print("")
    print(
        "OK: estabilidad evaluada sin "
        "modificar los parámetros congelados."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO EN LA AUDITORÍA "
            "DE ESTABILIDAD SEMÁNTICA"
        )

        print("!" * 72)

        print(
            type(exception).__name__
            + ":",
            exception,
        )

        print("")
        traceback.print_exc()

        print("")
        print(
            "No se modificaron los parámetros "
            "ni la configuración."
        )

        print(
            "No se utilizaron datos financieros "
            "ni el baseline."
        )

        sys.exit(1)
