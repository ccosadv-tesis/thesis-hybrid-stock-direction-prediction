from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CALIBRATION_RUN_ID = (
    "calibration_20260727_231117"
)

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

CALIBRATION_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results"
    / "calibration"
    / CALIBRATION_RUN_ID
)

CALIBRATION_MANIFEST_FILE = (
    CALIBRATION_DIRECTORY
    / "00_manifest"
    / "episode_motif_calibration_manifest_t1.json"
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

OUTPUT_PARENT = (
    CALIBRATION_DIRECTORY
    / "03_parameter_selection"
)

FINAL_DIRECTORY = (
    OUTPUT_PARENT
    / "reproducible_parameter_selection_t1"
)

STAGING_DIRECTORY = (
    OUTPUT_PARENT
    / ".staging_reproducible_parameter_selection_t1"
)

EPISODE_GRID_NAME = (
    "episode_parameter_grid_t1.csv.gz"
)

MOTIF_GRID_NAME = (
    "motif_parameter_grid_t1.csv.gz"
)

PER_TICKER_NAME = (
    "selected_parameters_per_ticker_validation_t1.csv"
)

SELECTED_PARAMETERS_NAME = (
    "selected_semantic_parameters_t1.json"
)

REPORT_NAME = (
    "semantic_parameter_selection_summary_t1.txt"
)

MANIFEST_NAME = (
    "semantic_parameter_selection_manifest_t1.json"
)

DOCUMENT_FILE = (
    ROOT
    / "docs/thesis_final_t1"
    / "SEMANTIC_CALIBRATION_PARAMETERS_T1.md"
)

EXPECTED_ROWS = 200

EXPECTED_EPISODE_LABELS = {
    "SAME_EPISODE",
    "DIFFERENT_EPISODE",
    "UNCERTAIN",
}

EXPECTED_MOTIF_LABELS = {
    "SAME_MOTIF",
    "DIFFERENT_MOTIF",
    "UNCERTAIN",
}

EPISODE_THRESHOLD_GRID = [
    value / 100
    for value in range(
        50,
        100,
    )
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
    for value in range(
        40,
        100,
    )
]

EPISODE_REQUIRED_PRECISION = 0.95
MOTIF_REQUIRED_PRECISION = 0.90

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
    *,
    compression: str | None = None,
) -> None:
    temporary = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression=compression,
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
        CALIBRATION_MANIFEST_FILE,
        ANNOTATED_FILE,
        ANNOTATION_MANIFEST_FILE,
        ANALYSIS_KEY_FILE,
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


def validate_precommitment(
    calibration_manifest: dict,
) -> None:
    expected = {
        "episode_similarity_grid":
            "0.50_to_0.99_step_0.01",

        "episode_maximum_session_gap_candidates":
            [
                0,
                1,
                2,
                3,
                5,
                10,
            ],

        "episode_primary_rule":
            (
                "maximize_weighted_recall_subject_to_"
                "weighted_precision_at_least_0.95"
            ),

        "episode_fallback_rule":
            "maximize_weighted_f0_5",

        "motif_similarity_grid":
            "0.40_to_0.99_step_0.01",

        "motif_eligible_pairs":
            "DIFFERENT_EPISODE_pairs",

        "motif_primary_rule":
            (
                "maximize_weighted_recall_subject_to_"
                "weighted_precision_at_least_0.90"
            ),

        "motif_fallback_rule":
            "maximize_weighted_f0_5",
    }

    actual = calibration_manifest[
        "parameter_selection_precommitment"
    ]

    failures = {}

    for key, expected_value in expected.items():
        actual_value = actual.get(
            key
        )

        if actual_value != expected_value:
            failures[key] = {
                "expected":
                    expected_value,

                "actual":
                    actual_value,
            }

    if failures:
        raise RuntimeError(
            "Las reglas precomprometidas "
            "no coinciden:\n"
            + json.dumps(
                failures,
                ensure_ascii=False,
                indent=2,
            )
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

    calibration_manifest = json.loads(
        CALIBRATION_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    annotation_manifest = json.loads(
        ANNOTATION_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        calibration_manifest[
            "calibration_run_id"
        ]
        != CALIBRATION_RUN_ID
    ):
        raise RuntimeError(
            "El calibration_run_id del "
            "manifiesto de muestra no coincide."
        )

    if (
        annotation_manifest[
            "calibration_run_id"
        ]
        != CALIBRATION_RUN_ID
    ):
        raise RuntimeError(
            "El calibration_run_id del "
            "manifiesto de anotación no coincide."
        )

    if (
        annotation_manifest[
            "status"
        ]
        != "validated"
    ):
        raise RuntimeError(
            "La anotación reproducible "
            "no está validada."
        )

    controls = annotation_manifest[
        "methodological_controls"
    ]

    required_false_controls = [
        "analysis_key_opened",
        "similarities_viewed",
        "session_gaps_viewed",
        "financial_data_read",
        "financial_targets_used",
        "baseline_read",
        "baseline_errors_used",
        "post_evaluation_information_used",
        "thresholds_selected",
    ]

    invalid_controls = [
        control
        for control in required_false_controls
        if controls.get(
            control
        ) is not False
    ]

    if invalid_controls:
        raise RuntimeError(
            "La anotación no conserva los "
            "controles metodológicos requeridos: "
            f"{invalid_controls}"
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

    actual_annotated_hash = sha256_file(
        ANNOTATED_FILE
    )

    if (
        actual_annotated_hash
        != expected_annotated_hash
    ):
        raise RuntimeError(
            "El archivo anotado no coincide "
            "con su manifiesto."
        )

    expected_key_hash = (
        calibration_manifest[
            "outputs"
        ][
            "analysis_key_file"
        ][
            "sha256"
        ]
    )

    actual_key_hash = sha256_file(
        ANALYSIS_KEY_FILE
    )

    if actual_key_hash != expected_key_hash:
        raise RuntimeError(
            "La clave de análisis no coincide "
            "con su manifiesto."
        )

    validate_precommitment(
        calibration_manifest
    )

    annotation = pd.read_csv(
        ANNOTATED_FILE,
        dtype="string",
        keep_default_na=False,
    )

    key = pd.read_csv(
        ANALYSIS_KEY_FILE,
        low_memory=False,
    )

    if len(annotation) != EXPECTED_ROWS:
        raise RuntimeError(
            "El archivo anotado no contiene "
            f"{EXPECTED_ROWS} pares."
        )

    if len(key) != EXPECTED_ROWS:
        raise RuntimeError(
            "La clave de análisis no contiene "
            f"{EXPECTED_ROWS} pares."
        )

    if (
        annotation[
            "pair_id"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "El archivo anotado contiene "
            "pair_id duplicados."
        )

    if (
        key[
            "pair_id"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "La clave contiene pair_id duplicados."
        )

    episode_values = set(
        annotation[
            "episode_label"
        ].unique()
    )

    motif_values = set(
        annotation[
            "motif_label"
        ].unique()
    )

    if not episode_values.issubset(
        EXPECTED_EPISODE_LABELS
    ):
        raise RuntimeError(
            "Etiquetas de episodio no válidas: "
            f"{episode_values}"
        )

    if not motif_values.issubset(
        EXPECTED_MOTIF_LABELS
    ):
        raise RuntimeError(
            "Etiquetas de motivo no válidas: "
            f"{motif_values}"
        )

    if (
        annotation[
            "episode_label"
        ]
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Existen etiquetas de episodio vacías."
        )

    if (
        annotation[
            "motif_label"
        ]
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Existen etiquetas de motivo vacías."
        )

    invalid_logic = annotation[
        (
            annotation[
                "episode_label"
            ]
            == "SAME_EPISODE"
        )
        & (
            annotation[
                "motif_label"
            ]
            != "SAME_MOTIF"
        )
    ]

    if not invalid_logic.empty:
        raise RuntimeError(
            "Se viola SAME_EPISODE → SAME_MOTIF."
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
        - set(key.columns)
    )

    if missing_key_columns:
        raise RuntimeError(
            "Faltan columnas en la clave:\n"
            + "\n".join(
                missing_key_columns
            )
        )

    merged = annotation.merge(
        key[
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
            "La unión entre anotación y clave "
            "no conservó los 200 pares."
        )

    merged[
        "cosine_similarity"
    ] = pd.to_numeric(
        merged[
            "cosine_similarity"
        ],
        errors="coerce",
    )

    merged[
        "session_gap"
    ] = pd.to_numeric(
        merged[
            "session_gap"
        ],
        errors="coerce",
    )

    merged[
        "sampling_weight"
    ] = pd.to_numeric(
        merged[
            "sampling_weight"
        ],
        errors="coerce",
    )

    invalid_numeric = {
        column:
            int(
                merged[
                    column
                ]
                .isna()
                .sum()
            )
        for column in [
            "cosine_similarity",
            "session_gap",
            "sampling_weight",
        ]
        if (
            merged[
                column
            ]
            .isna()
            .any()
        )
    }

    if invalid_numeric:
        raise RuntimeError(
            "Hay valores numéricos inválidos: "
            f"{invalid_numeric}"
        )

    if (
        ~np.isfinite(
            merged[
                "cosine_similarity"
            ]
            .to_numpy(
                dtype=float
            )
        )
    ).any():
        raise RuntimeError(
            "Existen similitudes no finitas."
        )

    if (
        merged[
            "cosine_similarity"
        ]
        .lt(-1)
        .any()
        or merged[
            "cosine_similarity"
        ]
        .gt(1)
        .any()
    ):
        raise RuntimeError(
            "Existen similitudes fuera "
            "del rango [-1, 1]."
        )

    if (
        merged[
            "session_gap"
        ]
        .lt(0)
        .any()
    ):
        raise RuntimeError(
            "Existen gaps negativos."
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
            "session_gap contiene valores "
            "no enteros."
        )

    merged[
        "session_gap"
    ] = merged[
        "session_gap"
    ].astype(
        np.int64
    )

    if (
        merged[
            "sampling_weight"
        ]
        .le(0)
        .any()
    ):
        raise RuntimeError(
            "Existen pesos de muestreo "
            "no positivos."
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

    configured = config[
        "semantic_calibration"
    ]

    if (
        configured[
            "calibration_run_id"
        ]
        != CALIBRATION_RUN_ID
    ):
        raise RuntimeError(
            "La configuración apunta a otra "
            "ejecución de calibración."
        )

    if (
        configured[
            "annotation_status"
        ]
        != "completed"
    ):
        raise RuntimeError(
            "La configuración no registra "
            "la anotación como completada."
        )

    if (
        configured[
            "analysis_key_opened_during_annotation"
        ]
        is not False
    ):
        raise RuntimeError(
            "La configuración indica que la "
            "clave se abrió durante la anotación."
        )

    return (
        config,
        calibration_manifest,
        annotation_manifest,
        merged,
    )


def calculate_metrics(
    frame: pd.DataFrame,
    *,
    actual_column: str,
    predicted_column: str,
) -> dict[str, float | int | None]:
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

    true_positive_mask = (
        (actual == 1)
        & (predicted == 1)
    )

    false_positive_mask = (
        (actual == 0)
        & (predicted == 1)
    )

    false_negative_mask = (
        (actual == 1)
        & (predicted == 0)
    )

    true_negative_mask = (
        (actual == 0)
        & (predicted == 0)
    )

    true_positive = int(
        true_positive_mask.sum()
    )

    false_positive = int(
        false_positive_mask.sum()
    )

    false_negative = int(
        false_negative_mask.sum()
    )

    true_negative = int(
        true_negative_mask.sum()
    )

    weighted_true_positive = float(
        weights[
            true_positive_mask
        ].sum()
    )

    weighted_false_positive = float(
        weights[
            false_positive_mask
        ].sum()
    )

    weighted_false_negative = float(
        weights[
            false_negative_mask
        ].sum()
    )

    weighted_true_negative = float(
        weights[
            true_negative_mask
        ].sum()
    )

    weighted_total = float(
        weights.sum()
    )

    predicted_positive_weight = (
        weighted_true_positive
        + weighted_false_positive
    )

    actual_positive_weight = (
        weighted_true_positive
        + weighted_false_negative
    )

    actual_negative_weight = (
        weighted_true_negative
        + weighted_false_positive
    )

    weighted_precision = (
        weighted_true_positive
        / predicted_positive_weight
        if predicted_positive_weight > 0
        else float("nan")
    )

    weighted_recall = (
        weighted_true_positive
        / actual_positive_weight
        if actual_positive_weight > 0
        else float("nan")
    )

    weighted_specificity = (
        weighted_true_negative
        / actual_negative_weight
        if actual_negative_weight > 0
        else float("nan")
    )

    weighted_accuracy = (
        (
            weighted_true_positive
            + weighted_true_negative
        )
        / weighted_total
        if weighted_total > 0
        else float("nan")
    )

    if (
        math.isfinite(
            weighted_precision
        )
        and math.isfinite(
            weighted_recall
        )
        and (
            0.25
            * weighted_precision
            + weighted_recall
        ) > 0
    ):
        weighted_f0_5 = (
            1.25
            * weighted_precision
            * weighted_recall
            / (
                0.25
                * weighted_precision
                + weighted_recall
            )
        )

    else:
        weighted_f0_5 = 0.0

    if (
        math.isfinite(
            weighted_recall
        )
        and math.isfinite(
            weighted_specificity
        )
    ):
        weighted_balanced_accuracy = (
            weighted_recall
            + weighted_specificity
        ) / 2

    else:
        weighted_balanced_accuracy = (
            float("nan")
        )

    precision = (
        true_positive
        / (
            true_positive
            + false_positive
        )
        if (
            true_positive
            + false_positive
        ) > 0
        else float("nan")
    )

    recall = (
        true_positive
        / (
            true_positive
            + false_negative
        )
        if (
            true_positive
            + false_negative
        ) > 0
        else float("nan")
    )

    return {
        "eligible_pairs":
            int(len(frame)),

        "positive_pairs":
            int(
                actual.sum()
            ),

        "negative_pairs":
            int(
                len(actual)
                - actual.sum()
            ),

        "predicted_positive_pairs":
            int(
                predicted.sum()
            ),

        "true_positive":
            true_positive,

        "false_positive":
            false_positive,

        "false_negative":
            false_negative,

        "true_negative":
            true_negative,

        "weighted_true_positive":
            weighted_true_positive,

        "weighted_false_positive":
            weighted_false_positive,

        "weighted_false_negative":
            weighted_false_negative,

        "weighted_true_negative":
            weighted_true_negative,

        "weighted_precision":
            safe_float(
                weighted_precision
            ),

        "weighted_recall":
            safe_float(
                weighted_recall
            ),

        "weighted_specificity":
            safe_float(
                weighted_specificity
            ),

        "weighted_accuracy":
            safe_float(
                weighted_accuracy
            ),

        "weighted_balanced_accuracy":
            safe_float(
                weighted_balanced_accuracy
            ),

        "weighted_f0_5":
            safe_float(
                weighted_f0_5
            ),

        "unweighted_precision":
            safe_float(
                precision
            ),

        "unweighted_recall":
            safe_float(
                recall
            ),
    }


def build_episode_grid(
    episode_frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for threshold in (
        EPISODE_THRESHOLD_GRID
    ):
        for maximum_gap in (
            EPISODE_GAP_GRID
        ):
            working = episode_frame.copy()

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

            metrics = calculate_metrics(
                working,
                actual_column=
                    "_actual",
                predicted_column=
                    "_predicted",
            )

            records.append(
                {
                    "similarity_threshold":
                        round(
                            threshold,
                            2,
                        ),

                    "maximum_session_gap":
                        maximum_gap,

                    **metrics,
                }
            )

    return pd.DataFrame(
        records
    )


def build_motif_grid(
    motif_frame: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for threshold in (
        MOTIF_THRESHOLD_GRID
    ):
        working = motif_frame.copy()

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

        metrics = calculate_metrics(
            working,
            actual_column=
                "_actual",
            predicted_column=
                "_predicted",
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

        mode = "fallback_weighted_f0_5"

    return (
        selected,
        mode,
    )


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

        mode = "fallback_weighted_f0_5"

    return (
        selected,
        mode,
    )


def selected_metrics(
    selected: pd.Series,
) -> dict[str, object]:
    excluded = {
        "similarity_threshold",
        "maximum_session_gap",
    }

    result = {}

    for key, value in (
        selected.to_dict().items()
    ):
        if key in excluded:
            continue

        if pd.isna(value):
            result[key] = None

        elif isinstance(
            value,
            (
                np.integer,
                int,
            ),
        ):
            result[key] = int(value)

        elif isinstance(
            value,
            (
                np.floating,
                float,
            ),
        ):
            result[key] = float(value)

        else:
            result[key] = value

    return result


def build_per_ticker_validation(
    episode_frame: pd.DataFrame,
    motif_frame: pd.DataFrame,
    *,
    episode_threshold: float,
    episode_gap: int,
    motif_threshold: float,
) -> pd.DataFrame:
    records = []

    for ticker in EXPECTED_TICKERS:
        episode_ticker = episode_frame[
            episode_frame[
                "ticker"
            ] == ticker
        ].copy()

        episode_ticker[
            "_predicted"
        ] = (
            (
                episode_ticker[
                    "cosine_similarity"
                ]
                >= episode_threshold
            )
            & (
                episode_ticker[
                    "session_gap"
                ]
                <= episode_gap
            )
        ).astype(
            np.int8
        )

        episode_metrics = calculate_metrics(
            episode_ticker,
            actual_column=
                "_actual",
            predicted_column=
                "_predicted",
        )

        records.append(
            {
                "task":
                    "episode",

                "ticker":
                    ticker,

                "similarity_threshold":
                    episode_threshold,

                "maximum_session_gap":
                    episode_gap,

                **episode_metrics,
            }
        )

        motif_ticker = motif_frame[
            motif_frame[
                "ticker"
            ] == ticker
        ].copy()

        motif_ticker[
            "_predicted"
        ] = (
            motif_ticker[
                "cosine_similarity"
            ]
            >= motif_threshold
        ).astype(
            np.int8
        )

        motif_metrics = calculate_metrics(
            motif_ticker,
            actual_column=
                "_actual",
            predicted_column=
                "_predicted",
        )

        records.append(
            {
                "task":
                    "motif",

                "ticker":
                    ticker,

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


def create_document(
    *,
    episode_threshold: float,
    episode_gap: int,
    episode_mode: str,
    episode_metrics: dict,
    motif_threshold: float,
    motif_mode: str,
    motif_metrics: dict,
    manifest_file: Path,
) -> None:
    DOCUMENT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    text = f"""# Parámetros semánticos calibrados T+1

## Estado

Los parámetros de construcción de episodios y motivos quedaron seleccionados
y congelados mediante una calibración reproducible.

La selección utiliza exclusivamente títulos y metadatos semánticos anteriores
al inicio de la evaluación fuera de muestra.

## Ventana de calibración

- Inicio: `2021-01-04`
- Fin: `2021-08-05`
- Primera fecha de referencia evaluada: `2021-08-06`

## Anotación

La muestra contiene 200 pares estratificados, 20 por empresa.

Las etiquetas se congelaron antes de abrir la clave con similitudes y gaps.

Las etiquetas inciertas se excluyeron únicamente de la tarea correspondiente.

## Consolidación de episodios

- Umbral de similitud coseno: `{episode_threshold:.2f}`
- Gap máximo: `{episode_gap}` jornadas bursátiles
- Regla de selección: `{episode_mode}`
- Precision ponderada: `{episode_metrics['weighted_precision']}`
- Recall ponderado: `{episode_metrics['weighted_recall']}`
- F0.5 ponderado: `{episode_metrics['weighted_f0_5']}`

Una unidad se consolida con otra dentro del mismo episodio únicamente cuando:

1. pertenecen al mismo ticker;
2. su similitud es igual o superior al umbral;
3. su distancia es igual o inferior al gap máximo;
4. la comparación respeta el orden cronológico.

## Recurrencia de motivos

- Umbral de similitud coseno: `{motif_threshold:.2f}`
- Regla de selección: `{motif_mode}`
- Precision ponderada: `{motif_metrics['weighted_precision']}`
- Recall ponderado: `{motif_metrics['weighted_recall']}`
- F0.5 ponderado: `{motif_metrics['weighted_f0_5']}`

El umbral de motivo se calibró únicamente con pares anotados como episodios
diferentes. De esta forma, la continuidad de cobertura del mismo acontecimiento
no se confunde con recurrencia.

## Ponderación

Las métricas de selección utilizan `sampling_weight` para corregir el
sobremuestreo deliberado de determinados estratos semánticos y temporales.

## Exclusiones

No se utilizaron:

- precios;
- rendimientos;
- targets;
- predicciones o errores del baseline;
- información posterior al 5 de agosto de 2021;
- outputs semánticos legacy;
- muestra ciega posterior al corte.

## Limitación

La anotación corresponde a un único evaluador asistido por IA. Por tanto, la
calibración es reproducible, pero no constituye una medición de acuerdo
interevaluador.

## Manifiesto

`{relative(manifest_file)}`
"""

    temporary = DOCUMENT_FILE.with_name(
        DOCUMENT_FILE.name + ".tmp"
    )

    temporary.write_text(
        text,
        encoding="utf-8",
    )

    temporary.replace(
        DOCUMENT_FILE
    )


def update_configuration(
    *,
    selected_parameters: dict,
    manifest_file: Path,
    report_file: Path,
    per_ticker_file: Path,
) -> Path:
    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    timestamp = utc_now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_semantic_"
            f"parameter_freeze_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        backup,
    )

    episode = selected_parameters[
        "episode"
    ]

    motif = selected_parameters[
        "motif"
    ]

    semantic_calibration = (
        config.setdefault(
            "semantic_calibration",
            {},
        )
    )

    semantic_calibration.update(
        {
            "status":
                "parameters_selected_and_frozen",

            "parameter_selection_status":
                "validated",

            "parameter_selection_method":
                (
                    "precommitted_weighted_"
                    "precision_recall_rules"
                ),

            "analysis_key_opened_after_"
            "annotation_freeze":
                True,

            "episode_similarity_threshold":
                episode[
                    "similarity_threshold"
                ],

            "episode_maximum_session_gap":
                episode[
                    "maximum_session_gap"
                ],

            "episode_selection_mode":
                episode[
                    "selection_mode"
                ],

            "episode_selected_metrics":
                episode[
                    "metrics"
                ],

            "motif_similarity_threshold":
                motif[
                    "similarity_threshold"
                ],

            "motif_selection_mode":
                motif[
                    "selection_mode"
                ],

            "motif_selected_metrics":
                motif[
                    "metrics"
                ],

            "parameter_selection_manifest":
                relative(
                    manifest_file
                ),

            "parameter_selection_report":
                relative(
                    report_file
                ),

            "per_ticker_validation":
                relative(
                    per_ticker_file
                ),

            "parameter_document":
                relative(
                    DOCUMENT_FILE
                ),

            "financial_results_used":
                False,

            "baseline_results_used":
                False,

            "post_evaluation_titles_used":
                False,

            "blind_sample_used":
                False,
        }
    )

    semantic_method = config.setdefault(
        "semantic_method",
        {},
    )

    semantic_method.update(
        {
            "episode_similarity_threshold":
                episode[
                    "similarity_threshold"
                ],

            "episode_maximum_session_gap":
                episode[
                    "maximum_session_gap"
                ],

            "motif_similarity_threshold":
                motif[
                    "similarity_threshold"
                ],

            "similarity_threshold":
                motif[
                    "similarity_threshold"
                ],

            "similarity_threshold_role":
                (
                    "motif_recurrence_between_"
                    "independent_episodes"
                ),

            "episode_construction_status":
                "parameters_selected_and_frozen",

            "motif_construction_status":
                "parameters_selected_and_frozen",
        }
    )

    unit_contract = config.setdefault(
        "semantic_unit_contract",
        {},
    )

    unit_contract[
        "episode_similarity_configuration_status"
    ] = "selected_and_frozen"

    unit_contract[
        "episode_temporal_gap_status"
    ] = "selected_and_frozen"

    calibration_window = config.setdefault(
        "semantic_calibration_window",
        {},
    )

    calibration_window[
        "status"
    ] = "completed"

    config[
        "configuration_status"
    ] = (
        "semantic_parameters_frozen_"
        "episode_construction_pending"
    )

    atomic_json_write(
        CONFIG_FILE,
        config,
    )

    return backup


def main() -> None:
    started_at = utc_now()

    validate_required_files()

    if FINAL_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe la selección final de "
            "parámetros:\n"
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
        calibration_manifest,
        annotation_manifest,
        merged,
    ) = load_and_validate_inputs()

    print(
        "=== SELECCIÓN DE PARÁMETROS "
        "SEMÁNTICOS T+1 ==="
    )

    print(
        "Calibration run:",
        CALIBRATION_RUN_ID,
    )

    print(
        "Anotación congelada antes "
        "de abrir la clave:",
        True,
    )

    print(
        "Filas combinadas:",
        len(merged),
    )

    episode_frame = merged[
        merged[
            "episode_label"
        ]
        != "UNCERTAIN"
    ].copy()

    episode_frame[
        "_actual"
    ] = (
        episode_frame[
            "episode_label"
        ]
        == "SAME_EPISODE"
    ).astype(
        np.int8
    )

    motif_frame = merged[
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

    motif_frame[
        "_actual"
    ] = (
        motif_frame[
            "motif_label"
        ]
        == "SAME_MOTIF"
    ).astype(
        np.int8
    )

    if episode_frame.empty:
        raise RuntimeError(
            "No hay pares elegibles "
            "para episodios."
        )

    if motif_frame.empty:
        raise RuntimeError(
            "No hay pares elegibles "
            "para motivos."
        )

    if (
        episode_frame[
            "_actual"
        ]
        .nunique()
        != 2
    ):
        raise RuntimeError(
            "La tarea de episodios no contiene "
            "ambas clases."
        )

    if (
        motif_frame[
            "_actual"
        ]
        .nunique()
        != 2
    ):
        raise RuntimeError(
            "La tarea de motivos no contiene "
            "ambas clases."
        )

    print(
        "Pares elegibles para episodios:",
        len(
            episode_frame
        ),
    )

    print(
        "Pares inciertos excluidos "
        "de episodios:",
        int(
            (
                merged[
                    "episode_label"
                ]
                == "UNCERTAIN"
            ).sum()
        ),
    )

    print(
        "Pares elegibles para motivos:",
        len(
            motif_frame
        ),
    )

    print(
        "Construyendo rejilla de episodios..."
    )

    episode_grid = build_episode_grid(
        episode_frame
    )

    print(
        "Configuraciones de episodio:",
        len(
            episode_grid
        ),
    )

    print(
        "Construyendo rejilla de motivos..."
    )

    motif_grid = build_motif_grid(
        motif_frame
    )

    print(
        "Configuraciones de motivo:",
        len(
            motif_grid
        ),
    )

    (
        selected_episode,
        episode_mode,
    ) = select_episode_parameters(
        episode_grid
    )

    (
        selected_motif,
        motif_mode,
    ) = select_motif_parameter(
        motif_grid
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

    episode_metrics = selected_metrics(
        selected_episode
    )

    motif_metrics = selected_metrics(
        selected_motif
    )

    per_ticker = (
        build_per_ticker_validation(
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

    selected_parameters = {
        "artifact":
            "selected_semantic_parameters_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "selected_and_frozen",

        "selected_at_utc":
            utc_iso(),

        "episode": {
            "similarity_threshold":
                episode_threshold,

            "maximum_session_gap":
                episode_gap,

            "selection_mode":
                episode_mode,

            "required_weighted_precision":
                EPISODE_REQUIRED_PRECISION,

            "eligible_pairs":
                int(
                    len(
                        episode_frame
                    )
                ),

            "uncertain_pairs_excluded":
                int(
                    (
                        merged[
                            "episode_label"
                        ]
                        == "UNCERTAIN"
                    ).sum()
                ),

            "metrics":
                episode_metrics,
        },

        "motif": {
            "similarity_threshold":
                motif_threshold,

            "selection_mode":
                motif_mode,

            "required_weighted_precision":
                MOTIF_REQUIRED_PRECISION,

            "eligible_pair_definition":
                (
                    "episode_label_DIFFERENT_EPISODE_"
                    "and_motif_label_not_UNCERTAIN"
                ),

            "eligible_pairs":
                int(
                    len(
                        motif_frame
                    )
                ),

            "metrics":
                motif_metrics,
        },

        "methodological_controls": {
            "annotation_frozen_before_key_opened":
                True,

            "sampling_weights_used":
                True,

            "uncertain_labels_excluded":
                True,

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

            "legacy_outputs_used":
                False,

            "blind_sample_used":
                False,
        },
    }

    episode_grid_file = (
        STAGING_DIRECTORY
        / EPISODE_GRID_NAME
    )

    motif_grid_file = (
        STAGING_DIRECTORY
        / MOTIF_GRID_NAME
    )

    per_ticker_file = (
        STAGING_DIRECTORY
        / PER_TICKER_NAME
    )

    selected_file = (
        STAGING_DIRECTORY
        / SELECTED_PARAMETERS_NAME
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
        episode_grid_file,
        episode_grid,
        compression="gzip",
    )

    atomic_csv_write(
        motif_grid_file,
        motif_grid,
        compression="gzip",
    )

    atomic_csv_write(
        per_ticker_file,
        per_ticker,
    )

    atomic_json_write(
        selected_file,
        selected_parameters,
    )

    report_file.write_text(
        "\n".join(
            [
                "SELECCIÓN DE PARÁMETROS SEMÁNTICOS T+1",
                "",
                (
                    "Calibration run: "
                    f"{CALIBRATION_RUN_ID}"
                ),
                "",
                "EPISODIOS",
                (
                    "Umbral de similitud: "
                    f"{episode_threshold:.2f}"
                ),
                (
                    "Gap máximo de sesiones: "
                    f"{episode_gap}"
                ),
                (
                    "Modo de selección: "
                    f"{episode_mode}"
                ),
                (
                    "Precision ponderada: "
                    f"{episode_metrics['weighted_precision']}"
                ),
                (
                    "Recall ponderado: "
                    f"{episode_metrics['weighted_recall']}"
                ),
                (
                    "F0.5 ponderado: "
                    f"{episode_metrics['weighted_f0_5']}"
                ),
                "",
                "MOTIVOS",
                (
                    "Umbral de similitud: "
                    f"{motif_threshold:.2f}"
                ),
                (
                    "Modo de selección: "
                    f"{motif_mode}"
                ),
                (
                    "Precision ponderada: "
                    f"{motif_metrics['weighted_precision']}"
                ),
                (
                    "Recall ponderado: "
                    f"{motif_metrics['weighted_recall']}"
                ),
                (
                    "F0.5 ponderado: "
                    f"{motif_metrics['weighted_f0_5']}"
                ),
                "",
                "CONTROLES",
                "Anotación congelada antes de abrir clave: True",
                "Sampling weights utilizados: True",
                "Datos financieros utilizados: False",
                "Baseline utilizado: False",
                "Información posterior utilizada: False",
                "Outputs legacy utilizados: False",
                "",
                "Estado: SELECCIONADO Y CONGELADO",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    final_episode_grid = (
        FINAL_DIRECTORY
        / EPISODE_GRID_NAME
    )

    final_motif_grid = (
        FINAL_DIRECTORY
        / MOTIF_GRID_NAME
    )

    final_per_ticker = (
        FINAL_DIRECTORY
        / PER_TICKER_NAME
    )

    final_selected = (
        FINAL_DIRECTORY
        / SELECTED_PARAMETERS_NAME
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
            "semantic_parameter_selection_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "validated_and_frozen",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            utc_iso(),

        "sources": {
            "calibration_manifest": {
                "path":
                    relative(
                        CALIBRATION_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        CALIBRATION_MANIFEST_FILE
                    ),
            },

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

            "episode_grid_size":
                int(
                    len(
                        episode_grid
                    )
                ),

            "motif_grid_size":
                int(
                    len(
                        motif_grid
                    )
                ),

            "sampling_weights_used":
                True,
        },

        "selected_parameters":
            selected_parameters,

        "outputs": {
            "episode_grid": {
                "path":
                    relative(
                        final_episode_grid
                    ),

                "sha256":
                    sha256_file(
                        episode_grid_file
                    ),
            },

            "motif_grid": {
                "path":
                    relative(
                        final_motif_grid
                    ),

                "sha256":
                    sha256_file(
                        motif_grid_file
                    ),
            },

            "per_ticker_validation": {
                "path":
                    relative(
                        final_per_ticker
                    ),

                "sha256":
                    sha256_file(
                        per_ticker_file
                    ),
            },

            "selected_parameters": {
                "path":
                    relative(
                        final_selected
                    ),

                "sha256":
                    sha256_file(
                        selected_file
                    ),
            },

            "summary_report": {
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
            selected_parameters[
                "methodological_controls"
            ],
    }

    atomic_json_write(
        manifest_file,
        manifest,
    )

    STAGING_DIRECTORY.rename(
        FINAL_DIRECTORY
    )

    create_document(
        episode_threshold=
            episode_threshold,
        episode_gap=
            episode_gap,
        episode_mode=
            episode_mode,
        episode_metrics=
            episode_metrics,
        motif_threshold=
            motif_threshold,
        motif_mode=
            motif_mode,
        motif_metrics=
            motif_metrics,
        manifest_file=
            final_manifest,
    )

    backup = update_configuration(
        selected_parameters=
            selected_parameters,
        manifest_file=
            final_manifest,
        report_file=
            final_report,
        per_ticker_file=
            final_per_ticker,
    )

    print("")
    print(
        "=== PARÁMETROS SEMÁNTICOS T+1 "
        "SELECCIONADOS Y CONGELADOS ==="
    )

    print(
        "Umbral de episodio:",
        f"{episode_threshold:.2f}",
    )

    print(
        "Gap máximo de episodio:",
        episode_gap,
    )

    print(
        "Modo de selección de episodio:",
        episode_mode,
    )

    print(
        "Precision ponderada de episodio:",
        episode_metrics[
            "weighted_precision"
        ],
    )

    print(
        "Recall ponderado de episodio:",
        episode_metrics[
            "weighted_recall"
        ],
    )

    print(
        "Umbral de motivo:",
        f"{motif_threshold:.2f}",
    )

    print(
        "Modo de selección de motivo:",
        motif_mode,
    )

    print(
        "Precision ponderada de motivo:",
        motif_metrics[
            "weighted_precision"
        ],
    )

    print(
        "Recall ponderado de motivo:",
        motif_metrics[
            "weighted_recall"
        ],
    )

    print(
        "Sampling weights utilizados:",
        True,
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

    print(
        "Documento:",
        relative(
            DOCUMENT_FILE
        ),
    )

    print(
        "Backup de configuración:",
        relative(
            backup
        ),
    )

    print("")
    print(
        "OK: parámetros seleccionados mediante "
        "las reglas precomprometidas."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO EN LA SELECCIÓN "
            "DE PARÁMETROS SEMÁNTICOS"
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
            "No se modificaron datos financieros "
            "ni el baseline."
        )

        print(
            "No se sobrescribieron resultados "
            "validados anteriores."
        )

        sys.exit(1)
