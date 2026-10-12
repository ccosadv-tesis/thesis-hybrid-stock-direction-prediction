from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]

RUN_ID = "run_20260728_021603"

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

INPUT_MANIFEST_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "input_sources_manifest_t1.json"
)

FINANCIAL_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "financial_features_daily_target_t1.csv"
)

BASELINE_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "baseline_walk_forward_predictions_t1.csv"
)

RUN_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / RUN_ID
)

HYBRID_PREDICTIONS_FILE = (
    RUN_DIRECTORY
    / "06_hybrid_walk_forward"
    / "hybrid_walk_forward_predictions_t1.csv.gz"
)

HYBRID_MANIFEST_FILE = (
    RUN_DIRECTORY
    / "00_manifest"
    / "hybrid_walk_forward_manifest_t1.json"
)

EXPECTED_HYBRID_MANIFEST_SHA256 = (
    "6fd29bf2e2797bcf5cefd04cb01f89c0"
    "0f6f8ef598681f86b0c17313ba487015"
)

FINAL_DIRECTORY = (
    RUN_DIRECTORY
    / "07_final_comparison"
)

STAGING_DIRECTORY = (
    RUN_DIRECTORY
    / ".staging_07_final_comparison"
)

PAIRED_NAME = (
    "paired_baseline_hybrid_predictions_t1.csv.gz"
)

GLOBAL_NAME = (
    "baseline_hybrid_comparison_global_t1.csv"
)

TICKER_NAME = (
    "baseline_hybrid_comparison_by_ticker_t1.csv"
)

YEAR_NAME = (
    "baseline_hybrid_comparison_by_year_t1.csv"
)

PERIOD_NAME = (
    "baseline_hybrid_comparison_by_period_t1.csv"
)

BOOTSTRAP_NAME = (
    "paired_block_bootstrap_deltas_t1.csv.gz"
)

SUMMARY_NAME = (
    "hypothesis_test_summary_t1.json"
)

FINAL_PAIRED_FILE = (
    FINAL_DIRECTORY
    / PAIRED_NAME
)

FINAL_GLOBAL_FILE = (
    FINAL_DIRECTORY
    / GLOBAL_NAME
)

FINAL_TICKER_FILE = (
    FINAL_DIRECTORY
    / TICKER_NAME
)

FINAL_YEAR_FILE = (
    FINAL_DIRECTORY
    / YEAR_NAME
)

FINAL_PERIOD_FILE = (
    FINAL_DIRECTORY
    / PERIOD_NAME
)

FINAL_BOOTSTRAP_FILE = (
    FINAL_DIRECTORY
    / BOOTSTRAP_NAME
)

FINAL_SUMMARY_FILE = (
    FINAL_DIRECTORY
    / SUMMARY_NAME
)

FINAL_MANIFEST_FILE = (
    RUN_DIRECTORY
    / "00_manifest"
    / "final_model_comparison_manifest_t1.json"
)

FINAL_REPORT_FILE = (
    RUN_DIRECTORY
    / "08_reports"
    / "final_model_comparison_report_t1.txt"
)

EXPECTED_SCHEDULE_ROWS = 12_350
EXPECTED_EVALUATED_ROWS = 12_340
EXPECTED_MISSING_TARGET_ROWS = 10
EXPECTED_ROWS_PER_TICKER = 1_235

BOOTSTRAP_REPLICATIONS = 2_000
BOOTSTRAP_BLOCK_SIZE = 20
BOOTSTRAP_SEED = 42

PRIMARY_METRIC = "balanced_accuracy"
ALPHA = 0.05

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

METRIC_NAMES = [
    "accuracy",
    "balanced_accuracy",
    "precision_up",
    "recall_up",
    "f1_up",
    "precision_macro",
    "recall_macro",
    "f1_macro",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json(
    path: Path,
    payload: dict[str, Any],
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


def atomic_csv(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    temporary = path.with_name(
        path.name + ".tmp"
    )

    compression = None

    if path.name.endswith(".gz"):
        compression = {
            "method": "gzip",
            "compresslevel": 6,
            "mtime": 0,
        }

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression=compression,
    )

    temporary.replace(path)


def resolve_column(
    columns: list[str],
    candidates: list[str],
    description: str,
) -> str:
    matches = [
        candidate
        for candidate in candidates
        if candidate in columns
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"No se pudo resolver de forma única "
            f"{description}. "
            f"Coincidencias={matches}; "
            f"columnas={columns}"
        )

    return matches[0]


def optional_column(
    columns: list[str],
    candidates: list[str],
) -> str | None:
    matches = [
        candidate
        for candidate in candidates
        if candidate in columns
    ]

    if len(matches) == 1:
        return matches[0]

    return None


def find_source_hash(
    manifest: dict[str, Any],
    *,
    filename: str,
    token: str,
) -> str:
    candidates: list[str] = []

    for source_name, entry in (
        manifest.get(
            "sources",
            {},
        ).items()
    ):
        if not isinstance(entry, dict):
            continue

        serialized = json.dumps(
            entry,
            ensure_ascii=False,
        )

        if (
            token.lower()
            not in source_name.lower()
            and filename not in serialized
        ):
            continue

        for hash_key in [
            "snapshot_sha256",
            "sha256",
            "file_sha256",
        ]:
            value = entry.get(hash_key)

            if (
                isinstance(value, str)
                and len(value) == 64
            ):
                candidates.append(value)

    candidates = sorted(set(candidates))

    if len(candidates) != 1:
        raise RuntimeError(
            f"No se pudo resolver el hash de "
            f"{filename}. Candidatos={candidates}"
        )

    return candidates[0]


def normalize_ticker(
    series: pd.Series,
) -> pd.Series:
    result = (
        series
        .astype("string")
        .str.upper()
        .str.strip()
    )

    if result.isna().any() or result.eq("").any():
        raise RuntimeError(
            "Existen tickers inválidos."
        )

    return result


def normalize_date(
    series: pd.Series,
) -> pd.Series:
    result = pd.to_datetime(
        series,
        errors="coerce",
    )

    if result.isna().any():
        raise RuntimeError(
            "Existen fechas inválidas."
        )

    return result.dt.normalize()


def safe_divide(
    numerator: int | float,
    denominator: int | float,
) -> float:
    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    y_true = np.asarray(
        y_true,
        dtype=np.int8,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int8,
    )

    if len(y_true) != len(y_pred):
        raise RuntimeError(
            "y_true y y_pred tienen distinta longitud."
        )

    if len(y_true) == 0:
        raise RuntimeError(
            "No existen observaciones evaluables."
        )

    if not np.isin(
        y_true,
        [0, 1],
    ).all():
        raise RuntimeError(
            "y_true contiene valores no binarios."
        )

    if not np.isin(
        y_pred,
        [0, 1],
    ).all():
        raise RuntimeError(
            "y_pred contiene valores no binarios."
        )

    true_negative = int(
        (
            (y_true == 0)
            & (y_pred == 0)
        ).sum()
    )

    false_positive = int(
        (
            (y_true == 0)
            & (y_pred == 1)
        ).sum()
    )

    false_negative = int(
        (
            (y_true == 1)
            & (y_pred == 0)
        ).sum()
    )

    true_positive = int(
        (
            (y_true == 1)
            & (y_pred == 1)
        ).sum()
    )

    accuracy = safe_divide(
        true_positive + true_negative,
        len(y_true),
    )

    precision_up = safe_divide(
        true_positive,
        true_positive + false_positive,
    )

    recall_up = safe_divide(
        true_positive,
        true_positive + false_negative,
    )

    f1_up = safe_divide(
        2 * precision_up * recall_up,
        precision_up + recall_up,
    )

    precision_down = safe_divide(
        true_negative,
        true_negative + false_negative,
    )

    recall_down = safe_divide(
        true_negative,
        true_negative + false_positive,
    )

    f1_down = safe_divide(
        2 * precision_down * recall_down,
        precision_down + recall_down,
    )

    balanced_accuracy = (
        recall_up + recall_down
    ) / 2.0

    return {
        "rows":
            int(len(y_true)),

        "accuracy":
            float(accuracy),

        "balanced_accuracy":
            float(balanced_accuracy),

        "precision_up":
            float(precision_up),

        "recall_up":
            float(recall_up),

        "f1_up":
            float(f1_up),

        "precision_down":
            float(precision_down),

        "recall_down":
            float(recall_down),

        "f1_down":
            float(f1_down),

        "precision_macro":
            float(
                (
                    precision_up
                    + precision_down
                )
                / 2.0
            ),

        "recall_macro":
            float(
                (
                    recall_up
                    + recall_down
                )
                / 2.0
            ),

        "f1_macro":
            float(
                (
                    f1_up
                    + f1_down
                )
                / 2.0
            ),

        "actual_up_rate":
            float(y_true.mean()),

        "predicted_up_rate":
            float(y_pred.mean()),

        "true_negative":
            true_negative,

        "false_positive":
            false_positive,

        "false_negative":
            false_negative,

        "true_positive":
            true_positive,
    }


def compare_scope(
    frame: pd.DataFrame,
    *,
    scope: str,
) -> dict[str, Any]:
    if frame.empty:
        raise RuntimeError(
            f"{scope}: no existen filas."
        )

    y_true = frame[
        "y_true_direction"
    ].to_numpy(dtype=np.int8)

    baseline_pred = frame[
        "baseline_pred_direction"
    ].to_numpy(dtype=np.int8)

    hybrid_pred = frame[
        "hybrid_pred_direction"
    ].to_numpy(dtype=np.int8)

    baseline_metrics = classification_metrics(
        y_true,
        baseline_pred,
    )

    hybrid_metrics = classification_metrics(
        y_true,
        hybrid_pred,
    )

    baseline_correct = (
        baseline_pred == y_true
    )

    hybrid_correct = (
        hybrid_pred == y_true
    )

    baseline_only_correct = int(
        (
            baseline_correct
            & ~hybrid_correct
        ).sum()
    )

    hybrid_only_correct = int(
        (
            ~baseline_correct
            & hybrid_correct
        ).sum()
    )

    discordant = (
        baseline_only_correct
        + hybrid_only_correct
    )

    if discordant:
        mcnemar_p_value = float(
            binomtest(
                hybrid_only_correct,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    else:
        mcnemar_p_value = 1.0

    result: dict[str, Any] = {
        "scope":
            scope,

        "rows":
            int(len(frame)),

        "start_date":
            frame[
                "reference_date"
            ].min().strftime(
                "%Y-%m-%d"
            ),

        "end_date":
            frame[
                "reference_date"
            ].max().strftime(
                "%Y-%m-%d"
            ),

        "baseline_only_correct":
            baseline_only_correct,

        "hybrid_only_correct":
            hybrid_only_correct,

        "both_correct":
            int(
                (
                    baseline_correct
                    & hybrid_correct
                ).sum()
            ),

        "both_incorrect":
            int(
                (
                    ~baseline_correct
                    & ~hybrid_correct
                ).sum()
            ),

        "discordant_predictions":
            discordant,

        "mcnemar_exact_p_value":
            mcnemar_p_value,
    }

    for metric_name, metric_value in (
        baseline_metrics.items()
    ):
        result[
            f"baseline_{metric_name}"
        ] = metric_value

    for metric_name, metric_value in (
        hybrid_metrics.items()
    ):
        result[
            f"hybrid_{metric_name}"
        ] = metric_value

    for metric_name in METRIC_NAMES:
        result[
            f"delta_{metric_name}"
        ] = float(
            hybrid_metrics[
                metric_name
            ]
            - baseline_metrics[
                metric_name
            ]
        )

    return result


def assign_period(
    date: pd.Timestamp,
) -> str:
    year = int(date.year)

    if year <= 2023:
        return "DEVELOPMENT_2021_2023"

    if year == 2024:
        return "VALIDATION_2024"

    return "CONFIRMATION_2025_2026"


def build_group_comparisons(
    evaluated: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    global_comparison = pd.DataFrame(
        [
            compare_scope(
                evaluated,
                scope="GLOBAL",
            )
        ]
    )

    ticker_records: list[
        dict[str, Any]
    ] = []

    for ticker in EXPECTED_TICKERS:
        ticker_records.append(
            compare_scope(
                evaluated[
                    evaluated[
                        "ticker"
                    ]
                    == ticker
                ],
                scope=ticker,
            )
        )

    ticker_comparison = pd.DataFrame(
        ticker_records
    )

    year_records: list[
        dict[str, Any]
    ] = []

    for year in sorted(
        evaluated[
            "year"
        ].unique().tolist()
    ):
        year_records.append(
            compare_scope(
                evaluated[
                    evaluated[
                        "year"
                    ]
                    == year
                ],
                scope=str(year),
            )
        )

    year_comparison = pd.DataFrame(
        year_records
    )

    period_records: list[
        dict[str, Any]
    ] = []

    for period in [
        "DEVELOPMENT_2021_2023",
        "VALIDATION_2024",
        "CONFIRMATION_2025_2026",
    ]:
        period_records.append(
            compare_scope(
                evaluated[
                    evaluated[
                        "period"
                    ]
                    == period
                ],
                scope=period,
            )
        )

    period_comparison = pd.DataFrame(
        period_records
    )

    return (
        global_comparison,
        ticker_comparison,
        year_comparison,
        period_comparison,
    )


def build_blocks(
    evaluated: pd.DataFrame,
) -> dict[str, list[np.ndarray]]:
    blocks: dict[
        str,
        list[np.ndarray],
    ] = {}

    for ticker in EXPECTED_TICKERS:
        positions = evaluated.index[
            evaluated[
                "ticker"
            ]
            == ticker
        ].to_numpy(
            dtype=np.int64
        )

        ticker_blocks: list[
            np.ndarray
        ] = []

        for start in range(
            0,
            len(positions),
            BOOTSTRAP_BLOCK_SIZE,
        ):
            ticker_blocks.append(
                positions[
                    start:
                    start + BOOTSTRAP_BLOCK_SIZE
                ]
            )

        if not ticker_blocks:
            raise RuntimeError(
                f"No se pudieron construir bloques "
                f"para {ticker}."
            )

        blocks[ticker] = ticker_blocks

    return blocks


def bootstrap_deltas(
    evaluated: pd.DataFrame,
) -> pd.DataFrame:
    evaluated = (
        evaluated
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(drop=True)
    )

    blocks = build_blocks(
        evaluated
    )

    y_true = evaluated[
        "y_true_direction"
    ].to_numpy(dtype=np.int8)

    baseline_pred = evaluated[
        "baseline_pred_direction"
    ].to_numpy(dtype=np.int8)

    hybrid_pred = evaluated[
        "hybrid_pred_direction"
    ].to_numpy(dtype=np.int8)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    records: list[
        dict[str, Any]
    ] = []

    for replication in range(
        1,
        BOOTSTRAP_REPLICATIONS + 1,
    ):
        sampled_positions: list[
            np.ndarray
        ] = []

        for ticker in EXPECTED_TICKERS:
            ticker_positions = evaluated.index[
                evaluated[
                    "ticker"
                ]
                == ticker
            ].to_numpy(
                dtype=np.int64
            )

            ticker_blocks = blocks[
                ticker
            ]

            needed_blocks = int(
                math.ceil(
                    len(ticker_positions)
                    / BOOTSTRAP_BLOCK_SIZE
                )
            )

            selected_block_indexes = rng.integers(
                0,
                len(ticker_blocks),
                size=needed_blocks,
            )

            selected_positions = np.concatenate(
                [
                    ticker_blocks[
                        int(block_index)
                    ]
                    for block_index in (
                        selected_block_indexes
                    )
                ]
            )[
                :len(ticker_positions)
            ]

            sampled_positions.append(
                selected_positions
            )

        sample = np.concatenate(
            sampled_positions
        )

        baseline_metrics = (
            classification_metrics(
                y_true[sample],
                baseline_pred[sample],
            )
        )

        hybrid_metrics = (
            classification_metrics(
                y_true[sample],
                hybrid_pred[sample],
            )
        )

        records.append(
            {
                "replication":
                    replication,

                "delta_accuracy":
                    float(
                        hybrid_metrics[
                            "accuracy"
                        ]
                        - baseline_metrics[
                            "accuracy"
                        ]
                    ),

                "delta_balanced_accuracy":
                    float(
                        hybrid_metrics[
                            "balanced_accuracy"
                        ]
                        - baseline_metrics[
                            "balanced_accuracy"
                        ]
                    ),

                "delta_f1_up":
                    float(
                        hybrid_metrics[
                            "f1_up"
                        ]
                        - baseline_metrics[
                            "f1_up"
                        ]
                    ),

                "delta_f1_macro":
                    float(
                        hybrid_metrics[
                            "f1_macro"
                        ]
                        - baseline_metrics[
                            "f1_macro"
                        ]
                    ),
            }
        )

    return pd.DataFrame(records)


def confidence_interval(
    values: pd.Series,
) -> dict[str, float]:
    numeric = pd.to_numeric(
        values,
        errors="raise",
    ).to_numpy(dtype=float)

    return {
        "mean":
            float(np.mean(numeric)),

        "median":
            float(np.median(numeric)),

        "lower_95":
            float(
                np.quantile(
                    numeric,
                    0.025,
                )
            ),

        "upper_95":
            float(
                np.quantile(
                    numeric,
                    0.975,
                )
            ),

        "probability_delta_above_zero":
            float(
                np.mean(
                    numeric > 0
                )
            ),
    }


def load_inputs() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    int | None,
]:
    required = [
        CONFIG_FILE,
        INPUT_MANIFEST_FILE,
        FINANCIAL_FILE,
        BASELINE_FILE,
        HYBRID_PREDICTIONS_FILE,
        HYBRID_MANIFEST_FILE,
    ]

    missing = [
        relative(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Faltan archivos:\n"
            + "\n".join(missing)
        )

    hybrid_manifest_hash = sha256_file(
        HYBRID_MANIFEST_FILE
    )

    if (
        hybrid_manifest_hash
        != EXPECTED_HYBRID_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "El manifiesto híbrido no coincide "
            "con la ejecución validada."
        )

    hybrid_manifest = json.loads(
        HYBRID_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        hybrid_manifest.get("status")
        != "completed_and_validated"
    ):
        raise RuntimeError(
            "El walk-forward híbrido "
            "no está validado."
        )

    expected_hybrid_hash = (
        hybrid_manifest[
            "outputs"
        ][
            "predictions"
        ][
            "sha256"
        ]
    )

    if (
        sha256_file(
            HYBRID_PREDICTIONS_FILE
        )
        != expected_hybrid_hash
    ):
        raise RuntimeError(
            "Las predicciones híbridas no "
            "coinciden con su manifiesto."
        )

    input_manifest = json.loads(
        INPUT_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    expected_financial_hash = (
        find_source_hash(
            input_manifest,
            filename=FINANCIAL_FILE.name,
            token="financial",
        )
    )

    expected_baseline_hash = (
        find_source_hash(
            input_manifest,
            filename=BASELINE_FILE.name,
            token="baseline",
        )
    )

    if (
        sha256_file(FINANCIAL_FILE)
        != expected_financial_hash
    ):
        raise RuntimeError(
            "El dataset financiero no coincide "
            "con el snapshot congelado."
        )

    if (
        sha256_file(BASELINE_FILE)
        != expected_baseline_hash
    ):
        raise RuntimeError(
            "El baseline no coincide con "
            "el snapshot congelado."
        )

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    financial_header = pd.read_csv(
        FINANCIAL_FILE,
        nrows=0,
    ).columns.tolist()

    financial_ticker_column = resolve_column(
        financial_header,
        [
            "ticker",
            "Ticker",
            "symbol",
        ],
        "ticker financiero",
    )

    financial_date_column = resolve_column(
        financial_header,
        [
            "date",
            "reference_date",
            "Date",
        ],
        "fecha financiera",
    )

    financial_target_column = resolve_column(
        financial_header,
        [
            "target_direction_1d",
            "target_direction_t1",
            "direction_t1",
            "target",
        ],
        "target financiero t+1",
    )

    financial = pd.read_csv(
        FINANCIAL_FILE,
        usecols=[
            financial_ticker_column,
            financial_date_column,
            financial_target_column,
        ],
        low_memory=False,
    )

    financial.rename(
        columns={
            financial_ticker_column:
                "ticker",

            financial_date_column:
                "reference_date",

            financial_target_column:
                "y_true_direction",
        },
        inplace=True,
    )

    financial["ticker"] = normalize_ticker(
        financial["ticker"]
    )

    financial["reference_date"] = normalize_date(
        financial["reference_date"]
    )

    financial[
        "y_true_direction"
    ] = pd.to_numeric(
        financial[
            "y_true_direction"
        ],
        errors="coerce",
    ).astype("Int64")

    if (
        financial[
            [
                "ticker",
                "reference_date",
            ]
        ].duplicated().any()
    ):
        raise RuntimeError(
            "El dataset financiero contiene "
            "duplicados ticker-fecha."
        )

    baseline = pd.read_csv(
        BASELINE_FILE,
        low_memory=False,
    )

    baseline_ticker_column = resolve_column(
        baseline.columns.tolist(),
        [
            "ticker",
            "Ticker",
            "symbol",
        ],
        "ticker baseline",
    )

    baseline_date_column = resolve_column(
        baseline.columns.tolist(),
        [
            "reference_date",
            "date",
            "Date",
        ],
        "fecha baseline",
    )

    baseline_prediction_column = resolve_column(
        baseline.columns.tolist(),
        [
            "y_pred_direction",
            "predicted_direction",
            "prediction_direction",
            "pred_direction",
            "direction_prediction",
            "predicted_class",
            "prediction",
        ],
        "predicción direccional baseline",
    )

    baseline_truth_column = optional_column(
        baseline.columns.tolist(),
        [
            "y_true_direction",
            "actual_direction",
            "target_direction_1d",
            "true_direction",
        ],
    )

    baseline_columns = [
        baseline_ticker_column,
        baseline_date_column,
        baseline_prediction_column,
    ]

    if baseline_truth_column is not None:
        baseline_columns.append(
            baseline_truth_column
        )

    baseline = baseline[
        baseline_columns
    ].copy()

    rename_map = {
        baseline_ticker_column:
            "ticker",

        baseline_date_column:
            "reference_date",

        baseline_prediction_column:
            "baseline_pred_direction",
    }

    if baseline_truth_column is not None:
        rename_map[
            baseline_truth_column
        ] = "baseline_reported_truth"

    baseline.rename(
        columns=rename_map,
        inplace=True,
    )

    baseline["ticker"] = normalize_ticker(
        baseline["ticker"]
    )

    baseline["reference_date"] = normalize_date(
        baseline["reference_date"]
    )

    baseline[
        "baseline_pred_direction"
    ] = pd.to_numeric(
        baseline[
            "baseline_pred_direction"
        ],
        errors="raise",
    ).astype(np.int8)

    if not baseline[
        "baseline_pred_direction"
    ].isin([0, 1]).all():
        raise RuntimeError(
            "El baseline contiene predicciones "
            "no binarias."
        )

    if len(baseline) != EXPECTED_SCHEDULE_ROWS:
        raise RuntimeError(
            "Número inesperado de predicciones "
            f"baseline: {len(baseline)}"
        )

    if baseline[
        [
            "ticker",
            "reference_date",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "El baseline contiene duplicados."
        )

    hybrid = pd.read_csv(
        HYBRID_PREDICTIONS_FILE,
        low_memory=False,
    )

    hybrid_ticker_column = resolve_column(
        hybrid.columns.tolist(),
        ["ticker"],
        "ticker híbrido",
    )

    hybrid_date_column = resolve_column(
        hybrid.columns.tolist(),
        [
            "reference_date",
            "date",
        ],
        "fecha híbrida",
    )

    hybrid_prediction_column = resolve_column(
        hybrid.columns.tolist(),
        [
            "y_pred_direction",
            "predicted_direction",
        ],
        "predicción direccional híbrida",
    )

    hybrid = hybrid[
        [
            hybrid_ticker_column,
            hybrid_date_column,
            hybrid_prediction_column,
        ]
    ].copy()

    hybrid.columns = [
        "ticker",
        "reference_date",
        "hybrid_pred_direction",
    ]

    hybrid["ticker"] = normalize_ticker(
        hybrid["ticker"]
    )

    hybrid["reference_date"] = normalize_date(
        hybrid["reference_date"]
    )

    hybrid[
        "hybrid_pred_direction"
    ] = pd.to_numeric(
        hybrid[
            "hybrid_pred_direction"
        ],
        errors="raise",
    ).astype(np.int8)

    if not hybrid[
        "hybrid_pred_direction"
    ].isin([0, 1]).all():
        raise RuntimeError(
            "El híbrido contiene predicciones "
            "no binarias."
        )

    if len(hybrid) != EXPECTED_SCHEDULE_ROWS:
        raise RuntimeError(
            "Número inesperado de predicciones "
            f"híbridas: {len(hybrid)}"
        )

    if hybrid[
        [
            "ticker",
            "reference_date",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "El híbrido contiene duplicados."
        )

    paired = baseline.merge(
        hybrid,
        on=[
            "ticker",
            "reference_date",
        ],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    baseline_only = int(
        (
            paired["_merge"]
            == "left_only"
        ).sum()
    )

    hybrid_only = int(
        (
            paired["_merge"]
            == "right_only"
        ).sum()
    )

    if baseline_only or hybrid_only:
        raise RuntimeError(
            "Baseline e híbrido no tienen las "
            "mismas claves. "
            f"Solo baseline={baseline_only}; "
            f"solo híbrido={hybrid_only}."
        )

    paired.drop(
        columns=["_merge"],
        inplace=True,
    )

    paired = paired.merge(
        financial,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    if len(paired) != EXPECTED_SCHEDULE_ROWS:
        raise RuntimeError(
            "La comparación perdió o añadió filas."
        )

    missing_targets = int(
        paired[
            "y_true_direction"
        ].isna().sum()
    )

    if (
        missing_targets
        != EXPECTED_MISSING_TARGET_ROWS
    ):
        raise RuntimeError(
            "Número inesperado de targets "
            f"faltantes: {missing_targets}"
        )

    baseline_truth_mismatches: int | None = None

    if "baseline_reported_truth" in paired.columns:
        reported = pd.to_numeric(
            paired[
                "baseline_reported_truth"
            ],
            errors="coerce",
        )

        comparable_truth = (
            reported.notna()
            & paired[
                "y_true_direction"
            ].notna()
        )

        baseline_truth_mismatches = int(
            (
                reported[
                    comparable_truth
                ].astype(int)
                != paired.loc[
                    comparable_truth,
                    "y_true_direction",
                ].astype(int)
            ).sum()
        )

    evaluated = paired[
        paired[
            "y_true_direction"
        ].notna()
    ].copy()

    if len(evaluated) != EXPECTED_EVALUATED_ROWS:
        raise RuntimeError(
            "Número inesperado de filas "
            f"evaluables: {len(evaluated)}"
        )

    evaluated[
        "y_true_direction"
    ] = evaluated[
        "y_true_direction"
    ].astype(np.int8)

    evaluated[
        "baseline_correct"
    ] = (
        evaluated[
            "baseline_pred_direction"
        ]
        == evaluated[
            "y_true_direction"
        ]
    )

    evaluated[
        "hybrid_correct"
    ] = (
        evaluated[
            "hybrid_pred_direction"
        ]
        == evaluated[
            "y_true_direction"
        ]
    )

    evaluated[
        "correctness_delta"
    ] = (
        evaluated[
            "hybrid_correct"
        ].astype(np.int8)
        - evaluated[
            "baseline_correct"
        ].astype(np.int8)
    )

    evaluated[
        "year"
    ] = evaluated[
        "reference_date"
    ].dt.year.astype(int)

    evaluated[
        "period"
    ] = evaluated[
        "reference_date"
    ].map(assign_period)

    observed_tickers = sorted(
        evaluated[
            "ticker"
        ].unique().tolist()
    )

    if observed_tickers != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo evaluado inesperado: "
            f"{observed_tickers}"
        )

    schedule_counts = (
        paired[
            "ticker"
        ].value_counts()
    )

    if schedule_counts.ne(
        EXPECTED_ROWS_PER_TICKER
    ).any():
        raise RuntimeError(
            "No existen 1,235 filas por ticker: "
            f"{schedule_counts.to_dict()}"
        )

    return (
        config,
        evaluated,
        baseline_truth_mismatches,
    )


def main() -> None:
    started_at = utc_now()

    if FINAL_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe la comparación final:\n"
            f"{relative(FINAL_DIRECTORY)}"
        )

    if FINAL_MANIFEST_FILE.exists():
        raise FileExistsError(
            "Ya existe el manifiesto final:\n"
            f"{relative(FINAL_MANIFEST_FILE)}"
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
            "Staging anterior respaldado:",
            relative(backup_staging),
        )

    STAGING_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    (
        config,
        evaluated,
        baseline_truth_mismatches,
    ) = load_inputs()

    print(
        "=== COMPARACIÓN FINAL "
        "BASELINE VS HÍBRIDO T+1 ==="
    )

    print(
        "Filas emparejadas evaluables:",
        f"{len(evaluated):,}",
    )

    print(
        "Target usado como verdad:",
        "target_direction_1d financiero",
    )

    print(
        "Target reportado por baseline "
        "usado como verdad:",
        False,
    )

    print(
        "Desajustes detectados en el target "
        "reportado por baseline:",
        baseline_truth_mismatches,
    )

    (
        global_comparison,
        ticker_comparison,
        year_comparison,
        period_comparison,
    ) = build_group_comparisons(
        evaluated
    )

    global_row = (
        global_comparison.iloc[0]
    )

    print(
        "Ejecutando bootstrap temporal "
        f"por bloques ({BOOTSTRAP_REPLICATIONS:,})..."
    )

    bootstrap = bootstrap_deltas(
        evaluated
    )

    bootstrap_intervals = {
        "accuracy":
            confidence_interval(
                bootstrap[
                    "delta_accuracy"
                ]
            ),

        "balanced_accuracy":
            confidence_interval(
                bootstrap[
                    "delta_balanced_accuracy"
                ]
            ),

        "f1_up":
            confidence_interval(
                bootstrap[
                    "delta_f1_up"
                ]
            ),

        "f1_macro":
            confidence_interval(
                bootstrap[
                    "delta_f1_macro"
                ]
            ),
    }

    primary_delta = float(
        global_row[
            "delta_balanced_accuracy"
        ]
    )

    primary_interval = (
        bootstrap_intervals[
            "balanced_accuracy"
        ]
    )

    mcnemar_p_value = float(
        global_row[
            "mcnemar_exact_p_value"
        ]
    )

    if (
        primary_delta > 0
        and primary_interval[
            "lower_95"
        ] > 0
        and mcnemar_p_value < ALPHA
    ):
        hypothesis_decision = (
            "SUPPORTED"
        )

        hypothesis_interpretation = (
            "El modelo híbrido presenta una "
            "mejora positiva y estadísticamente "
            "respaldada frente al baseline."
        )

    elif primary_delta > 0:
        hypothesis_decision = (
            "DIRECTIONAL_IMPROVEMENT_"
            "NOT_CONCLUSIVE"
        )

        hypothesis_interpretation = (
            "El modelo híbrido mejora "
            "numéricamente la balanced accuracy, "
            "pero la evidencia estadística no es "
            "suficiente para afirmar una mejora "
            "concluyente."
        )

    else:
        hypothesis_decision = (
            "NOT_SUPPORTED"
        )

        hypothesis_interpretation = (
            "El modelo híbrido no mejora la "
            "balanced accuracy del baseline en "
            "la evaluación final."
        )

    ticker_improvements = int(
        ticker_comparison[
            "delta_balanced_accuracy"
        ].gt(0).sum()
    )

    year_improvements = int(
        year_comparison[
            "delta_balanced_accuracy"
        ].gt(0).sum()
    )

    period_improvements = int(
        period_comparison[
            "delta_balanced_accuracy"
        ].gt(0).sum()
    )

    staging_paired = (
        STAGING_DIRECTORY
        / PAIRED_NAME
    )

    staging_global = (
        STAGING_DIRECTORY
        / GLOBAL_NAME
    )

    staging_ticker = (
        STAGING_DIRECTORY
        / TICKER_NAME
    )

    staging_year = (
        STAGING_DIRECTORY
        / YEAR_NAME
    )

    staging_period = (
        STAGING_DIRECTORY
        / PERIOD_NAME
    )

    staging_bootstrap = (
        STAGING_DIRECTORY
        / BOOTSTRAP_NAME
    )

    staging_summary = (
        STAGING_DIRECTORY
        / SUMMARY_NAME
    )

    output_paired = evaluated.copy()

    output_paired[
        "reference_date"
    ] = output_paired[
        "reference_date"
    ].dt.strftime(
        "%Y-%m-%d"
    )

    atomic_csv(
        staging_paired,
        output_paired,
    )

    atomic_csv(
        staging_global,
        global_comparison,
    )

    atomic_csv(
        staging_ticker,
        ticker_comparison,
    )

    atomic_csv(
        staging_year,
        year_comparison,
    )

    atomic_csv(
        staging_period,
        period_comparison,
    )

    atomic_csv(
        staging_bootstrap,
        bootstrap,
    )

    summary = {
        "artifact":
            "hypothesis_test_summary_t1",

        "project_id":
            "thesis_final_t1",

        "run_id":
            RUN_ID,

        "status":
            "completed_and_validated",

        "created_at_utc":
            utc_now().isoformat(),

        "research_comparison": {
            "baseline":
                "financial_features_only",

            "hybrid":
                (
                    "same_financial_features_plus_"
                    "semantic_pattern_features"
                ),

            "primary_metric":
                PRIMARY_METRIC,

            "same_tickers_dates_and_targets":
                True,

            "evaluated_rows":
                int(len(evaluated)),
        },

        "global_metrics": {
            "baseline": {
                metric_name:
                    float(
                        global_row[
                            f"baseline_{metric_name}"
                        ]
                    )
                for metric_name in (
                    METRIC_NAMES
                )
            },

            "hybrid": {
                metric_name:
                    float(
                        global_row[
                            f"hybrid_{metric_name}"
                        ]
                    )
                for metric_name in (
                    METRIC_NAMES
                )
            },

            "hybrid_minus_baseline": {
                metric_name:
                    float(
                        global_row[
                            f"delta_{metric_name}"
                        ]
                    )
                for metric_name in (
                    METRIC_NAMES
                )
            },
        },

        "paired_test": {
            "test":
                "exact_mcnemar",

            "baseline_only_correct":
                int(
                    global_row[
                        "baseline_only_correct"
                    ]
                ),

            "hybrid_only_correct":
                int(
                    global_row[
                        "hybrid_only_correct"
                    ]
                ),

            "p_value":
                mcnemar_p_value,

            "alpha":
                ALPHA,
        },

        "bootstrap": {
            "method":
                (
                    "paired_non_overlapping_"
                    "temporal_block_bootstrap_"
                    "within_ticker"
                ),

            "replications":
                BOOTSTRAP_REPLICATIONS,

            "block_size_sessions":
                BOOTSTRAP_BLOCK_SIZE,

            "seed":
                BOOTSTRAP_SEED,

            "intervals":
                bootstrap_intervals,
        },

        "stability": {
            "tickers_with_positive_"
            "balanced_accuracy_delta":
                ticker_improvements,

            "total_tickers":
                int(
                    len(ticker_comparison)
                ),

            "years_with_positive_"
            "balanced_accuracy_delta":
                year_improvements,

            "total_years":
                int(
                    len(year_comparison)
                ),

            "periods_with_positive_"
            "balanced_accuracy_delta":
                period_improvements,

            "total_periods":
                int(
                    len(period_comparison)
                ),
        },

        "hypothesis_decision": {
            "decision":
                hypothesis_decision,

            "interpretation":
                hypothesis_interpretation,

            "decision_rule": (
                "SUPPORTED only when balanced "
                "accuracy delta is positive, its "
                "95 percent paired block bootstrap "
                "interval excludes zero, and the "
                "exact McNemar p-value is below 0.05"
            ),
        },

        "data_quality": {
            "financial_target_used_as_truth":
                True,

            "baseline_reported_truth_used":
                False,

            "baseline_reported_truth_mismatches":
                baseline_truth_mismatches,

            "baseline_predictions_modified":
                False,

            "hybrid_predictions_modified":
                False,
        },

        "methodological_controls": {
            "same_evaluation_rows":
                True,

            "same_target":
                True,

            "baseline_frozen":
                True,

            "post_hoc_model_tuning":
                False,

            "post_hoc_threshold_tuning":
                False,

            "future_information_used":
                False,

            "causal_effect_claimed":
                False,
        },
    }

    atomic_json(
        staging_summary,
        summary,
    )

    STAGING_DIRECTORY.rename(
        FINAL_DIRECTORY
    )

    manifest = {
        "artifact":
            "final_model_comparison_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "run_id":
            RUN_ID,

        "status":
            "completed_and_validated",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            utc_now().isoformat(),

        "sources": {
            "financial_truth": {
                "path":
                    relative(
                        FINANCIAL_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINANCIAL_FILE
                    ),
            },

            "baseline_predictions": {
                "path":
                    relative(
                        BASELINE_FILE
                    ),

                "sha256":
                    sha256_file(
                        BASELINE_FILE
                    ),

                "frozen":
                    True,
            },

            "hybrid_predictions": {
                "path":
                    relative(
                        HYBRID_PREDICTIONS_FILE
                    ),

                "sha256":
                    sha256_file(
                        HYBRID_PREDICTIONS_FILE
                    ),
            },

            "hybrid_manifest": {
                "path":
                    relative(
                        HYBRID_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        HYBRID_MANIFEST_FILE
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

            "primary_metric":
                PRIMARY_METRIC,

            "bootstrap_replications":
                BOOTSTRAP_REPLICATIONS,

            "bootstrap_block_size":
                BOOTSTRAP_BLOCK_SIZE,

            "bootstrap_seed":
                BOOTSTRAP_SEED,
        },

        "outputs": {
            "paired_predictions": {
                "path":
                    relative(
                        FINAL_PAIRED_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_PAIRED_FILE
                    ),
            },

            "global_comparison": {
                "path":
                    relative(
                        FINAL_GLOBAL_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_GLOBAL_FILE
                    ),
            },

            "comparison_by_ticker": {
                "path":
                    relative(
                        FINAL_TICKER_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_TICKER_FILE
                    ),
            },

            "comparison_by_year": {
                "path":
                    relative(
                        FINAL_YEAR_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_YEAR_FILE
                    ),
            },

            "comparison_by_period": {
                "path":
                    relative(
                        FINAL_PERIOD_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_PERIOD_FILE
                    ),
            },

            "bootstrap_deltas": {
                "path":
                    relative(
                        FINAL_BOOTSTRAP_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_BOOTSTRAP_FILE
                    ),
            },

            "hypothesis_summary": {
                "path":
                    relative(
                        FINAL_SUMMARY_FILE
                    ),

                "sha256":
                    sha256_file(
                        FINAL_SUMMARY_FILE
                    ),
            },
        },

        "hypothesis_decision":
            summary[
                "hypothesis_decision"
            ],

        "methodological_controls":
            summary[
                "methodological_controls"
            ],
    }

    atomic_json(
        FINAL_MANIFEST_FILE,
        manifest,
    )

    baseline_ba = float(
        global_row[
            "baseline_balanced_accuracy"
        ]
    )

    hybrid_ba = float(
        global_row[
            "hybrid_balanced_accuracy"
        ]
    )

    delta_ba = float(
        global_row[
            "delta_balanced_accuracy"
        ]
    )

    report_lines = [
        "COMPARACIÓN FINAL BASELINE VS HÍBRIDO T+1",
        "",
        f"Run: {RUN_ID}",
        (
            f"Observaciones evaluables: "
            f"{len(evaluated):,}"
        ),
        "",
        "MÉTRICA PRIMARIA",
        (
            "Balanced accuracy baseline: "
            f"{baseline_ba:.6f}"
        ),
        (
            "Balanced accuracy híbrido: "
            f"{hybrid_ba:.6f}"
        ),
        (
            "Diferencia híbrido - baseline: "
            f"{delta_ba:+.6f}"
        ),
        (
            "IC 95% bootstrap de la diferencia: "
            f"[{primary_interval['lower_95']:+.6f}, "
            f"{primary_interval['upper_95']:+.6f}]"
        ),
        "",
        "MÉTRICAS SECUNDARIAS",
        (
            "Accuracy baseline: "
            f"{global_row['baseline_accuracy']:.6f}"
        ),
        (
            "Accuracy híbrido: "
            f"{global_row['hybrid_accuracy']:.6f}"
        ),
        (
            "F1 UP baseline: "
            f"{global_row['baseline_f1_up']:.6f}"
        ),
        (
            "F1 UP híbrido: "
            f"{global_row['hybrid_f1_up']:.6f}"
        ),
        (
            "F1 macro baseline: "
            f"{global_row['baseline_f1_macro']:.6f}"
        ),
        (
            "F1 macro híbrido: "
            f"{global_row['hybrid_f1_macro']:.6f}"
        ),
        "",
        "PRUEBA EMPAREJADA",
        (
            "Aciertos exclusivos baseline: "
            f"{int(global_row['baseline_only_correct'])}"
        ),
        (
            "Aciertos exclusivos híbrido: "
            f"{int(global_row['hybrid_only_correct'])}"
        ),
        (
            "McNemar exacto p-value: "
            f"{mcnemar_p_value:.6f}"
        ),
        "",
        "ESTABILIDAD",
        (
            "Empresas con mejora de balanced accuracy: "
            f"{ticker_improvements}/"
            f"{len(ticker_comparison)}"
        ),
        (
            "Años con mejora de balanced accuracy: "
            f"{year_improvements}/"
            f"{len(year_comparison)}"
        ),
        (
            "Periodos con mejora de balanced accuracy: "
            f"{period_improvements}/"
            f"{len(period_comparison)}"
        ),
        "",
        "DECISIÓN DE LA HIPÓTESIS",
        hypothesis_decision,
        hypothesis_interpretation,
        "",
        "CONTROLES",
        "Mismas empresas y fechas: True",
        "Mismo target financiero: True",
        "Baseline congelado: True",
        "Target interno del baseline usado: False",
        "Ajuste post hoc de modelo: False",
        "Ajuste post hoc de umbrales: False",
        "Información futura utilizada: False",
        "Causalidad afirmada: False",
        "",
        "Estado: COMPARACIÓN FINAL COMPLETADA",
    ]

    temporary_report = (
        FINAL_REPORT_FILE.with_name(
            FINAL_REPORT_FILE.name
            + ".tmp"
        )
    )

    temporary_report.write_text(
        "\n".join(report_lines)
        + "\n",
        encoding="utf-8",
    )

    temporary_report.replace(
        FINAL_REPORT_FILE
    )

    timestamp = utc_now().strftime(
        "%Y%m%d_%H%M%S"
    )

    config_backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_final_"
            f"comparison_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        config_backup,
    )

    config[
        "final_model_comparison"
    ] = {
        "status":
            "completed_and_validated",

        "run_id":
            RUN_ID,

        "primary_metric":
            PRIMARY_METRIC,

        "evaluated_rows":
            EXPECTED_EVALUATED_ROWS,

        "global_comparison":
            relative(
                FINAL_GLOBAL_FILE
            ),

        "comparison_by_ticker":
            relative(
                FINAL_TICKER_FILE
            ),

        "comparison_by_year":
            relative(
                FINAL_YEAR_FILE
            ),

        "comparison_by_period":
            relative(
                FINAL_PERIOD_FILE
            ),

        "hypothesis_summary":
            relative(
                FINAL_SUMMARY_FILE
            ),

        "manifest":
            relative(
                FINAL_MANIFEST_FILE
            ),

        "baseline_balanced_accuracy":
            baseline_ba,

        "hybrid_balanced_accuracy":
            hybrid_ba,

        "delta_balanced_accuracy":
            delta_ba,

        "bootstrap_lower_95":
            primary_interval[
                "lower_95"
            ],

        "bootstrap_upper_95":
            primary_interval[
                "upper_95"
            ],

        "mcnemar_p_value":
            mcnemar_p_value,

        "hypothesis_decision":
            hypothesis_decision,

        "same_evaluation_rows":
            True,

        "baseline_frozen":
            True,

        "future_information_used":
            False,
    }

    config[
        "configuration_status"
    ] = (
        "final_comparison_completed_"
        "academic_interpretation_pending"
    )

    atomic_json(
        CONFIG_FILE,
        config,
    )

    print("")
    print(
        "=== COMPARACIÓN FINAL VALIDADA ==="
    )

    print(
        "Observaciones evaluables:",
        f"{len(evaluated):,}",
    )

    print(
        "Balanced accuracy baseline:",
        baseline_ba,
    )

    print(
        "Balanced accuracy híbrido:",
        hybrid_ba,
    )

    print(
        "Diferencia BA híbrido - baseline:",
        delta_ba,
    )

    print(
        "IC 95% bootstrap BA:",
        (
            primary_interval[
                "lower_95"
            ],
            primary_interval[
                "upper_95"
            ],
        ),
    )

    print(
        "Accuracy baseline:",
        float(
            global_row[
                "baseline_accuracy"
            ]
        ),
    )

    print(
        "Accuracy híbrido:",
        float(
            global_row[
                "hybrid_accuracy"
            ]
        ),
    )

    print(
        "F1 UP baseline:",
        float(
            global_row[
                "baseline_f1_up"
            ]
        ),
    )

    print(
        "F1 UP híbrido:",
        float(
            global_row[
                "hybrid_f1_up"
            ]
        ),
    )

    print(
        "Aciertos exclusivos baseline:",
        int(
            global_row[
                "baseline_only_correct"
            ]
        ),
    )

    print(
        "Aciertos exclusivos híbrido:",
        int(
            global_row[
                "hybrid_only_correct"
            ]
        ),
    )

    print(
        "McNemar exacto p-value:",
        mcnemar_p_value,
    )

    print(
        "Empresas con mejora BA:",
        f"{ticker_improvements}/"
        f"{len(ticker_comparison)}",
    )

    print(
        "Años con mejora BA:",
        f"{year_improvements}/"
        f"{len(year_comparison)}",
    )

    print(
        "Periodos con mejora BA:",
        f"{period_improvements}/"
        f"{len(period_comparison)}",
    )

    print(
        "Decisión de la hipótesis:",
        hypothesis_decision,
    )

    print(
        "Interpretación:",
        hypothesis_interpretation,
    )

    print(
        "Target financiero usado como verdad:",
        True,
    )

    print(
        "Baseline modificado:",
        False,
    )

    print(
        "Información futura utilizada:",
        False,
    )

    print(
        "Resumen:",
        relative(
            FINAL_SUMMARY_FILE
        ),
    )

    print(
        "Manifiesto:",
        relative(
            FINAL_MANIFEST_FILE
        ),
    )

    print(
        "SHA-256 del manifiesto:",
        sha256_file(
            FINAL_MANIFEST_FILE
        ),
    )

    print(
        "Backup de configuración:",
        relative(
            config_backup
        ),
    )

    print("")
    print(
        "OK: hipótesis evaluada sobre la "
        "comparación final emparejada."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO EN LA "
            "COMPARACIÓN FINAL"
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
            "No se modificaron el baseline "
            "ni las predicciones híbridas."
        )

        print(
            "No se sobrescribieron resultados "
            "validados anteriores."
        )

        sys.exit(1)
