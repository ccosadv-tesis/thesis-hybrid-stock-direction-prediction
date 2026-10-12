from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SEMANTIC_RUN_ID = "run_20260728_021603"

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

FINANCIAL_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "financial_features_daily_target_t1.csv"
)

INPUT_MANIFEST_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "input_sources_manifest_t1.json"
)

SEMANTIC_RUN_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / SEMANTIC_RUN_ID
)

SEMANTIC_MANIFEST_FILE = (
    SEMANTIC_RUN_DIRECTORY
    / "00_manifest"
    / "semantic_construction_manifest_t1.json"
)

ACTIVATIONS_FILE = (
    SEMANTIC_RUN_DIRECTORY
    / "03_semantic_construction"
    / "semantic_motif_activations_t1.csv.gz"
)

FINAL_DIRECTORY = (
    SEMANTIC_RUN_DIRECTORY
    / "04_semantic_features"
)

STAGING_DIRECTORY = (
    SEMANTIC_RUN_DIRECTORY
    / ".staging_04_semantic_features"
)

REPORT_FILE = (
    SEMANTIC_RUN_DIRECTORY
    / "08_reports"
    / "semantic_pattern_features_report_t1.txt"
)

MANIFEST_FILE = (
    SEMANTIC_RUN_DIRECTORY
    / "00_manifest"
    / "semantic_pattern_features_manifest_t1.json"
)

OCCURRENCES_NAME = (
    "semantic_motif_occurrences_with_outcomes_t1.csv.gz"
)

FEATURES_NAME = (
    "semantic_pattern_features_daily_t1.csv.gz"
)

SUMMARY_BY_TICKER_NAME = (
    "semantic_pattern_features_summary_by_ticker_t1.csv"
)

SUMMARY_NAME = (
    "semantic_pattern_features_summary_t1.json"
)

EXPECTED_SEMANTIC_MANIFEST_SHA256 = (
    "191ca57fbdb4373ada33402f3c3ad0a3"
    "12d17d06bd7f6d817559d32ff403f5ea"
)

EXPECTED_FINANCIAL_ROWS = 13_840
EXPECTED_ACTIVATION_ROWS = 37_271

EXPECTED_START_DATE = "2021-01-04"
EXPECTED_END_DATE = "2026-07-09"
FIRST_EVALUATION_REFERENCE_DATE = "2021-08-06"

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

WINDOWS = {
    "L1": [0],
    "L23": [1, 2],
    "L45": [3, 4],
}

FEATURE_NAMES = [
    "episode_count",
    "motif_date_activation_count",
    "unique_motif_count",
    "semantic_recurrent_motif_count",
    "motifs_with_outcome_history",
    "history_coverage_rate",
    "high_confidence_count",
    "medium_confidence_count",
    "low_confidence_count",
    "very_low_confidence_count",
    "qualified_pattern_count",
    "qualified_up_count",
    "qualified_down_count",
    "upward_pattern_count",
    "downward_pattern_count",
    "unresolved_pattern_count",
    "net_direction_vote",
    "sum_signed_consistency",
    "mean_consistency_known",
    "mean_support_n",
    "max_support_n",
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


def atomic_csv_write(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    temporary = path.with_name(
        path.name + ".tmp"
    )

    compression: str | dict[str, Any] | None = None

    if path.name.endswith(".csv.gz"):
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


def normalize_boolean(
    series: pd.Series,
    column: str,
) -> pd.Series:
    normalized = (
        series
        .astype("string")
        .str.strip()
        .str.lower()
    )

    converted = normalized.map(
        {
            "true": True,
            "1": True,
            "false": False,
            "0": False,
        }
    )

    if converted.isna().any():
        invalid = (
            normalized[
                converted.isna()
            ]
            .value_counts()
            .head(10)
            .to_dict()
        )

        raise RuntimeError(
            f"Valores booleanos inválidos en "
            f"{column}: {invalid}"
        )

    return converted.astype(bool)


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
            f"la columna de {description}.\n"
            f"Candidatas={candidates}\n"
            f"Coincidencias={matches}\n"
            f"Columnas disponibles={columns}"
        )

    return matches[0]


def find_financial_hash(
    input_manifest: dict[str, Any],
) -> str:
    sources = input_manifest.get(
        "sources",
        {}
    )

    candidates: list[str] = []

    for source_name, source_entry in sources.items():
        serialized = json.dumps(
            source_entry,
            ensure_ascii=False,
        )

        if (
            "financial" in source_name.lower()
            or FINANCIAL_FILE.name in serialized
        ):
            if isinstance(
                source_entry,
                dict,
            ):
                for hash_key in [
                    "snapshot_sha256",
                    "sha256",
                    "file_sha256",
                ]:
                    value = source_entry.get(
                        hash_key
                    )

                    if (
                        isinstance(value, str)
                        and len(value) == 64
                    ):
                        candidates.append(
                            value
                        )

    candidates = sorted(
        set(candidates)
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "No se pudo resolver de forma única "
            "el hash financiero en el manifiesto. "
            f"Candidatos={candidates}"
        )

    return candidates[0]


def validate_required_files() -> None:
    required = [
        CONFIG_FILE,
        FINANCIAL_FILE,
        INPUT_MANIFEST_FILE,
        SEMANTIC_MANIFEST_FILE,
        ACTIVATIONS_FILE,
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


def load_financial_calendar() -> tuple[
    pd.DataFrame,
    dict[str, str],
    str,
]:
    input_manifest = json.loads(
        INPUT_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    expected_financial_hash = (
        find_financial_hash(
            input_manifest
        )
    )

    actual_financial_hash = sha256_file(
        FINANCIAL_FILE
    )

    if (
        actual_financial_hash
        != expected_financial_hash
    ):
        raise RuntimeError(
            "El archivo financiero no coincide "
            "con el snapshot congelado. "
            f"Esperado={expected_financial_hash}; "
            f"encontrado={actual_financial_hash}."
        )

    header = pd.read_csv(
        FINANCIAL_FILE,
        nrows=0,
    )

    columns = header.columns.tolist()

    ticker_column = resolve_column(
        columns,
        [
            "ticker",
            "Ticker",
            "symbol",
        ],
        "ticker",
    )

    reference_date_column = resolve_column(
        columns,
        [
            "reference_date",
            "date",
            "Date",
            "market_date",
            "trading_date",
        ],
        "fecha de referencia",
    )

    target_date_column = resolve_column(
        columns,
        [
            "target_date_1d",
            "target_date",
            "next_market_date",
            "next_session_date",
            "date_t1",
        ],
        "fecha objetivo t+1",
    )

    target_column = resolve_column(
        columns,
        [
            "target_direction_1d",
            "target_direction_t1",
            "direction_t1",
            "target_1d",
            "target",
            "y_true",
        ],
        "target de dirección t+1",
    )

    selected_columns = [
        ticker_column,
        reference_date_column,
        target_date_column,
        target_column,
    ]

    financial = pd.read_csv(
        FINANCIAL_FILE,
        usecols=selected_columns,
        low_memory=False,
    )

    financial.rename(
        columns={
            ticker_column:
                "ticker",

            reference_date_column:
                "reference_date",

            target_date_column:
                "target_date_1d",

            target_column:
                "target_direction_1d",
        },
        inplace=True,
    )

    if len(financial) != EXPECTED_FINANCIAL_ROWS:
        raise RuntimeError(
            "Número inesperado de filas financieras. "
            f"Esperado={EXPECTED_FINANCIAL_ROWS}; "
            f"encontrado={len(financial)}."
        )

    financial[
        "ticker"
    ] = (
        financial[
            "ticker"
        ]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    reference_dates = pd.to_datetime(
        financial[
            "reference_date"
        ],
        errors="coerce",
    )

    if reference_dates.isna().any():
        raise RuntimeError(
            "Existen reference_date inválidas "
            "en el dataset financiero."
        )

    financial[
        "reference_date"
    ] = reference_dates.dt.strftime(
        "%Y-%m-%d"
    )

    target_dates = pd.to_datetime(
        financial[
            "target_date_1d"
        ],
        errors="coerce",
    )

    financial[
        "target_date_1d"
    ] = target_dates.dt.strftime(
        "%Y-%m-%d"
    )

    target_numeric = pd.to_numeric(
        financial[
            "target_direction_1d"
        ],
        errors="coerce",
    )

    invalid_target_values = (
        target_numeric[
            target_numeric.notna()
            & ~target_numeric.isin(
                [0, 1]
            )
        ]
    )

    if not invalid_target_values.empty:
        raise RuntimeError(
            "El target financiero contiene "
            "valores distintos de 0 y 1."
        )

    financial[
        "target_direction_1d"
    ] = target_numeric.astype(
        "Int64"
    )

    if (
        financial[
            [
                "ticker",
                "reference_date",
            ]
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Existen duplicados ticker-fecha "
            "en el dataset financiero."
        )

    observed_tickers = sorted(
        financial[
            "ticker"
        ]
        .unique()
        .tolist()
    )

    if observed_tickers != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo financiero inesperado: "
            f"{observed_tickers}"
        )

    if (
        financial[
            "reference_date"
        ].min()
        != EXPECTED_START_DATE
    ):
        raise RuntimeError(
            "Inicio financiero inesperado: "
            f"{financial['reference_date'].min()}"
        )

    if (
        financial[
            "reference_date"
        ].max()
        != EXPECTED_END_DATE
    ):
        raise RuntimeError(
            "Fin financiero inesperado: "
            f"{financial['reference_date'].max()}"
        )

    unique_dates = sorted(
        financial[
            "reference_date"
        ]
        .unique()
        .tolist()
    )

    date_to_session = {
        date:
            index
        for index, date in enumerate(
            unique_dates
        )
    }

    financial[
        "session_index"
    ] = (
        financial[
            "reference_date"
        ]
        .map(
            date_to_session
        )
        .astype(np.int64)
    )

    financial[
        "target_session_index"
    ] = (
        financial[
            "target_date_1d"
        ]
        .map(
            date_to_session
        )
        .astype("Int64")
    )

    target_known = (
        financial[
            "target_direction_1d"
        ].notna()
    )

    if (
        financial.loc[
            target_known,
            "target_date_1d",
        ]
        .isna()
        .any()
    ):
        raise RuntimeError(
            "Existen targets conocidos sin "
            "target_date_1d."
        )

    if (
        financial.loc[
            target_known,
            "target_session_index",
        ]
        .isna()
        .any()
    ):
        raise RuntimeError(
            "Existen target_date_1d conocidas "
            "fuera del calendario financiero."
        )

    invalid_target_order = financial[
        target_known
        & (
            financial[
                "target_session_index"
            ]
            <= financial[
                "session_index"
            ]
        )
    ]

    if not invalid_target_order.empty:
        raise RuntimeError(
            "Existen fechas objetivo que no son "
            "posteriores a la reference_date."
        )

    financial.sort_values(
        [
            "ticker",
            "session_index",
        ],
        inplace=True,
    )

    financial.reset_index(
        drop=True,
        inplace=True,
    )

    resolved_columns = {
        "ticker":
            ticker_column,

        "reference_date":
            reference_date_column,

        "target_date_1d":
            target_date_column,

        "target_direction_1d":
            target_column,
    }

    return (
        financial,
        resolved_columns,
        actual_financial_hash,
    )


def load_activations(
    financial: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    semantic_manifest = json.loads(
        SEMANTIC_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    actual_semantic_manifest_hash = (
        sha256_file(
            SEMANTIC_MANIFEST_FILE
        )
    )

    if (
        actual_semantic_manifest_hash
        != EXPECTED_SEMANTIC_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "El manifiesto de construcción "
            "semántica no coincide con la "
            "ejecución validada."
        )

    if (
        semantic_manifest[
            "status"
        ]
        != "completed_and_validated"
    ):
        raise RuntimeError(
            "La construcción semántica completa "
            "no está validada."
        )

    expected_activations_hash = (
        semantic_manifest[
            "outputs"
        ][
            "activations"
        ][
            "sha256"
        ]
    )

    actual_activations_hash = sha256_file(
        ACTIVATIONS_FILE
    )

    if (
        actual_activations_hash
        != expected_activations_hash
    ):
        raise RuntimeError(
            "El archivo de activaciones no "
            "coincide con su manifiesto."
        )

    activations = pd.read_csv(
        ACTIVATIONS_FILE,
        low_memory=False,
    )

    if len(activations) != EXPECTED_ACTIVATION_ROWS:
        raise RuntimeError(
            "Número inesperado de activaciones. "
            f"Esperado={EXPECTED_ACTIVATION_ROWS}; "
            f"encontrado={len(activations)}."
        )

    required_columns = [
        "ticker",
        "reference_date",
        "session_index",
        "episode_id",
        "motif_id",
        "prior_episode_count",
        "prior_unique_start_sessions",
        "is_recurring_motif_activation",
        "is_cross_session_recurrence",
    ]

    missing_columns = sorted(
        set(required_columns)
        - set(activations.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Faltan columnas en activaciones:\n"
            + "\n".join(
                missing_columns
            )
        )

    activations[
        "ticker"
    ] = (
        activations[
            "ticker"
        ]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    activation_dates = pd.to_datetime(
        activations[
            "reference_date"
        ],
        errors="coerce",
    )

    if activation_dates.isna().any():
        raise RuntimeError(
            "Existen fechas inválidas "
            "en las activaciones."
        )

    activations[
        "reference_date"
    ] = activation_dates.dt.strftime(
        "%Y-%m-%d"
    )

    for column in [
        "session_index",
        "prior_episode_count",
        "prior_unique_start_sessions",
    ]:
        activations[column] = pd.to_numeric(
            activations[column],
            errors="coerce",
        )

        if activations[column].isna().any():
            raise RuntimeError(
                f"Hay valores inválidos en "
                f"{column}."
            )

        if activations[column].mod(1).ne(0).any():
            raise RuntimeError(
                f"{column} contiene valores "
                "no enteros."
            )

        activations[column] = (
            activations[column]
            .astype(np.int64)
        )

    for column in [
        "is_recurring_motif_activation",
        "is_cross_session_recurrence",
    ]:
        activations[column] = (
            normalize_boolean(
                activations[column],
                column,
            )
        )

    calendar_map = (
        financial[
            [
                "reference_date",
                "session_index",
            ]
        ]
        .drop_duplicates()
    )

    activation_calendar_check = (
        activations[
            [
                "reference_date",
                "session_index",
            ]
        ]
        .drop_duplicates()
        .merge(
            calendar_map,
            on="reference_date",
            how="left",
            suffixes=(
                "_semantic",
                "_financial",
            ),
            validate="one_to_one",
        )
    )

    if (
        activation_calendar_check[
            "session_index_financial"
        ]
        .isna()
        .any()
    ):
        raise RuntimeError(
            "Existen fechas semánticas fuera "
            "del calendario financiero."
        )

    if (
        activation_calendar_check[
            "session_index_semantic"
        ]
        .ne(
            activation_calendar_check[
                "session_index_financial"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "first_session_index semántico no "
            "coincide con el calendario financiero."
        )

    activation_daily = (
        activations
        .groupby(
            [
                "ticker",
                "reference_date",
                "session_index",
                "motif_id",
            ],
            sort=True,
            observed=True,
        )
        .agg(
            episode_count_on_date=(
                "episode_id",
                "nunique",
            ),

            maximum_prior_episode_count=(
                "prior_episode_count",
                "max",
            ),

            maximum_prior_unique_sessions=(
                "prior_unique_start_sessions",
                "max",
            ),

            semantic_recurrence_at_activation=(
                "is_cross_session_recurrence",
                "max",
            ),
        )
        .reset_index()
    )

    financial_outcomes = financial[
        [
            "ticker",
            "reference_date",
            "target_date_1d",
            "target_session_index",
            "target_direction_1d",
        ]
    ]

    occurrences = activation_daily.merge(
        financial_outcomes,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="many_to_one",
    )

    if (
        occurrences[
            "target_direction_1d"
        ]
        .notna()
        .sum()
        == 0
    ):
        raise RuntimeError(
            "No se asociaron resultados "
            "financieros a las ocurrencias."
        )

    occurrences[
        "target_known"
    ] = (
        occurrences[
            "target_direction_1d"
        ]
        .notna()
        & occurrences[
            "target_session_index"
        ]
        .notna()
    )

    known = occurrences[
        occurrences[
            "target_known"
        ]
    ]

    if (
        known[
            "target_session_index"
        ]
        .le(
            known[
                "session_index"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Existe evidencia financiera "
            "disponible antes o durante la "
            "activación que la genera."
        )

    duplicate_evidence = (
        occurrences[
            [
                "ticker",
                "reference_date",
                "motif_id",
            ]
        ]
        .duplicated()
        .sum()
    )

    if duplicate_evidence:
        raise RuntimeError(
            "Existen observaciones repetidas "
            "ticker-fecha-motivo."
        )

    validation = {
        "raw_activation_rows":
            int(
                len(activations)
            ),

        "motif_date_occurrence_rows":
            int(
                len(occurrences)
            ),

        "known_outcome_occurrences":
            int(
                occurrences[
                    "target_known"
                ].sum()
            ),

        "unknown_outcome_occurrences":
            int(
                (
                    ~occurrences[
                        "target_known"
                    ]
                ).sum()
            ),

        "semantic_calendar_matches_financial":
            True,

        "one_outcome_per_ticker_date_motif":
            True,

        "final_motif_totals_used":
            False,

        "baseline_read":
            False,
    }

    return (
        occurrences,
        validation,
    )


def classify_motif_state(
    up_count: int,
    down_count: int,
) -> dict[str, Any]:
    support_n = int(
        up_count + down_count
    )

    if support_n == 0:
        return {
            "support_n": 0,
            "direction": 0,
            "consistency": 0.0,
            "confidence": "very_low",
        }

    if up_count > down_count:
        direction = 1

    elif down_count > up_count:
        direction = -1

    else:
        direction = 0

    consistency = float(
        max(
            up_count,
            down_count,
        )
        / support_n
    )

    if (
        support_n >= 8
        and consistency >= 0.75
    ):
        confidence = "high"

    elif (
        support_n >= 5
        and consistency >= 0.65
    ):
        confidence = "medium"

    elif (
        support_n >= 3
        and direction != 0
    ):
        confidence = "low"

    else:
        confidence = "very_low"

    return {
        "support_n":
            support_n,

        "direction":
            direction,

        "consistency":
            consistency,

        "confidence":
            confidence,
    }


def empty_window_features() -> dict[str, float | int]:
    return {
        "episode_count": 0,
        "motif_date_activation_count": 0,
        "unique_motif_count": 0,
        "semantic_recurrent_motif_count": 0,
        "motifs_with_outcome_history": 0,
        "history_coverage_rate": 0.0,
        "high_confidence_count": 0,
        "medium_confidence_count": 0,
        "low_confidence_count": 0,
        "very_low_confidence_count": 0,
        "qualified_pattern_count": 0,
        "qualified_up_count": 0,
        "qualified_down_count": 0,
        "upward_pattern_count": 0,
        "downward_pattern_count": 0,
        "unresolved_pattern_count": 0,
        "net_direction_vote": 0,
        "sum_signed_consistency": 0.0,
        "mean_consistency_known": 0.0,
        "mean_support_n": 0.0,
        "max_support_n": 0,
    }


def aggregate_window(
    active_occurrences: pd.DataFrame,
    motif_state: dict[
        str,
        dict[str, int],
    ],
) -> dict[str, float | int]:
    if active_occurrences.empty:
        return empty_window_features()

    motif_summary = (
        active_occurrences
        .groupby(
            "motif_id",
            sort=True,
            observed=True,
        )
        .agg(
            activation_dates=(
                "reference_date",
                "nunique",
            ),

            episode_count=(
                "episode_count_on_date",
                "sum",
            ),

            semantic_recurrent=(
                "semantic_recurrence_at_activation",
                "max",
            ),
        )
        .reset_index()
    )

    states: list[
        dict[str, Any]
    ] = []

    for motif_id in (
        motif_summary[
            "motif_id"
        ]
        .astype(str)
        .tolist()
    ):
        counts = motif_state.get(
            motif_id,
            {
                "up":
                    0,

                "down":
                    0,
            },
        )

        state = classify_motif_state(
            int(
                counts[
                    "up"
                ]
            ),
            int(
                counts[
                    "down"
                ]
            ),
        )

        state[
            "motif_id"
        ] = motif_id

        states.append(
            state
        )

    state_frame = pd.DataFrame(
        states
    )

    known = state_frame[
        state_frame[
            "support_n"
        ]
        > 0
    ]

    qualified = state_frame[
        state_frame[
            "confidence"
        ].isin(
            [
                "high",
                "medium",
                "low",
            ]
        )
        & state_frame[
            "direction"
        ].ne(0)
    ]

    unique_motif_count = int(
        len(
            motif_summary
        )
    )

    upward_count = int(
        state_frame[
            "direction"
        ]
        .eq(1)
        .sum()
    )

    downward_count = int(
        state_frame[
            "direction"
        ]
        .eq(-1)
        .sum()
    )

    unresolved_count = int(
        state_frame[
            "direction"
        ]
        .eq(0)
        .sum()
    )

    return {
        "episode_count":
            int(
                motif_summary[
                    "episode_count"
                ].sum()
            ),

        "motif_date_activation_count":
            int(
                motif_summary[
                    "activation_dates"
                ].sum()
            ),

        "unique_motif_count":
            unique_motif_count,

        "semantic_recurrent_motif_count":
            int(
                motif_summary[
                    "semantic_recurrent"
                ].sum()
            ),

        "motifs_with_outcome_history":
            int(
                len(
                    known
                )
            ),

        "history_coverage_rate":
            float(
                len(
                    known
                )
                / unique_motif_count
            )
            if unique_motif_count
            else 0.0,

        "high_confidence_count":
            int(
                state_frame[
                    "confidence"
                ]
                .eq("high")
                .sum()
            ),

        "medium_confidence_count":
            int(
                state_frame[
                    "confidence"
                ]
                .eq("medium")
                .sum()
            ),

        "low_confidence_count":
            int(
                state_frame[
                    "confidence"
                ]
                .eq("low")
                .sum()
            ),

        "very_low_confidence_count":
            int(
                state_frame[
                    "confidence"
                ]
                .eq("very_low")
                .sum()
            ),

        "qualified_pattern_count":
            int(
                len(
                    qualified
                )
            ),

        "qualified_up_count":
            int(
                qualified[
                    "direction"
                ]
                .eq(1)
                .sum()
            ),

        "qualified_down_count":
            int(
                qualified[
                    "direction"
                ]
                .eq(-1)
                .sum()
            ),

        "upward_pattern_count":
            upward_count,

        "downward_pattern_count":
            downward_count,

        "unresolved_pattern_count":
            unresolved_count,

        "net_direction_vote":
            int(
                upward_count
                - downward_count
            ),

        "sum_signed_consistency":
            float(
                (
                    state_frame[
                        "direction"
                    ]
                    * state_frame[
                        "consistency"
                    ]
                ).sum()
            ),

        "mean_consistency_known":
            float(
                known[
                    "consistency"
                ].mean()
            )
            if not known.empty
            else 0.0,

        "mean_support_n":
            float(
                state_frame[
                    "support_n"
                ].mean()
            )
            if not state_frame.empty
            else 0.0,

        "max_support_n":
            int(
                state_frame[
                    "support_n"
                ].max()
            )
            if not state_frame.empty
            else 0,
    }


def build_features_for_ticker(
    ticker: str,
    financial_ticker: pd.DataFrame,
    occurrences_ticker: pd.DataFrame,
) -> pd.DataFrame:
    financial_ticker = (
        financial_ticker
        .sort_values(
            "session_index"
        )
        .reset_index(
            drop=True
        )
    )

    occurrences_ticker = (
        occurrences_ticker
        .sort_values(
            [
                "session_index",
                "motif_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    activations_by_session: dict[
        int,
        pd.DataFrame,
    ] = {
        int(session):
            group.copy()
        for session, group in (
            occurrences_ticker.groupby(
                "session_index",
                sort=True,
            )
        )
    }

    evidence_known = occurrences_ticker[
        occurrences_ticker[
            "target_known"
        ]
    ].copy()

    evidence_known[
        "target_session_index"
    ] = evidence_known[
        "target_session_index"
    ].astype(
        np.int64
    )

    evidence_by_session: dict[
        int,
        pd.DataFrame,
    ] = {
        int(session):
            group.copy()
        for session, group in (
            evidence_known.groupby(
                "target_session_index",
                sort=True,
            )
        )
    }

    motif_state: dict[
        str,
        dict[str, int],
    ] = defaultdict(
        lambda: {
            "up":
                0,

            "down":
                0,
        }
    )

    records: list[
        dict[str, Any]
    ] = []

    latest_evidence_session = -1

    for _, calendar_row in (
        financial_ticker.iterrows()
    ):
        current_session = int(
            calendar_row[
                "session_index"
            ]
        )

        current_date = str(
            calendar_row[
                "reference_date"
            ]
        )

        due_evidence = evidence_by_session.get(
            current_session
        )

        if due_evidence is not None:
            for _, evidence_row in (
                due_evidence.iterrows()
            ):
                if (
                    int(
                        evidence_row[
                            "target_session_index"
                        ]
                    )
                    > current_session
                ):
                    raise RuntimeError(
                        "Se intentó aplicar evidencia "
                        "financiera futura."
                    )

                motif_id = str(
                    evidence_row[
                        "motif_id"
                    ]
                )

                target = int(
                    evidence_row[
                        "target_direction_1d"
                    ]
                )

                if target == 1:
                    motif_state[
                        motif_id
                    ][
                        "up"
                    ] += 1

                elif target == 0:
                    motif_state[
                        motif_id
                    ][
                        "down"
                    ] += 1

                else:
                    raise RuntimeError(
                        "Target distinto de 0 o 1 "
                        "durante la actualización."
                    )

            latest_evidence_session = (
                current_session
            )

        record: dict[str, Any] = {
            "ticker":
                ticker,

            "reference_date":
                current_date,

            "session_index":
                current_session,

            "semantic_evidence_through_session_index":
                latest_evidence_session,
        }

        for (
            window_name,
            lag_values,
        ) in WINDOWS.items():
            active_parts: list[
                pd.DataFrame
            ] = []

            for lag in lag_values:
                source_session = (
                    current_session
                    - lag
                )

                source_rows = (
                    activations_by_session.get(
                        source_session
                    )
                )

                if source_rows is not None:
                    active_parts.append(
                        source_rows
                    )

            if active_parts:
                active_window = pd.concat(
                    active_parts,
                    ignore_index=True,
                )

            else:
                active_window = pd.DataFrame(
                    columns=
                        occurrences_ticker.columns
                )

            window_features = aggregate_window(
                active_window,
                motif_state,
            )

            for feature_name in FEATURE_NAMES:
                record[
                    f"sem_{window_name}_"
                    f"{feature_name}"
                ] = window_features[
                    feature_name
                ]

        records.append(
            record
        )

    result = pd.DataFrame(
        records
    )

    if len(result) != len(
        financial_ticker
    ):
        raise RuntimeError(
            f"{ticker}: no se generó una fila "
            "por fecha financiera."
        )

    return result


def build_summary_by_ticker(
    features: pd.DataFrame,
) -> pd.DataFrame:
    records: list[
        dict[str, Any]
    ] = []

    scopes = [
        "GLOBAL",
        *EXPECTED_TICKERS,
    ]

    for scope in scopes:
        if scope == "GLOBAL":
            frame = features

        else:
            frame = features[
                features[
                    "ticker"
                ]
                == scope
            ]

        record: dict[str, Any] = {
            "scope":
                scope,

            "rows":
                int(
                    len(
                        frame
                    )
                ),

            "start_date":
                str(
                    frame[
                        "reference_date"
                    ].min()
                ),

            "end_date":
                str(
                    frame[
                        "reference_date"
                    ].max()
                ),
        }

        for window_name in WINDOWS:
            unique_column = (
                f"sem_{window_name}_"
                "unique_motif_count"
            )

            recurrent_column = (
                f"sem_{window_name}_"
                "semantic_recurrent_motif_count"
            )

            qualified_column = (
                f"sem_{window_name}_"
                "qualified_pattern_count"
            )

            coverage_column = (
                f"sem_{window_name}_"
                "history_coverage_rate"
            )

            record[
                f"{window_name}_rows_with_activity"
            ] = int(
                frame[
                    unique_column
                ]
                .gt(0)
                .sum()
            )

            record[
                f"{window_name}_activity_rate"
            ] = float(
                frame[
                    unique_column
                ]
                .gt(0)
                .mean()
            )

            record[
                f"{window_name}_rows_with_recurrence"
            ] = int(
                frame[
                    recurrent_column
                ]
                .gt(0)
                .sum()
            )

            record[
                f"{window_name}_rows_with_qualified_patterns"
            ] = int(
                frame[
                    qualified_column
                ]
                .gt(0)
                .sum()
            )

            record[
                f"{window_name}_mean_unique_motifs"
            ] = float(
                frame[
                    unique_column
                ].mean()
            )

            record[
                f"{window_name}_mean_history_coverage"
            ] = float(
                frame[
                    coverage_column
                ].mean()
            )

        records.append(
            record
        )

    return pd.DataFrame(
        records
    )


def update_configuration(
    config: dict[str, Any],
    *,
    features_file: Path,
    occurrences_file: Path,
    summary_file: Path,
    manifest_file: Path,
    feature_columns: list[str],
) -> Path:
    timestamp = utc_now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_semantic_"
            f"features_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        backup,
    )

    config[
        "semantic_features"
    ] = {
        "status":
            "completed_and_validated",

        "semantic_run_id":
            SEMANTIC_RUN_ID,

        "feature_file":
            relative(
                features_file
            ),

        "occurrence_evidence_file":
            relative(
                occurrences_file
            ),

        "summary_file":
            relative(
                summary_file
            ),

        "manifest":
            relative(
                manifest_file
            ),

        "rows":
            EXPECTED_FINANCIAL_ROWS,

        "windows": {
            "L1":
                [0],

            "L2_L3":
                [1, 2],

            "L4_L5":
                [3, 4],
        },

        "feature_count":
            len(
                feature_columns
            ),

        "feature_columns":
            feature_columns,

        "confidence_rules": {
            "high":
                (
                    "support_n_at_least_8_and_"
                    "consistency_at_least_0.75"
                ),

            "medium":
                (
                    "support_n_at_least_5_and_"
                    "consistency_at_least_0.65"
                ),

            "low":
                (
                    "support_n_at_least_3_and_"
                    "non_tied_direction"
                ),

            "very_low":
                (
                    "all_remaining_patterns_"
                    "including_ties_and_support_below_3"
                ),
        },

        "outcome_evidence_rule":
            (
                "motif_outcome_used_only_when_"
                "target_date_1d_is_not_after_"
                "current_reference_date"
            ),

        "one_evidence_observation_per":
            "ticker_reference_date_motif",

        "baseline_read":
            False,

        "baseline_results_used":
            False,

        "financial_targets_used_only_as_"
        "historical_motif_evidence":
            True,

        "future_targets_used":
            False,
    }

    config[
        "configuration_status"
    ] = (
        "semantic_features_completed_"
        "hybrid_dataset_pending"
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
            "Ya existe el directorio final "
            "de señales semánticas:\n"
            f"{relative(FINAL_DIRECTORY)}\n"
            "No se sobrescribió."
        )

    if MANIFEST_FILE.exists():
        raise FileExistsError(
            "Ya existe el manifiesto de señales:\n"
            f"{relative(MANIFEST_FILE)}"
        )

    if REPORT_FILE.exists():
        raise FileExistsError(
            "Ya existe el reporte de señales:\n"
            f"{relative(REPORT_FILE)}"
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
            relative(
                backup_staging
            ),
        )

    STAGING_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    print(
        "=== GENERACIÓN DE SEÑALES "
        "SEMÁNTICAS DIARIAS T+1 ==="
    )

    print(
        "Run semántico:",
        SEMANTIC_RUN_ID,
    )

    print(
        "Ventanas:",
        {
            "L1":
                "t",

            "L2-L3":
                "t-1 y t-2",

            "L4-L5":
                "t-3 y t-4",
        },
    )

    print(
        "Cargando calendario y targets "
        "financieros congelados..."
    )

    (
        financial,
        resolved_columns,
        financial_hash,
    ) = load_financial_calendar()

    print(
        "Filas financieras:",
        f"{len(financial):,}",
    )

    print(
        "Columnas resueltas:",
        resolved_columns,
    )

    print(
        "Cargando activaciones semánticas..."
    )

    (
        occurrences,
        occurrence_validation,
    ) = load_activations(
        financial
    )

    print(
        "Activaciones originales:",
        f"{occurrence_validation['raw_activation_rows']:,}",
    )

    print(
        "Ocurrencias únicas ticker-fecha-motivo:",
        f"{occurrence_validation['motif_date_occurrence_rows']:,}",
    )

    print(
        "Ocurrencias con outcome conocido:",
        f"{occurrence_validation['known_outcome_occurrences']:,}",
    )

    print(
        "Generando features cronológicas..."
    )

    ticker_results: list[
        pd.DataFrame
    ] = []

    for ticker in EXPECTED_TICKERS:
        print(
            f"  Procesando {ticker}..."
        )

        ticker_result = (
            build_features_for_ticker(
                ticker,
                financial[
                    financial[
                        "ticker"
                    ]
                    == ticker
                ].copy(),
                occurrences[
                    occurrences[
                        "ticker"
                    ]
                    == ticker
                ].copy(),
            )
        )

        ticker_results.append(
            ticker_result
        )

    features = pd.concat(
        ticker_results,
        ignore_index=True,
    )

    features.sort_values(
        [
            "ticker",
            "session_index",
        ],
        inplace=True,
    )

    features.reset_index(
        drop=True,
        inplace=True,
    )

    if len(features) != EXPECTED_FINANCIAL_ROWS:
        raise RuntimeError(
            "No se generaron las "
            f"{EXPECTED_FINANCIAL_ROWS} filas "
            "esperadas."
        )

    if (
        features[
            [
                "ticker",
                "reference_date",
            ]
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Existen filas duplicadas "
            "ticker-reference_date."
        )

    # Comparación robusta de claves empresa-fecha.
    #
    # No se utiliza DataFrame.equals(), porque ese método también compara
    # los tipos internos de las columnas y puede devolver False aunque
    # los valores de ticker y fecha sean exactamente los mismos.

    financial_keys = financial[
        [
            "ticker",
            "reference_date",
        ]
    ].copy()

    feature_keys = features[
        [
            "ticker",
            "reference_date",
        ]
    ].copy()

    for key_frame in [
        financial_keys,
        feature_keys,
    ]:
        key_frame[
            "ticker"
        ] = (
            key_frame[
                "ticker"
            ]
            .astype("string")
            .str.upper()
            .str.strip()
        )

        normalized_dates = pd.to_datetime(
            key_frame[
                "reference_date"
            ],
            errors="coerce",
        )

        if normalized_dates.isna().any():
            raise RuntimeError(
                "Existen fechas inválidas durante "
                "la comparación de claves."
            )

        key_frame[
            "reference_date"
        ] = normalized_dates.dt.strftime(
            "%Y-%m-%d"
        )

    duplicate_financial_keys = int(
        financial_keys.duplicated().sum()
    )

    duplicate_feature_keys = int(
        feature_keys.duplicated().sum()
    )

    if duplicate_financial_keys:
        raise RuntimeError(
            "El calendario financiero contiene "
            "claves ticker-fecha duplicadas: "
            f"{duplicate_financial_keys}."
        )

    if duplicate_feature_keys:
        raise RuntimeError(
            "Las señales contienen claves "
            "ticker-fecha duplicadas: "
            f"{duplicate_feature_keys}."
        )

    key_comparison = financial_keys.merge(
        feature_keys,
        on=[
            "ticker",
            "reference_date",
        ],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    missing_in_features = key_comparison[
        key_comparison[
            "_merge"
        ]
        == "left_only"
    ][
        [
            "ticker",
            "reference_date",
        ]
    ]

    extra_in_features = key_comparison[
        key_comparison[
            "_merge"
        ]
        == "right_only"
    ][
        [
            "ticker",
            "reference_date",
        ]
    ]

    if (
        not missing_in_features.empty
        or not extra_in_features.empty
    ):
        missing_sample = (
            missing_in_features
            .head(10)
            .to_dict(
                orient="records"
            )
        )

        extra_sample = (
            extra_in_features
            .head(10)
            .to_dict(
                orient="records"
            )
        )

        raise RuntimeError(
            "Las claves ticker-fecha no coinciden "
            "realmente entre el calendario financiero "
            "y las señales. "
            f"Faltantes={len(missing_in_features)}; "
            f"sobrantes={len(extra_in_features)}; "
            f"muestra_faltantes={missing_sample}; "
            f"muestra_sobrantes={extra_sample}."
        )

    print(
        "Claves ticker-fecha validadas:",
        len(
            key_comparison
        ),
    )

    print(
        "Fechas financieras sin señales:",
        len(
            missing_in_features
        ),
    )

    print(
        "Fechas de señales fuera del calendario:",
        len(
            extra_in_features
        ),
    )

    feature_columns = [
        column
        for column in features.columns
        if column.startswith(
            "sem_"
        )
    ]

    expected_feature_count = (
        len(
            WINDOWS
        )
        * len(
            FEATURE_NAMES
        )
    )

    if (
        len(
            feature_columns
        )
        != expected_feature_count
    ):
        raise RuntimeError(
            "Número inesperado de features. "
            f"Esperado={expected_feature_count}; "
            f"encontrado={len(feature_columns)}."
        )

    if (
        features[
            feature_columns
        ]
        .isna()
        .any()
        .any()
    ):
        raise RuntimeError(
            "Existen nulos en las señales "
            "semánticas."
        )

    numeric_values = (
        features[
            feature_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    if (
        ~np.isfinite(
            numeric_values
        )
    ).any():
        raise RuntimeError(
            "Existen valores no finitos "
            "en las señales."
        )

    if (
        features[
            "semantic_evidence_through_session_index"
        ]
        .gt(
            features[
                "session_index"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Existe evidencia financiera futura "
            "en alguna fecha."
        )

    summary_by_ticker = (
        build_summary_by_ticker(
            features
        )
    )

    global_summary_row = (
        summary_by_ticker[
            summary_by_ticker[
                "scope"
            ]
            == "GLOBAL"
        ]
        .iloc[0]
        .to_dict()
    )

    if (
        int(
            global_summary_row[
                "L1_rows_with_activity"
            ]
        )
        <= 0
    ):
        raise RuntimeError(
            "No se generó actividad semántica L1."
        )

    if (
        int(
            global_summary_row[
                "L1_rows_with_qualified_patterns"
            ]
        )
        <= 0
    ):
        raise RuntimeError(
            "No se generaron patrones "
            "calificados en L1."
        )

    occurrences_file = (
        STAGING_DIRECTORY
        / OCCURRENCES_NAME
    )

    features_file = (
        STAGING_DIRECTORY
        / FEATURES_NAME
    )

    summary_by_ticker_file = (
        STAGING_DIRECTORY
        / SUMMARY_BY_TICKER_NAME
    )

    summary_file = (
        STAGING_DIRECTORY
        / SUMMARY_NAME
    )

    atomic_csv_write(
        occurrences_file,
        occurrences,
    )

    atomic_csv_write(
        features_file,
        features,
    )

    atomic_csv_write(
        summary_by_ticker_file,
        summary_by_ticker,
    )

    summary = {
        "artifact":
            "semantic_pattern_features_summary_t1",

        "project_id":
            "thesis_final_t1",

        "semantic_run_id":
            SEMANTIC_RUN_ID,

        "status":
            "completed_and_validated",

        "created_at_utc":
            utc_iso(),

        "coverage": {
            "start_date":
                EXPECTED_START_DATE,

            "end_date":
                EXPECTED_END_DATE,

            "first_evaluation_reference_date":
                FIRST_EVALUATION_REFERENCE_DATE,

            "rows":
                int(
                    len(
                        features
                    )
                ),

            "tickers":
                EXPECTED_TICKERS,
        },

        "windows": {
            "L1":
                [0],

            "L2_L3":
                [1, 2],

            "L4_L5":
                [3, 4],
        },

        "feature_generation": {
            "feature_count":
                int(
                    len(
                        feature_columns
                    )
                ),

            "feature_columns":
                feature_columns,

            "one_row_per_ticker_date":
                True,

            "one_outcome_evidence_per_"
            "ticker_date_motif":
                True,

            "motif_state_calculated_as_of_"
            "each_reference_date":
                True,

            "current_activation_outcome_used_"
            "before_target_date":
                False,

            "final_motif_totals_used":
                False,
        },

        "confidence_rules": {
            "high": {
                "minimum_support":
                    8,

                "minimum_consistency":
                    0.75,
            },

            "medium": {
                "minimum_support":
                    5,

                "minimum_consistency":
                    0.65,
            },

            "low": {
                "minimum_support":
                    3,

                "requires_non_tied_direction":
                    True,
            },

            "very_low": {
                "includes_remaining_patterns":
                    True,
            },
        },

        "occurrence_validation":
            occurrence_validation,

        "global_summary":
            {
                key: (
                    value.item()
                    if hasattr(
                        value,
                        "item",
                    )
                    else value
                )
                for key, value in (
                    global_summary_row.items()
                )
            },

        "methodological_controls": {
            "financial_targets_used_only_as_"
            "historically_available_pattern_"
            "evidence":
                True,

            "future_financial_targets_used":
                False,

            "baseline_read":
                False,

            "baseline_predictions_used":
                False,

            "baseline_errors_used":
                False,

            "description_used":
                False,

            "legacy_semantic_outputs_used":
                False,

            "final_motif_counts_used_as_"
            "historical_features":
                False,

            "predictive_improvement_evaluated":
                False,
        },
    }

    atomic_json_write(
        summary_file,
        summary,
    )

    final_occurrences = (
        FINAL_DIRECTORY
        / OCCURRENCES_NAME
    )

    final_features = (
        FINAL_DIRECTORY
        / FEATURES_NAME
    )

    final_summary_by_ticker = (
        FINAL_DIRECTORY
        / SUMMARY_BY_TICKER_NAME
    )

    final_summary = (
        FINAL_DIRECTORY
        / SUMMARY_NAME
    )

    manifest = {
        "artifact":
            "semantic_pattern_features_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "semantic_run_id":
            SEMANTIC_RUN_ID,

        "status":
            "completed_and_validated",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            utc_iso(),

        "sources": {
            "financial_features": {
                "path":
                    relative(
                        FINANCIAL_FILE
                    ),

                "sha256":
                    financial_hash,

                "rows":
                    EXPECTED_FINANCIAL_ROWS,
            },

            "input_manifest": {
                "path":
                    relative(
                        INPUT_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        INPUT_MANIFEST_FILE
                    ),
            },

            "semantic_construction_manifest": {
                "path":
                    relative(
                        SEMANTIC_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        SEMANTIC_MANIFEST_FILE
                    ),
            },

            "semantic_activations": {
                "path":
                    relative(
                        ACTIVATIONS_FILE
                    ),

                "sha256":
                    sha256_file(
                        ACTIVATIONS_FILE
                    ),

                "rows":
                    EXPECTED_ACTIVATION_ROWS,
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

            "resolved_financial_columns":
                resolved_columns,

            "chronological":
                True,

            "window_lags":
                WINDOWS,

            "feature_count":
                int(
                    len(
                        feature_columns
                    )
                ),
        },

        "summary":
            summary,

        "outputs": {
            "occurrences_with_outcomes": {
                "path":
                    relative(
                        final_occurrences
                    ),

                "sha256":
                    sha256_file(
                        occurrences_file
                    ),
            },

            "daily_features": {
                "path":
                    relative(
                        final_features
                    ),

                "sha256":
                    sha256_file(
                        features_file
                    ),

                "rows":
                    int(
                        len(
                            features
                        )
                    ),

                "feature_count":
                    int(
                        len(
                            feature_columns
                        )
                    ),
            },

            "summary_by_ticker": {
                "path":
                    relative(
                        final_summary_by_ticker
                    ),

                "sha256":
                    sha256_file(
                        summary_by_ticker_file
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
        },

        "methodological_controls":
            summary[
                "methodological_controls"
            ],
    }

    atomic_json_write(
        STAGING_DIRECTORY
        / MANIFEST_FILE.name,
        manifest,
    )

    STAGING_DIRECTORY.rename(
        FINAL_DIRECTORY
    )

    final_manifest_staged = (
        FINAL_DIRECTORY
        / MANIFEST_FILE.name
    )

    shutil.move(
        str(
            final_manifest_staged
        ),
        str(
            MANIFEST_FILE
        ),
    )

    report_lines = [
        "SEÑALES SEMÁNTICAS DIARIAS T+1",
        "",
        f"Run semántico: {SEMANTIC_RUN_ID}",
        (
            f"Cobertura: {EXPECTED_START_DATE} "
            f"→ {EXPECTED_END_DATE}"
        ),
        (
            f"Filas: {len(features):,}"
        ),
        (
            f"Features semánticas: "
            f"{len(feature_columns)}"
        ),
        "",
        "VENTANAS",
        "L1: jornada t",
        "L2-L3: jornadas t-1 y t-2",
        "L4-L5: jornadas t-3 y t-4",
        "",
        "COBERTURA",
        (
            "L1 filas con actividad: "
            f"{global_summary_row['L1_rows_with_activity']}"
        ),
        (
            "L1 filas con recurrencia: "
            f"{global_summary_row['L1_rows_with_recurrence']}"
        ),
        (
            "L1 filas con patrones calificados: "
            f"{global_summary_row['L1_rows_with_qualified_patterns']}"
        ),
        (
            "L2-L3 filas con actividad: "
            f"{global_summary_row['L23_rows_with_activity']}"
        ),
        (
            "L4-L5 filas con actividad: "
            f"{global_summary_row['L45_rows_with_activity']}"
        ),
        "",
        "CONTROLES",
        "Una fila por empresa-fecha: True",
        "Nulos en features: 0",
        "Valores no finitos: 0",
        (
            "Outcome de cada motivo utilizado "
            "solo desde target_date_1d: True"
        ),
        "Información futura utilizada: False",
        "Baseline leído: False",
        "Errores del baseline utilizados: False",
        "description utilizada: False",
        "Conteos finales de motivo usados como feature: False",
        "",
        "Estado: COMPLETADO Y VALIDADO",
    ]

    temporary_report = REPORT_FILE.with_name(
        REPORT_FILE.name + ".tmp"
    )

    temporary_report.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_report.replace(
        REPORT_FILE
    )

    backup = update_configuration(
        config,
        features_file=
            final_features,
        occurrences_file=
            final_occurrences,
        summary_file=
            final_summary,
        manifest_file=
            MANIFEST_FILE,
        feature_columns=
            feature_columns,
    )

    print("")
    print(
        "=== SEÑALES SEMÁNTICAS "
        "DIARIAS T+1 VALIDADAS ==="
    )

    print(
        "Filas generadas:",
        f"{len(features):,}",
    )

    print(
        "Tickers:",
        sorted(
            features[
                "ticker"
            ]
            .unique()
            .tolist()
        ),
    )

    print(
        "Fecha inicial:",
        features[
            "reference_date"
        ].min(),
    )

    print(
        "Fecha final:",
        features[
            "reference_date"
        ].max(),
    )

    print(
        "Número de features semánticas:",
        len(
            feature_columns
        ),
    )

    print(
        "L1 filas con actividad:",
        int(
            global_summary_row[
                "L1_rows_with_activity"
            ]
        ),
    )

    print(
        "L1 filas con recurrencia:",
        int(
            global_summary_row[
                "L1_rows_with_recurrence"
            ]
        ),
    )

    print(
        "L1 filas con patrones calificados:",
        int(
            global_summary_row[
                "L1_rows_with_qualified_patterns"
            ]
        ),
    )

    print(
        "L2-L3 filas con actividad:",
        int(
            global_summary_row[
                "L23_rows_with_activity"
            ]
        ),
    )

    print(
        "L4-L5 filas con actividad:",
        int(
            global_summary_row[
                "L45_rows_with_activity"
            ]
        ),
    )

    print(
        "Ocurrencias ticker-fecha-motivo:",
        occurrence_validation[
            "motif_date_occurrence_rows"
        ],
    )

    print(
        "Ocurrencias con outcome conocido:",
        occurrence_validation[
            "known_outcome_occurrences"
        ],
    )

    print(
        "Filas duplicadas ticker-fecha:",
        int(
            features[
                [
                    "ticker",
                    "reference_date",
                ]
            ]
            .duplicated()
            .sum()
        ),
    )

    print(
        "Nulos en features:",
        int(
            features[
                feature_columns
            ]
            .isna()
            .sum()
            .sum()
        ),
    )

    print(
        "Evidencia futura utilizada:",
        False,
    )

    print(
        "Baseline leído:",
        False,
    )

    print(
        "Archivo de features:",
        relative(
            final_features
        ),
    )

    print(
        "Manifiesto:",
        relative(
            MANIFEST_FILE
        ),
    )

    print(
        "SHA-256 del manifiesto:",
        sha256_file(
            MANIFEST_FILE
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
        "OK: señales L1, L2-L3 y L4-L5 "
        "listas para construir el dataset híbrido."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO AL GENERAR "
            "LAS SEÑALES SEMÁNTICAS"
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
            "No se modificó el baseline."
        )

        print(
            "No se sobrescribieron resultados "
            "validados anteriores."
        )

        sys.exit(1)
