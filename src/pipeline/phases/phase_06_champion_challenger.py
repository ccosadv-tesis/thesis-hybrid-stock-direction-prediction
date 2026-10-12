#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


# =============================================================================
# RUTAS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

STATE_DIR = (
    ROOT
    / "data/runtime"
)

MANIFEST_DIR = (
    ROOT
    / "manifests/runtime"
)

BACKUP_DIR = (
    ROOT
    / "data/runtime/backups"
)

PREDICTOR_FILE = (
    ROOT
    / "src/pipeline/phases"
    / "phase_07_hybrid_prediction.py"
)

FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

BASELINE_FILE = (
    STATE_DIR
    / "baseline_predictions_operational_t1.csv"
)

PRIMARY_HISTORY_FILE = (
    STATE_DIR
    / "hybrid_predictions_operational_t1.csv"
)

CHAMPION_STATE_FILE = (
    STATE_DIR
    / "champion_challenger_state_t1.json"
)

SHADOW_PREDICTIONS_FILE = (
    STATE_DIR
    / "challenger_predictions_operational_t1.csv.gz"
)

SHADOW_EVIDENCE_FILE = (
    STATE_DIR
    / "challenger_episode_evidence_operational_t1.csv.gz"
)

REVIEW_HISTORY_FILE = (
    STATE_DIR
    / "champion_review_history_t1.csv"
)

REVIEW_METRICS_FILE = (
    STATE_DIR
    / "champion_review_metrics_t1.csv.gz"
)

MANIFEST_FILE = (
    MANIFEST_DIR
    / "champion_challenger_manifest_t1.json"
)


# =============================================================================
# CONTRATO OPERACIONAL CERRADO
# =============================================================================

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

EXPECTED_TICKER_SET = set(
    EXPECTED_TICKERS
)

K_VALUES = [
    1,
    3,
    5,
    10,
    20,
]

ALPHA_VALUES = [
    0.50,
    0.70,
    0.85,
]

SEMANTIC_POOL = 200
WORKERS = 4

INITIAL_CHAMPION = "K05_A70"
SCIENTIFIC_CONFIGURATION = "K20_A70"

OPERATIONAL_START = pd.Timestamp(
    "2026-08-10"
)

REVIEW_EVERY_MARKET_SESSIONS = 20


# =============================================================================
# UTILIDADES
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def config_id(
    k: int,
    alpha: float,
) -> str:
    return (
        f"K{k:02d}_A"
        f"{int(round(alpha * 100)):02d}"
    )


CONFIGS = [
    {
        "config_id":
            config_id(
                k,
                alpha,
            ),

        "k":
            int(k),

        "alpha_semantic":
            float(alpha),

        "alpha_financial":
            float(
                1.0
                - alpha
            ),
    }
    for alpha in ALPHA_VALUES
    for k in K_VALUES
]

CONFIG_IDS = [
    item[
        "config_id"
    ]
    for item in CONFIGS
]

CONFIG_BY_ID = {
    item[
        "config_id"
    ]:
        item
    for item in CONFIGS
}


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:

        for block in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                block
            )

    return digest.hexdigest()


def parse_date(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series
        .astype("string")
        .str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()


def atomic_csv(
    frame: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name
        + ".tmp"
    )

    compression = None

    if path.name.endswith(
        ".csv.gz"
    ):
        compression = {
            "method":
                "gzip",

            "compresslevel":
                6,

            "mtime":
                0,
        }

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression=compression,
    )

    os.replace(
        temporary,
        path,
    )


def atomic_json(
    payload: dict,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name
        + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(
        temporary,
        path,
    )


def backup_file(
    path: Path,
    stamp: str,
) -> None:

    if not path.exists():
        return

    destination_dir = (
        BACKUP_DIR
        / (
            "before_champion_challenger_"
            + stamp
        )
    )

    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        path,
        destination_dir
        / path.name,
    )


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:

    missing = sorted(
        set(
            columns
        )
        - set(
            frame.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"{label}: faltan columnas "
            f"{missing}"
        )


def import_predictor():

    if not PREDICTOR_FILE.exists():
        raise FileNotFoundError(
            PREDICTOR_FILE
        )

    spec = (
        importlib.util
        .spec_from_file_location(
            "operational_hybrid_predictor_t1",
            PREDICTOR_FILE,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "No se pudo cargar el "
            "predictor operacional."
        )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


# =============================================================================
# ESTADO CHAMPION–CHALLENGER
# =============================================================================

def initial_state() -> dict:

    return {
        "artifact":
            "champion_challenger_operational_state_t1",

        "status":
            "validated_operational_state",

        "created_at_utc":
            utc_now(),

        "updated_at_utc":
            utc_now(),

        "operational_start":
            OPERATIONAL_START.strftime(
                "%Y-%m-%d"
            ),

        "initial_champion":
            INITIAL_CHAMPION,

        "current_champion":
            INITIAL_CHAMPION,

        "current_champion_effective_from":
            OPERATIONAL_START.strftime(
                "%Y-%m-%d"
            ),

        "scientific_configuration":
            SCIENTIFIC_CONFIGURATION,

        "candidate_configurations":
            CONFIG_IDS,

        "candidate_configuration_count":
            len(
                CONFIG_IDS
            ),

        "review_every_market_sessions":
            REVIEW_EVERY_MARKET_SESSIONS,

        "selection_primary_metric":
            "balanced_accuracy",

        "selection_tiebreakers": [
            "f1",
            "accuracy",
            "config_id",
        ],

        "selection_evidence":
            (
                "cumulative_resolved_"
                "operational_outcomes_"
                "since_2026-08-10"
            ),

        "last_review_date":
            None,

        "last_review_resolved_session_count":
            0,

        "review_count":
            0,

        "next_review_at_resolved_session_count":
            REVIEW_EVERY_MARKET_SESSIONS,

        "pending_champion":
            None,

        "pending_effective_after_reference_date":
            None,

        "future_information_used":
            False,

        "retroactive_predictions_modified":
            False,

        "scientific_history_modified":
            False,
    }


def load_state() -> dict:

    if not CHAMPION_STATE_FILE.exists():
        return initial_state()

    state = json.loads(
        CHAMPION_STATE_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        state.get(
            "artifact"
        )
        !=
        "champion_challenger_operational_state_t1"
    ):
        raise RuntimeError(
            "Artifact inesperado en "
            "champion_challenger_state_t1.json."
        )

    if (
        state.get(
            "status"
        )
        != "validated_operational_state"
    ):
        raise RuntimeError(
            "Estado champion–challenger "
            "no validado."
        )

    if (
        state.get(
            "initial_champion"
        )
        != INITIAL_CHAMPION
    ):
        raise RuntimeError(
            "Champion inicial inesperado."
        )

    if (
        state.get(
            "scientific_configuration"
        )
        != SCIENTIFIC_CONFIGURATION
    ):
        raise RuntimeError(
            "Configuración científica "
            "inesperada."
        )

    if (
        state.get(
            "candidate_configurations"
        )
        != CONFIG_IDS
    ):
        raise RuntimeError(
            "La cuadrícula champion–challenger "
            "cambió."
        )

    if int(
        state.get(
            "review_every_market_sessions",
            -1,
        )
    ) != REVIEW_EVERY_MARKET_SESSIONS:
        raise RuntimeError(
            "Frecuencia de revisión "
            "inesperada."
        )

    current = str(
        state.get(
            "current_champion",
            ""
        )
    )

    if current not in CONFIG_BY_ID:
        raise RuntimeError(
            "Champion actual fuera "
            "de la cuadrícula aprobada."
        )

    pending = state.get(
        "pending_champion"
    )

    if (
        pending is not None
        and pending not in CONFIG_BY_ID
    ):
        raise RuntimeError(
            "Pending champion fuera "
            "de la cuadrícula aprobada."
        )

    if (
        state.get(
            "future_information_used"
        )
        is not False
    ):
        raise RuntimeError(
            "El estado declara uso "
            "de información futura."
        )

    if (
        state.get(
            "retroactive_predictions_modified"
        )
        is not False
    ):
        raise RuntimeError(
            "El estado declara "
            "reescritura retrospectiva."
        )

    return state


# =============================================================================
# BASELINE Y CALENDARIO
# =============================================================================

def load_baseline_full() -> pd.DataFrame:

    if not BASELINE_FILE.exists():
        raise FileNotFoundError(
            BASELINE_FILE
        )

    frame = pd.read_csv(
        BASELINE_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        [
            "ticker",
            "reference_date",
            "y_pred_direction",
            "probability_up",
        ],
        "baseline_predictions_operational_t1",
    )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame[
        "reference_date"
    ] = parse_date(
        frame[
            "reference_date"
        ]
    )

    frame[
        "y_pred_direction"
    ] = pd.to_numeric(
        frame[
            "y_pred_direction"
        ],
        errors="raise",
    ).astype(int)

    frame[
        "probability_up"
    ] = pd.to_numeric(
        frame[
            "probability_up"
        ],
        errors="coerce",
    )

    frame = frame.loc[
        frame[
            "reference_date"
        ].ge(
            OPERATIONAL_START
        )
    ].copy()

    if frame.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Baseline operacional "
            "duplicado ticker-fecha."
        )

    if (
        ~frame[
            "y_pred_direction"
        ].isin(
            [
                0,
                1,
            ]
        )
    ).any():

        raise RuntimeError(
            "Baseline contiene "
            "direcciones no binarias."
        )

    return (
        frame
        .sort_values(
            [
                "reference_date",
                "ticker",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def validate_market_calendar(
    fin: pd.DataFrame,
    baseline: pd.DataFrame,
) -> list[pd.Timestamp]:

    market = (
        fin.loc[
            fin[
                "date"
            ].ge(
                OPERATIONAL_START
            ),
            [
                "ticker",
                "date",
            ],
        ]
        .drop_duplicates()
    )

    if market.empty:
        raise RuntimeError(
            "No existen sesiones "
            "operacionales desde 2026-08-10."
        )

    coverage = (
        market.groupby(
            "date"
        )[
            "ticker"
        ]
        .nunique()
    )

    bad = coverage.loc[
        coverage.ne(
            len(
                EXPECTED_TICKERS
            )
        )
    ]

    if not bad.empty:
        raise RuntimeError(
            "Calendario financiero incompleto "
            f"para {len(bad)} sesiones."
        )

    sessions = sorted(
        pd.Timestamp(
            value
        )
        for value
        in coverage.index
    )

    baseline_coverage = (
        baseline.groupby(
            "reference_date"
        )[
            "ticker"
        ]
        .nunique()
    )

    for session in sessions:

        if int(
            baseline_coverage.get(
                session,
                0,
            )
        ) != len(
            EXPECTED_TICKERS
        ):

            raise RuntimeError(
                "Baseline incompleto para "
                f"{session.date()}."
            )

    return sessions


# =============================================================================
# SHADOW HISTORY
# =============================================================================

def empty_shadow() -> pd.DataFrame:

    return pd.DataFrame(
        columns=[
            "ticker",
            "reference_date",
            "config_id",
            "k",
            "alpha_semantic",
            "alpha_financial",
            "semantic_pool",
            "baseline_predicted_direction",
            "baseline_probability_up",
            "semantic_prediction",
            "has_semantic_direction",
            "semantic_used",
            "semantic_score",
            "selected_confidence",
            "episode_count",
            "maximum_effective_support",
            "maximum_consistency",
            "mean_semantic_similarity",
            "mean_financial_similarity",
            "mean_combined_similarity",
            "final_predicted_direction",
            "decision_source",
            "actual_direction",
            "actual_return",
            "outcome_known_date",
            "outcome_status",
            "prediction_created_at_utc",
            "generation_mode",
            "future_information_used",
        ]
    )


def load_shadow() -> pd.DataFrame:

    if not SHADOW_PREDICTIONS_FILE.exists():
        return empty_shadow()

    frame = pd.read_csv(
        SHADOW_PREDICTIONS_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        [
            "ticker",
            "reference_date",
            "config_id",
            "final_predicted_direction",
            "actual_direction",
            "outcome_known_date",
        ],
        "challenger_predictions_operational_t1",
    )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame[
        "reference_date"
    ] = parse_date(
        frame[
            "reference_date"
        ]
    )

    frame[
        "outcome_known_date"
    ] = pd.to_datetime(
        frame[
            "outcome_known_date"
        ],
        errors="coerce",
    ).dt.normalize()

    unknown_configs = sorted(
        set(
            frame[
                "config_id"
            ].astype(str)
        )
        - set(
            CONFIG_IDS
        )
    )

    if unknown_configs:
        raise RuntimeError(
            "Shadow history contiene "
            "configs desconocidas: "
            f"{unknown_configs}"
        )

    if frame.duplicated(
        [
            "config_id",
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Shadow history duplicada "
            "config-ticker-fecha."
        )

    grouped = (
        frame.groupby(
            [
                "config_id",
                "reference_date",
            ]
        )
        .size()
    )

    partial = grouped.loc[
        grouped.ne(
            len(
                EXPECTED_TICKERS
            )
        )
    ]

    if not partial.empty:
        raise RuntimeError(
            "Shadow history contiene "
            "bloques parciales."
        )

    if (
        "future_information_used"
        in frame.columns
    ):

        future_used = (
            frame[
                "future_information_used"
            ]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                    "y",
                ]
            )
        )

        if future_used.any():
            raise RuntimeError(
                "Shadow history declara "
                "uso de información futura."
            )

    return (
        frame
        .sort_values(
            [
                "reference_date",
                "config_id",
                "ticker",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def resolve_shadow_outcomes(
    shadow: pd.DataFrame,
    fin: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:

    if shadow.empty:
        return (
            shadow,
            0,
        )

    result = shadow.copy()

    outcome_map = (
        fin[
            [
                "ticker",
                "date",
                "target_direction_1d",
                "target_return_1d",
                "outcome_known_date",
            ]
        ]
        .rename(
            columns={
                "date":
                    "reference_date",

                "target_direction_1d":
                    "_resolved_direction",

                "target_return_1d":
                    "_resolved_return",

                "outcome_known_date":
                    "_resolved_known_date",
            }
        )
    )

    result = result.merge(
        outcome_map,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="many_to_one",
    )

    newly_resolved = 0

    for (
        old_column,
        resolved_column,
    ) in [
        (
            "actual_direction",
            "_resolved_direction",
        ),
        (
            "actual_return",
            "_resolved_return",
        ),
    ]:

        if old_column not in result.columns:
            result[
                old_column
            ] = np.nan

        old = pd.to_numeric(
            result[
                old_column
            ],
            errors="coerce",
        )

        resolved = pd.to_numeric(
            result[
                resolved_column
            ],
            errors="coerce",
        )

        conflict = (
            old.notna()
            & resolved.notna()
            & (
                old
                - resolved
            ).abs().gt(
                1e-12
            )
        )

        if conflict.any():
            raise RuntimeError(
                "Outcome shadow ya resuelto "
                f"cambió en {old_column}: "
                f"{int(conflict.sum())}"
            )

        if (
            old_column
            == "actual_direction"
        ):
            newly_resolved = int(
                (
                    old.isna()
                    & resolved.notna()
                ).sum()
            )

        result[
            old_column
        ] = old.where(
            old.notna(),
            resolved,
        )

    existing_known = pd.to_datetime(
        result[
            "outcome_known_date"
        ],
        errors="coerce",
    ).dt.normalize()

    resolved_known = pd.to_datetime(
        result[
            "_resolved_known_date"
        ],
        errors="coerce",
    ).dt.normalize()

    known_conflict = (
        existing_known.notna()
        & resolved_known.notna()
        & existing_known.ne(
            resolved_known
        )
    )

    if known_conflict.any():
        raise RuntimeError(
            "outcome_known_date "
            "shadow cambió."
        )

    result[
        "outcome_known_date"
    ] = existing_known.where(
        existing_known.notna(),
        resolved_known,
    )

    result[
        "outcome_status"
    ] = np.where(
        pd.to_numeric(
            result[
                "actual_direction"
            ],
            errors="coerce",
        ).isin(
            [
                0,
                1,
            ]
        ),
        "RESOLVED",
        "PENDING_T1",
    )

    result.drop(
        columns=[
            "_resolved_direction",
            "_resolved_return",
            "_resolved_known_date",
        ],
        inplace=True,
    )

    return (
        result
        .sort_values(
            [
                "reference_date",
                "config_id",
                "ticker",
            ]
        )
        .reset_index(
            drop=True
        ),
        newly_resolved,
    )


# =============================================================================
# PREDICCIÓN SHADOW
# =============================================================================

def build_shadow_block(
    *,
    predictor,
    occ: pd.DataFrame,
    embeddings: np.ndarray,
    fin: pd.DataFrame,
    baseline: pd.DataFrame,
    query_date: pd.Timestamp,
    config: dict,
    generation_mode: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:

    # El algoritmo existente usa estas variables globales.
    # Las cambiamos por configuración, una configuración
    # completa cada vez. No alteramos el archivo fuente.
    predictor.CHAMPION_CONFIG_ID = (
        config[
            "config_id"
        ]
    )

    predictor.K = int(
        config[
            "k"
        ]
    )

    predictor.ALPHA = float(
        config[
            "alpha_semantic"
        ]
    )

    predictor.FINANCIAL_WEIGHT = float(
        config[
            "alpha_financial"
        ]
    )

    predictor.SEMANTIC_POOL = (
        SEMANTIC_POOL
    )

    records_nested = Parallel(
        n_jobs=WORKERS,
        prefer="threads",
    )(
        delayed(
            predictor.predict_ticker
        )(
            ticker,
            occ.loc[
                occ[
                    "ticker"
                ].eq(
                    ticker
                )
            ].copy(),
            embeddings,
            query_date,
        )
        for ticker
        in EXPECTED_TICKERS
    )

    records = [
        item
        for group
        in records_nested
        for item
        in group
    ]

    evidence = pd.DataFrame(
        records
    )

    if evidence.empty:

        daily = pd.DataFrame(
            columns=[
                "ticker",
                "reference_date",
                "config_id",
                "semantic_prediction",
                "has_semantic_direction",
                "semantic_score",
                "selected_confidence",
                "episode_count",
                "maximum_effective_support",
                "maximum_consistency",
                "mean_semantic_similarity",
                "mean_financial_similarity",
                "mean_combined_similarity",
            ]
        )

    else:

        daily = (
            predictor
            .aggregate_daily(
                evidence
            )
        )

    base = (
        baseline.loc[
            baseline[
                "reference_date"
            ].eq(
                query_date
            ),
            [
                "ticker",
                "reference_date",
                "y_pred_direction",
                "probability_up",
            ],
        ]
        .rename(
            columns={
                "y_pred_direction":
                    "baseline_predicted_direction",

                "probability_up":
                    "baseline_probability_up",
            }
        )
        .copy()
    )

    if len(
        base
    ) != len(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Baseline no contiene "
            "10 filas para "
            f"{query_date.date()}."
        )

    current = base.merge(
        daily.drop(
            columns=[
                "config_id",
            ],
            errors="ignore",
        ),
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    if (
        "has_semantic_direction"
        not in current.columns
    ):
        current[
            "has_semantic_direction"
        ] = False

    current[
        "has_semantic_direction"
    ] = (
        current[
            "has_semantic_direction"
        ]
        .fillna(False)
        .astype(bool)
    )

    if (
        "semantic_prediction"
        not in current.columns
    ):
        current[
            "semantic_prediction"
        ] = np.nan

    current[
        "semantic_prediction"
    ] = pd.to_numeric(
        current[
            "semantic_prediction"
        ],
        errors="coerce",
    )

    semantic_defaults = {
        "semantic_score":
            np.nan,

        "selected_confidence":
            pd.NA,

        "episode_count":
            0,

        "maximum_effective_support":
            np.nan,

        "maximum_consistency":
            np.nan,

        "mean_semantic_similarity":
            np.nan,

        "mean_financial_similarity":
            np.nan,

        "mean_combined_similarity":
            np.nan,
    }

    for (
        column,
        default_value,
    ) in semantic_defaults.items():

        if column not in current.columns:
            current[
                column
            ] = default_value

    current[
        "episode_count"
    ] = (
        pd.to_numeric(
            current[
                "episode_count"
            ],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    current[
        "semantic_used"
    ] = (
        current[
            "has_semantic_direction"
        ]
        & current[
            "semantic_prediction"
        ].isin(
            [
                0,
                1,
            ]
        )
    )

    current[
        "final_predicted_direction"
    ] = np.where(
        current[
            "semantic_used"
        ],
        current[
            "semantic_prediction"
        ],
        current[
            "baseline_predicted_direction"
        ],
    ).astype(int)

    current[
        "config_id"
    ] = config[
        "config_id"
    ]

    current[
        "k"
    ] = int(
        config[
            "k"
        ]
    )

    current[
        "alpha_semantic"
    ] = float(
        config[
            "alpha_semantic"
        ]
    )

    current[
        "alpha_financial"
    ] = float(
        config[
            "alpha_financial"
        ]
    )

    current[
        "semantic_pool"
    ] = SEMANTIC_POOL

    current[
        "decision_source"
    ] = np.where(
        current[
            "semantic_used"
        ],
        config[
            "config_id"
        ],
        "BASELINE_FALLBACK",
    )

    outcome = (
        fin.loc[
            fin[
                "date"
            ].eq(
                query_date
            ),
            [
                "ticker",
                "date",
                "target_direction_1d",
                "target_return_1d",
                "outcome_known_date",
            ],
        ]
        .rename(
            columns={
                "date":
                    "reference_date",

                "target_direction_1d":
                    "actual_direction",

                "target_return_1d":
                    "actual_return",
            }
        )
    )

    current = current.merge(
        outcome,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    current[
        "outcome_status"
    ] = np.where(
        pd.to_numeric(
            current[
                "actual_direction"
            ],
            errors="coerce",
        ).isin(
            [
                0,
                1,
            ]
        ),
        "RESOLVED",
        "PENDING_T1",
    )

    current[
        "prediction_created_at_utc"
    ] = utc_now()

    current[
        "generation_mode"
    ] = generation_mode

    current[
        "future_information_used"
    ] = False

    if len(
        current
    ) != len(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Shadow block no contiene "
            "10 filas."
        )

    if set(
        current[
            "ticker"
        ]
    ) != EXPECTED_TICKER_SET:
        raise RuntimeError(
            "Shadow block no contiene "
            "los 10 tickers."
        )

    if (
        ~current[
            "final_predicted_direction"
        ].isin(
            [
                0,
                1,
            ]
        )
    ).any():
        raise RuntimeError(
            "Shadow block contiene "
            "predicción final no binaria."
        )

    if not current[
        "reference_date"
    ].eq(
        query_date
    ).all():
        raise RuntimeError(
            "Shadow block contiene "
            "fecha inesperada."
        )

    if not evidence.empty:

        evidence = (
            evidence.copy()
        )

        evidence.rename(
            columns={
                "date":
                    "reference_date",
            },
            inplace=True,
        )

        evidence[
            "prediction_created_at_utc"
        ] = utc_now()

        evidence[
            "generation_mode"
        ] = generation_mode

        evidence[
            "future_information_used"
        ] = False

    return (
        current,
        evidence,
    )


# =============================================================================
# MÉTRICAS
# =============================================================================

def metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict:

    true = pd.to_numeric(
        y_true,
        errors="coerce",
    )

    pred = pd.to_numeric(
        y_pred,
        errors="coerce",
    )

    valid = (
        true.isin(
            [
                0,
                1,
            ]
        )
        & pred.isin(
            [
                0,
                1,
            ]
        )
    )

    true = (
        true.loc[
            valid
        ]
        .astype(int)
    )

    pred = (
        pred.loc[
            valid
        ]
        .astype(int)
    )

    if len(
        true
    ) == 0:

        return {
            "rows":
                0,

            "accuracy":
                np.nan,

            "precision":
                np.nan,

            "recall":
                np.nan,

            "f1":
                np.nan,

            "balanced_accuracy":
                np.nan,

            "tp":
                0,

            "tn":
                0,

            "fp":
                0,

            "fn":
                0,
        }

    tp = int(
        (
            (true == 1)
            & (pred == 1)
        ).sum()
    )

    tn = int(
        (
            (true == 0)
            & (pred == 0)
        ).sum()
    )

    fp = int(
        (
            (true == 0)
            & (pred == 1)
        ).sum()
    )

    fn = int(
        (
            (true == 1)
            & (pred == 0)
        ).sum()
    )

    accuracy = (
        (tp + tn)
        / len(
            true
        )
    )

    precision = (
        tp
        / (
            tp
            + fp
        )
        if (
            tp
            + fp
        )
        else 0.0
    )

    recall = (
        tp
        / (
            tp
            + fn
        )
        if (
            tp
            + fn
        )
        else 0.0
    )

    recall_down = (
        tn
        / (
            tn
            + fp
        )
        if (
            tn
            + fp
        )
        else np.nan
    )

    f1 = (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
        )
        if (
            precision
            + recall
        )
        else 0.0
    )

    balanced_accuracy = (
        (
            recall
            + recall_down
        )
        / 2.0
        if np.isfinite(
            recall_down
        )
        else np.nan
    )

    return {
        "rows":
            int(
                len(
                    true
                )
            ),

        "accuracy":
            float(
                accuracy
            ),

        "precision":
            float(
                precision
            ),

        "recall":
            float(
                recall
            ),

        "f1":
            float(
                f1
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy
            ),

        "tp":
            tp,

        "tn":
            tn,

        "fp":
            fp,

        "fn":
            fn,
    }


# =============================================================================
# REVISIÓN
# =============================================================================

def resolved_session_dates(
    shadow: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> list[pd.Timestamp]:

    reference = shadow.loc[
        shadow[
            "config_id"
        ].eq(
            INITIAL_CHAMPION
        )
    ].copy()

    reference[
        "actual_direction"
    ] = pd.to_numeric(
        reference[
            "actual_direction"
        ],
        errors="coerce",
    )

    reference[
        "outcome_known_date"
    ] = pd.to_datetime(
        reference[
            "outcome_known_date"
        ],
        errors="coerce",
    ).dt.normalize()

    valid = reference.loc[
        reference[
            "actual_direction"
        ].isin(
            [
                0,
                1,
            ]
        )
        & reference[
            "outcome_known_date"
        ].notna()
        & reference[
            "outcome_known_date"
        ].le(
            as_of_date
        )
    ].copy()

    counts = (
        valid.groupby(
            "reference_date"
        )[
            "ticker"
        ]
        .nunique()
    )

    incomplete = counts.loc[
        counts.ne(
            len(
                EXPECTED_TICKERS
            )
        )
    ]

    if not incomplete.empty:
        raise RuntimeError(
            "Hay sesiones resueltas "
            "incompletas."
        )

    return sorted(
        pd.Timestamp(
            value
        )
        for value
        in counts.index
    )


def build_review_ranking(
    shadow: pd.DataFrame,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:

    eligible = shadow.copy()

    eligible[
        "actual_direction"
    ] = pd.to_numeric(
        eligible[
            "actual_direction"
        ],
        errors="coerce",
    )

    eligible[
        "final_predicted_direction"
    ] = pd.to_numeric(
        eligible[
            "final_predicted_direction"
        ],
        errors="coerce",
    )

    eligible[
        "outcome_known_date"
    ] = pd.to_datetime(
        eligible[
            "outcome_known_date"
        ],
        errors="coerce",
    ).dt.normalize()

    eligible = eligible.loc[
        eligible[
            "reference_date"
        ].ge(
            OPERATIONAL_START
        )
        & eligible[
            "actual_direction"
        ].isin(
            [
                0,
                1,
            ]
        )
        & eligible[
            "outcome_known_date"
        ].notna()
        & eligible[
            "outcome_known_date"
        ].le(
            as_of_date
        )
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No hay outcomes "
            "resueltos para revisión."
        )

    key_counts = (
        eligible.groupby(
            [
                "ticker",
                "reference_date",
            ]
        )[
            "config_id"
        ]
        .nunique()
    )

    if not (
        key_counts
        == len(
            CONFIG_IDS
        )
    ).all():

        raise RuntimeError(
            "La revisión no contiene "
            "las 15 configuraciones sobre "
            "las mismas empresa-fecha."
        )

    actual_consistency = (
        eligible.groupby(
            [
                "ticker",
                "reference_date",
            ]
        )[
            "actual_direction"
        ]
        .nunique()
    )

    if (
        actual_consistency
        > 1
    ).any():

        raise RuntimeError(
            "Actual direction inconsistente "
            "entre challengers."
        )

    rows = []

    for cid in CONFIG_IDS:

        block = eligible.loc[
            eligible[
                "config_id"
            ].eq(
                cid
            )
        ]

        bundle = metrics(
            block[
                "actual_direction"
            ],
            block[
                "final_predicted_direction"
            ],
        )

        cfg = CONFIG_BY_ID[
            cid
        ]

        rows.append(
            {
                "config_id":
                    cid,

                "k":
                    cfg[
                        "k"
                    ],

                "alpha_semantic":
                    cfg[
                        "alpha_semantic"
                    ],

                "alpha_financial":
                    cfg[
                        "alpha_financial"
                    ],

                **bundle,
            }
        )

    ranking = pd.DataFrame(
        rows
    )

    ranking.sort_values(
        [
            "balanced_accuracy",
            "f1",
            "accuracy",
            "config_id",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
        na_position="last",
        inplace=True,
        kind="stable",
    )

    ranking.reset_index(
        drop=True,
        inplace=True,
    )

    ranking[
        "rank"
    ] = np.arange(
        1,
        len(
            ranking
        )
        + 1,
        dtype=int,
    )

    return ranking


# =============================================================================
# PRIMARY HISTORY — SOLO PARA PROTEGER PREDICCIONES YA EMITIDAS
# =============================================================================

def latest_primary_date():

    if not PRIMARY_HISTORY_FILE.exists():
        return pd.NaT

    frame = pd.read_csv(
        PRIMARY_HISTORY_FILE,
        usecols=[
            "reference_date",
        ],
    )

    return parse_date(
        frame[
            "reference_date"
        ]
    ).max()


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    started_at = utc_now()

    print(
        "=" * 100
    )

    print(
        "CHAMPION–CHALLENGER "
        "OPERACIONAL T+1"
    )

    print(
        "=" * 100
    )

    print(
        "Configuraciones:",
        len(
            CONFIG_IDS
        ),
    )

    print(
        "Revisión cada:",
        REVIEW_EVERY_MARKET_SESSIONS,
        "sesiones resueltas",
    )

    print(
        "Champion inicial:",
        INITIAL_CHAMPION,
    )

    print(
        "Configuración científica:",
        SCIENTIFIC_CONFIGURATION,
        "(NO MODIFICADA)",
    )

    predictor = import_predictor()

    # =================================================================
    # RELOJ OPERACIONAL AUTOMÁTICO
    #
    # No recibe fechas.
    #
    # Reutilizamos el mismo contrato del predictor activo:
    # - financial
    # - baseline
    # - semantic coverage
    # - hybrid history
    #
    # y obtenemos siempre el gap operacional más antiguo.
    # =================================================================

    fin_full = predictor.load_financial()

    (
        latest_date,
        latest_financial,
        operational_clock,
    ) = predictor.discover_next_operational_date(
        fin_full
    )

    # -----------------------------------------------------------------
    # Si el híbrido activo ya está alineado con el target seguro,
    # Champion-Challenger NO debe adelantarse por su cuenta.
    #
    # Esto es importante en un catch-up:
    # una revisión no puede utilizar outcomes posteriores a la fecha
    # de una predicción que todavía falta emitir.
    # -----------------------------------------------------------------

    if latest_date is None:

        print("")
        print(
            "Gap operacional pendiente:",
            "NO",
        )

        print(
            "Shadow prediction nueva:",
            "NO",
        )

        print(
            "Review ejecutada:",
            "NO",
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print(
            "Research modificado:",
            "NO",
        )

        print("")
        print(
            "CHAMPION_CHALLENGER_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    latest_date = pd.Timestamp(
        latest_date
    ).normalize()

    print("")
    print(
        "Fecha operacional derivada:",
        latest_date.date(),
    )

    print(
        "Safe operational target:",
        operational_clock[
            "safe_target"
        ].date(),
    )

    print(
        "Financial max:",
        operational_clock[
            "financial_max"
        ].date(),
    )

    print(
        "Gaps operacionales pendientes:",
        operational_clock[
            "pending_gaps"
        ],
    )

    # =================================================================
    # VISTA FINANCIERA AS-OF
    #
    # Aunque el fichero financiero físico pueda contener jornadas
    # posteriores, al procesar d solo puede conocerse información
    # cuyo outcome_known_date <= d.
    # =================================================================

    fin = (
        fin_full.loc[
            fin_full[
                "date"
            ].le(
                latest_date
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    if (
        "outcome_known_date"
        not in fin.columns
    ):

        raise RuntimeError(
            "Financial no contiene "
            "outcome_known_date."
        )

    fin[
        "outcome_known_date"
    ] = pd.to_datetime(
        fin[
            "outcome_known_date"
        ],
        format="mixed",
        errors="coerce",
    ).dt.normalize()

    outcome_is_known = (
        fin[
            "outcome_known_date"
        ].notna()
        &
        fin[
            "outcome_known_date"
        ].le(
            latest_date
        )
    )

    columns_to_mask = [
        column
        for column in [
            "target_direction_1d",
            "target_return_1d",
        ]
        if column in fin.columns
    ]

    if len(
        columns_to_mask
    ) != 2:

        raise RuntimeError(
            "Financial no contiene ambos targets T+1."
        )

    fin.loc[
        ~outcome_is_known,
        columns_to_mask,
    ] = np.nan

    future_visible = (
        fin[
            "outcome_known_date"
        ].notna()
        &
        fin[
            "outcome_known_date"
        ].gt(
            latest_date
        )
        &
        (
            fin[
                "target_direction_1d"
            ].notna()
            |
            fin[
                "target_return_1d"
            ].notna()
        )
    )

    if future_visible.any():

        raise RuntimeError(
            "ASOF_LEAKAGE_GUARD_FAILED: "
            "persisten outcomes futuros visibles."
        )

    # =================================================================
    # BASELINE Y SEMÁNTICA PARA EXACTAMENTE EL GAP
    # =================================================================

    baseline = predictor.load_baseline(
        latest_date
    )

    (
        episodes,
        activations,
        embeddings,
        semantic_manifest,
    ) = predictor.load_semantic(
        latest_date
    )

    # load_semantic() valida coverage, no exige que existan
    # activaciones concretas en latest_date.
    # Cero activaciones es una fecha válida.

    occ = predictor.build_occurrences(
        fin,
        episodes,
        activations,
    )

    state = load_state()

    primary_latest = (
        latest_primary_date()
    )

    # -----------------------------------------------------------------
    # ACTIVAR CHAMPION PENDIENTE SOLO CUANDO EXISTA UNA FECHA NUEVA
    # AÚN NO EMITIDA.
    # -----------------------------------------------------------------

    pending_champion = state.get(
        "pending_champion"
    )

    pending_after = pd.to_datetime(
        state.get(
            "pending_effective_after_reference_date"
        ),
        errors="coerce",
    )

    if (
        pending_champion
        and pd.notna(
            pending_after
        )
        and latest_date
        > pd.Timestamp(
            pending_after
        ).normalize()
        and (
            pd.isna(
                primary_latest
            )
            or primary_latest
            < latest_date
        )
    ):

        state[
            "current_champion"
        ] = pending_champion

        state[
            "current_champion_effective_from"
        ] = latest_date.strftime(
            "%Y-%m-%d"
        )

        state[
            "pending_champion"
        ] = None

        state[
            "pending_effective_after_reference_date"
        ] = None

        print(
            "Champion pendiente activado:",
            state[
                "current_champion"
            ],
            "desde",
            latest_date.date(),
        )

    shadow = load_shadow()

    (
        shadow,
        outcomes_resolved_this_run,
    ) = resolve_shadow_outcomes(
        shadow,
        fin,
    )

    if REVIEW_HISTORY_FILE.exists():

        review_history = pd.read_csv(
            REVIEW_HISTORY_FILE,
            low_memory=False,
        )

    else:

        review_history = (
            pd.DataFrame()
        )

    if REVIEW_METRICS_FILE.exists():

        review_metrics = pd.read_csv(
            REVIEW_METRICS_FILE,
            low_memory=False,
        )

    else:

        review_metrics = (
            pd.DataFrame()
        )

    if SHADOW_EVIDENCE_FILE.exists():

        evidence_history = pd.read_csv(
            SHADOW_EVIDENCE_FILE,
            low_memory=False,
        )

        if (
            "reference_date"
            in evidence_history.columns
        ):

            evidence_history[
                "reference_date"
            ] = parse_date(
                evidence_history[
                    "reference_date"
                ]
            )

    else:

        evidence_history = (
            pd.DataFrame()
        )

    existing_keys = set(
        zip(
            shadow[
                "config_id"
            ].astype(str),
            shadow[
                "reference_date"
            ],
        )
    )

    new_shadow_blocks = []
    new_evidence_blocks = []

    predicted_blocks = 0

    # OPERATIONAL GAP CONTRACT — SINGLE SESSION
    # El reloj compartido con hybrid ya seleccionó
    # el gap operacional MÁS ANTIGUO. Champion–Challenger
    # procesa únicamente esa jornada y nunca varias
    # sesiones futuras en una misma ejecución.
    sessions = [
        pd.Timestamp(
            latest_date
        ).normalize()
    ]
    
    if len(sessions) != 1:
        raise RuntimeError(
            "CHAMPION_SINGLE_GAP_CONTRACT_FAILED"
        )
    
    for query_date in sessions:
        generation_mode = (
            "LIVE_OR_CURRENT"
            if query_date
            == operational_clock[
                "financial_max"
            ]
            else "CATCHUP_REPLAY"
        )

        for config in CONFIGS:

            key = (
                config[
                    "config_id"
                ],
                query_date,
            )

            if key in existing_keys:
                continue

            (
                current,
                evidence,
            ) = build_shadow_block(
                predictor=predictor,
                occ=occ,
                embeddings=embeddings,
                fin=fin,
                baseline=baseline,
                query_date=query_date,
                config=config,
                generation_mode=generation_mode,
            )

            new_shadow_blocks.append(
                current
            )

            if not evidence.empty:

                new_evidence_blocks.append(
                    evidence
                )

            predicted_blocks += 1

    if new_shadow_blocks:

        new_shadow = pd.concat(
            new_shadow_blocks,
            ignore_index=True,
            sort=False,
        )

        if shadow.empty:
            shadow = new_shadow.copy()
        else:
            shadow = pd.concat(
                [
                    shadow,
                    new_shadow,
                ],
                ignore_index=True,
                sort=False,
            )

    if new_evidence_blocks:

        new_evidence = pd.concat(
            new_evidence_blocks,
            ignore_index=True,
            sort=False,
        )

        evidence_history = pd.concat(
            [
                evidence_history,
                new_evidence,
            ],
            ignore_index=True,
            sort=False,
        )

    (
        shadow,
        newly_resolved_after_generation,
    ) = resolve_shadow_outcomes(
        shadow,
        fin,
    )

    outcomes_resolved_this_run += (
        newly_resolved_after_generation
    )

    if shadow.duplicated(
        [
            "config_id",
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Duplicados shadow "
            "después de consolidar."
        )

    # CUMULATIVE SHADOW COVERAGE CONTRACT
    # Shadow es un histórico acumulado.
    # Por tanto, la cobertura esperada debe incluir
    # todas las sesiones operacionales hasta latest_date,
    # no únicamente sessions=[latest_date].
    operational_start = pd.Timestamp(
        OPERATIONAL_START
    ).normalize()
    
    expected_shadow_dates = (
        fin.loc[
            fin[
                "date"
            ].ge(
                operational_start
            )
            &
            fin[
                "date"
            ].le(
                latest_date
            ),
            "date",
        ]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    
    expected_shadow_dates = [
        pd.Timestamp(
            value
        ).normalize()
        for value
        in expected_shadow_dates
    ]
    
    expected_rows_per_date = (
        len(
            CONFIG_IDS
        )
        *
        len(
            EXPECTED_TICKERS
        )
    )
    
    expected_rows = (
        len(
            expected_shadow_dates
        )
        *
        expected_rows_per_date
    )

    shadow_operational = shadow.loc[
        shadow[
            "reference_date"
        ].ge(
            operational_start
        )
        &
        shadow[
            "reference_date"
        ].le(
            latest_date
        )
    ].copy()
    
    if len(
        shadow_operational
    ) != expected_rows:
    
        raise RuntimeError(
            "Cobertura shadow acumulada inesperada: "
            f"{len(shadow_operational):,} filas; "
            f"esperadas={expected_rows:,}."
        )
    
    actual_shadow_dates = set(
        shadow_operational[
            "reference_date"
        ].unique()
    )
    
    expected_shadow_date_set = set(
        expected_shadow_dates
    )
    
    if (
        actual_shadow_dates
        != expected_shadow_date_set
    ):
    
        missing_dates = sorted(
            expected_shadow_date_set
            - actual_shadow_dates
        )
    
        unexpected_dates = sorted(
            actual_shadow_dates
            - expected_shadow_date_set
        )
    
        raise RuntimeError(
            "Cobertura temporal shadow incorrecta. "
            f"missing={missing_dates}; "
            f"unexpected={unexpected_dates}."
        )
    
    rows_by_date = (
        shadow_operational.groupby(
            "reference_date"
        )
        .size()
    )
    
    if not rows_by_date.eq(
        expected_rows_per_date
    ).all():
    
        raise RuntimeError(
            "Alguna fecha shadow no tiene "
            f"{expected_rows_per_date} filas. "
            f"Detalle={rows_by_date.to_dict()}"
        )
    
    configs_by_date = (
        shadow_operational.groupby(
            "reference_date"
        )[
            "config_id"
        ]
        .nunique()
    )
    
    if not configs_by_date.eq(
        len(
            CONFIG_IDS
        )
    ).all():
    
        raise RuntimeError(
            "Alguna fecha shadow no tiene "
            "las 15 configuraciones."
        )
    
    tickers_by_date_config = (
        shadow_operational.groupby(
            [
                "reference_date",
                "config_id",
            ]
        )[
            "ticker"
        ]
        .nunique()
    )
    
    if not tickers_by_date_config.eq(
        len(
            EXPECTED_TICKERS
        )
    ).all():
    
        raise RuntimeError(
            "Alguna configuración shadow "
            "no contiene los 10 tickers."
        )

    # =================================================================
    # REVISIÓN
    #
    # ESTA PARTE SE EJECUTA SIEMPRE.
    # NORMALMENTE RESULTARÁ REVIEW_NOT_DUE.
    # =================================================================

    resolved_dates = (
        resolved_session_dates(
            shadow,
            latest_date,
        )
    )

    resolved_count = len(
        resolved_dates
    )

    last_review_count = int(
        state.get(
            "last_review_resolved_session_count",
            0,
        )
    )

    sessions_since_review = (
        resolved_count
        - last_review_count
    )

    if sessions_since_review < 0:

        raise RuntimeError(
            "El contador de sesiones "
            "resueltas retrocedió."
        )

    review_status = (
        "REVIEW_NOT_DUE"
    )

    review_due = (
        sessions_since_review
        >= REVIEW_EVERY_MARKET_SESSIONS
    )

    if review_due:

        ranking = (
            build_review_ranking(
                shadow,
                latest_date,
            )
        )

        selected = ranking.iloc[
            0
        ]

        previous_champion = str(
            state[
                "current_champion"
            ]
        )

        selected_champion = str(
            selected[
                "config_id"
            ]
        )

        champion_changed = (
            selected_champion
            != previous_champion
        )

        review_number = (
            int(
                state.get(
                    "review_count",
                    0,
                )
            )
            + 1
        )

        review_id = (
            f"REVIEW_{review_number:04d}_"
            f"{latest_date.strftime('%Y%m%d')}"
        )

        ranking = (
            ranking.copy()
        )

        ranking[
            "review_id"
        ] = review_id

        ranking[
            "review_date"
        ] = latest_date

        ranking[
            "resolved_session_count"
        ] = resolved_count

        ranking[
            "resolved_company_date_rows"
        ] = (
            resolved_count
            * len(
                EXPECTED_TICKERS
            )
        )

        ranking[
            "selected"
        ] = ranking[
            "config_id"
        ].eq(
            selected_champion
        )

        review_metrics = pd.concat(
            [
                review_metrics,
                ranking,
            ],
            ignore_index=True,
            sort=False,
        )

        previous_metrics = (
            ranking.loc[
                ranking[
                    "config_id"
                ].eq(
                    previous_champion
                )
            ]
            .iloc[
                0
            ]
        )

        review_row = pd.DataFrame(
            [
                {
                    "review_id":
                        review_id,

                    "review_date":
                        latest_date,

                    "resolved_session_count":
                        resolved_count,

                    "resolved_company_date_rows":
                        (
                            resolved_count
                            * len(
                                EXPECTED_TICKERS
                            )
                        ),

                    "sessions_since_previous_review":
                        sessions_since_review,

                    "previous_champion":
                        previous_champion,

                    "selected_champion":
                        selected_champion,

                    "champion_changed":
                        champion_changed,

                    "selected_balanced_accuracy":
                        float(
                            selected[
                                "balanced_accuracy"
                            ]
                        ),

                    "selected_f1":
                        float(
                            selected[
                                "f1"
                            ]
                        ),

                    "selected_accuracy":
                        float(
                            selected[
                                "accuracy"
                            ]
                        ),

                    "previous_balanced_accuracy":
                        float(
                            previous_metrics[
                                "balanced_accuracy"
                            ]
                        ),

                    "previous_f1":
                        float(
                            previous_metrics[
                                "f1"
                            ]
                        ),

                    "previous_accuracy":
                        float(
                            previous_metrics[
                                "accuracy"
                            ]
                        ),

                    "future_information_used":
                        False,

                    "retroactive_predictions_modified":
                        False,
                }
            ]
        )

        review_history = pd.concat(
            [
                review_history,
                review_row,
            ],
            ignore_index=True,
            sort=False,
        )

        # -------------------------------------------------------------
        # PROMOCIÓN
        #
        # Si la predicción de la fecha actual ya fue emitida,
        # NO la reescribimos. El nuevo champion queda pendiente
        # para la siguiente fecha nueva.
        # -------------------------------------------------------------

        if champion_changed:

            if (
                pd.notna(
                    primary_latest
                )
                and primary_latest
                >= latest_date
            ):

                state[
                    "pending_champion"
                ] = selected_champion

                state[
                    "pending_effective_after_reference_date"
                ] = (
                    primary_latest.strftime(
                        "%Y-%m-%d"
                    )
                )

                review_status = (
                    "REVIEW_COMPLETED_"
                    "CHAMPION_PENDING_ACTIVATION"
                )

            else:

                state[
                    "current_champion"
                ] = selected_champion

                state[
                    "current_champion_effective_from"
                ] = (
                    latest_date.strftime(
                        "%Y-%m-%d"
                    )
                )

                state[
                    "pending_champion"
                ] = None

                state[
                    "pending_effective_after_reference_date"
                ] = None

                review_status = (
                    "REVIEW_COMPLETED_"
                    "CHAMPION_CHANGED"
                )

        else:

            review_status = (
                "REVIEW_COMPLETED_"
                "CHAMPION_RETAINED"
            )

        state[
            "last_review_date"
        ] = latest_date.strftime(
            "%Y-%m-%d"
        )

        state[
            "last_review_resolved_session_count"
        ] = resolved_count

        state[
            "review_count"
        ] = review_number

        state[
            "next_review_at_resolved_session_count"
        ] = (
            resolved_count
            + REVIEW_EVERY_MARKET_SESSIONS
        )

        state[
            "last_review_selected_champion"
        ] = selected_champion

        state[
            "last_review_champion_changed"
        ] = champion_changed

    else:

        state[
            "next_review_at_resolved_session_count"
        ] = (
            last_review_count
            + REVIEW_EVERY_MARKET_SESSIONS
        )

    state[
        "updated_at_utc"
    ] = utc_now()

    state[
        "latest_market_date"
    ] = latest_date.strftime(
        "%Y-%m-%d"
    )

    state[
        "resolved_operational_session_count"
    ] = resolved_count

    state[
        "resolved_sessions_since_last_review"
    ] = (
        resolved_count
        - int(
            state.get(
                "last_review_resolved_session_count",
                0,
            )
        )
    )

    state[
        "latest_review_status"
    ] = review_status

    state[
        "shadow_prediction_rows"
    ] = int(
        len(
            shadow
        )
    )

    state[
        "shadow_prediction_dates"
    ] = int(
        shadow[
            "reference_date"
        ].nunique()
    )

    # =================================================================
    # PERSISTENCIA
    # =================================================================

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    for path in [
        CHAMPION_STATE_FILE,
        SHADOW_PREDICTIONS_FILE,
        SHADOW_EVIDENCE_FILE,
        REVIEW_HISTORY_FILE,
        REVIEW_METRICS_FILE,
        MANIFEST_FILE,
    ]:
        backup_file(
            path,
            stamp,
        )

    shadow.sort_values(
        [
            "reference_date",
            "config_id",
            "ticker",
        ],
        inplace=True,
    )

    shadow.reset_index(
        drop=True,
        inplace=True,
    )

    atomic_csv(
        shadow,
        SHADOW_PREDICTIONS_FILE,
    )

    if not evidence_history.empty:

        evidence_history.sort_values(
            [
                "reference_date",
                "config_id",
                "ticker",
                "episode_id",
            ],
            inplace=True,
        )

        evidence_history.reset_index(
            drop=True,
            inplace=True,
        )

        atomic_csv(
            evidence_history,
            SHADOW_EVIDENCE_FILE,
        )

    if not review_history.empty:

        atomic_csv(
            review_history,
            REVIEW_HISTORY_FILE,
        )

    if not review_metrics.empty:

        atomic_csv(
            review_metrics,
            REVIEW_METRICS_FILE,
        )

    atomic_json(
        state,
        CHAMPION_STATE_FILE,
    )

    manifest = {
        "artifact":
            "champion_challenger_operational_update_t1",

        "status":
            "validated_operational_update",

        "started_at_utc":
            started_at,

        "created_at_utc":
            utc_now(),

        "operational_start":
            OPERATIONAL_START.strftime(
                "%Y-%m-%d"
            ),

        "latest_market_date":
            latest_date.strftime(
                "%Y-%m-%d"
            ),

        "candidate_configuration_count":
            len(
                CONFIG_IDS
            ),

        "candidate_configurations":
            CONFIG_IDS,

        "review_frequency_market_sessions":
            REVIEW_EVERY_MARKET_SESSIONS,

        "selection_primary_metric":
            "balanced_accuracy",

        "selection_tiebreakers": [
            "f1",
            "accuracy",
            "config_id",
        ],

        "selection_evidence":
            (
                "cumulative_resolved_"
                "operational_outcomes_"
                "since_2026-08-10"
            ),

        "current_champion":
            state[
                "current_champion"
            ],

        "current_champion_effective_from":
            state[
                "current_champion_effective_from"
            ],

        "pending_champion":
            state.get(
                "pending_champion"
            ),

        "review_status":
            review_status,

        "resolved_operational_sessions":
            resolved_count,

        "sessions_since_review_before_run":
            sessions_since_review,

        "new_shadow_blocks":
            predicted_blocks,

        "new_shadow_rows":
            int(
                sum(
                    len(
                        block
                    )
                    for block
                    in new_shadow_blocks
                )
            ),

        "outcomes_resolved_this_run":
            int(
                outcomes_resolved_this_run
            ),

        "total_shadow_rows":
            int(
                len(
                    shadow
                )
            ),

        "shadow_dates":
            int(
                shadow[
                    "reference_date"
                ].nunique()
            ),

        "methodological_controls": {
            "same_ticker_only":
                True,

            "same_motif_required":
                False,

            "resolved_outcomes_only_for_review":
                True,

            "outcome_known_date_le_review_date":
                True,

            "confidence_used_as_filter":
                False,

            "significant_movement_used_as_filter":
                False,

            "description_used":
                False,

            "baseline_fallback_enabled":
                True,

            "retroactive_prediction_rewrite":
                False,

            "scientific_configuration_modified":
                False,

            "workers":
                WORKERS,
        },

        "input_hashes": {
            "financial":
                sha256_file(
                    FINANCIAL_FILE
                ),

            "baseline":
                sha256_file(
                    BASELINE_FILE
                ),

            "semantic_state_manifest":
                sha256_file(
                    predictor
                    .SEMANTIC_STATE_MANIFEST
                ),

            "predictor_source":
                sha256_file(
                    PREDICTOR_FILE
                ),
        },

        "outputs": {
            "champion_state":
                str(
                    CHAMPION_STATE_FILE
                    .relative_to(
                        ROOT
                    )
                ),

            "shadow_predictions":
                str(
                    SHADOW_PREDICTIONS_FILE
                    .relative_to(
                        ROOT
                    )
                ),

            "shadow_evidence":
                (
                    str(
                        SHADOW_EVIDENCE_FILE
                        .relative_to(
                            ROOT
                        )
                    )
                    if
                    SHADOW_EVIDENCE_FILE.exists()
                    else None
                ),

            "review_history":
                (
                    str(
                        REVIEW_HISTORY_FILE
                        .relative_to(
                            ROOT
                        )
                    )
                    if
                    REVIEW_HISTORY_FILE.exists()
                    else None
                ),

            "review_metrics":
                (
                    str(
                        REVIEW_METRICS_FILE
                        .relative_to(
                            ROOT
                        )
                    )
                    if
                    REVIEW_METRICS_FILE.exists()
                    else None
                ),
        },

        "research_modified":
            False,

        "retroactive_predictions_modified":
            False,
    }

    atomic_json(
        manifest,
        MANIFEST_FILE,
    )

    # =================================================================
    # RESULTADO
    # =================================================================

    print("")

    print(
        "=" * 100
    )

    print(
        "RESULTADO"
    )

    print(
        "=" * 100
    )

    print(
        "Fecha de mercado:",
        latest_date.date(),
    )

    print(
        "Sesiones operacionales:",
        len(
            sessions
        ),
    )

    print(
        "Bloques shadow nuevos:",
        predicted_blocks,
    )

    print(
        "Filas shadow totales:",
        f"{len(shadow):,}",
    )

    print(
        "Sesiones resueltas:",
        resolved_count,
    )

    print(
        "Última revisión:",
        state.get(
            "last_review_date"
        ),
    )

    print(
        "Próxima revisión al llegar a:",
        state[
            "next_review_at_resolved_session_count"
        ],
        "sesiones resueltas",
    )

    print(
        "Champion vigente:",
        state[
            "current_champion"
        ],
    )

    print(
        "Vigente desde:",
        state[
            "current_champion_effective_from"
        ],
    )

    print(
        "Pending champion:",
        state.get(
            "pending_champion"
        ),
    )

    print(
        "Review status:",
        review_status,
    )

    print("")

    print(
        "RESEARCH MODIFICADO: NO"
    )

    print(
        "PREDICCIONES HISTÓRICAS "
        "REESCRITAS: NO"
    )

    print(
        "RUN_STATUS: "
        "VALIDATED_CHAMPION_CHALLENGER"
    )


if __name__ == "__main__":
    main()
