#!/usr/bin/env python3
from __future__ import annotations

# =============================================================================
# PREDICTOR OPERACIONAL T+1
#
# Champion inicial:
#   K05_A70
#   k = 5
#   alpha_semantic = 0.70
#   alpha_financial = 0.30
#
# Reproduce el contrato de:
# run_semantic_financial_similarity_aligned_t1.py
#
# Reglas:
# - mismo ticker;
# - NO exige mismo motif;
# - antecedentes solamente con outcome conocido <= fecha de consulta;
# - pool semántico = 200;
# - top K después de combinar similitud semántica y financiera;
# - sin filtro por confidence;
# - sin filtro por significant movement;
# - fallback al baseline si no existe señal semántica;
# - nunca reescribe una predicción histórica ya emitida.
# =============================================================================

import os

# Evitar que cada worker de joblib abra a su vez múltiples threads BLAS/OpenMP.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import json
import shutil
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

OUTPUT_DIR = (
    ROOT
    / "data/runtime/outputs"
)

BACKUP_DIR = (
    ROOT
    / "data/runtime/backups"
)


FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

BASELINE_FILE = (
    STATE_DIR
    / "baseline_predictions_operational_t1.csv"
)

EPISODES_FILE = (
    STATE_DIR
    / "semantic_episodes_t1.csv.gz"
)

ACTIVATIONS_FILE = (
    STATE_DIR
    / "semantic_motif_activations_t1.csv.gz"
)

EMBEDDINGS_FILE = (
    STATE_DIR
    / "semantic_title_embeddings_t1.npy"
)

SEMANTIC_STATE_MANIFEST = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)


HYBRID_HISTORY_FILE = (
    STATE_DIR
    / "hybrid_predictions_operational_t1.csv"
)

EPISODE_EVIDENCE_FILE = (
    STATE_DIR
    / "semantic_episode_evidence_operational_t1.csv.gz"
)

APP_OUTPUT_FILE = (
    OUTPUT_DIR
    / "daily_decision_signals_t1.csv"
)

PREDICTION_MANIFEST_FILE = (
    MANIFEST_DIR
    / "hybrid_prediction_manifest_t1.json"
)

CHAMPION_STATE_FILE = (
    STATE_DIR
    / "champion_challenger_state_t1.json"
)


# =============================================================================
# CONTRATO OPERACIONAL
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

WORKERS = int(
    os.environ.get(
        "THESIS_WORKERS",
        "4",
    )
)

if WORKERS < 1:
    raise RuntimeError(
        "THESIS_WORKERS debe ser >= 1."
    )

# Valores iniciales exclusivamente para compatibilidad de importación.
# La predicción primaria carga después el champion vigente desde
# champion_challenger_state_t1.json.
CHAMPION_CONFIG_ID = "K05_A70"

K = 5
ALPHA = 0.70
FINANCIAL_WEIGHT = 0.30

CHAMPION_EFFECTIVE_FROM = "2026-08-10"

ALLOWED_K_VALUES = {
    1,
    3,
    5,
    10,
    20,
}

ALLOWED_ALPHA_PERCENTAGES = {
    50,
    70,
    85,
}

SEMANTIC_POOL = 200

OPERATIONAL_START = pd.Timestamp(
    "2026-08-10"
)

FINANCIAL_FEATURES = [
    "daily_return",
    "log_return",
    "volatility_20d",
    "ma_5",
    "ma_20",
    "ma_50",
    "return_lag_1",
    "return_lag_3",
    "return_lag_5",
    "return_lag_7",
    "volume",
]

CONFIDENCE_RANK = {
    "very_low": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
}


# =============================================================================
# UTILIDADES
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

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
        series.astype("string").str.strip(),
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
        path.name + ".tmp"
    )

    if path.name.endswith(
        ".csv.gz"
    ):
        compression = {
            "method": "gzip",
            "compresslevel": 6,
            "mtime": 0,
        }
    else:
        compression = None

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
        path.name + ".tmp"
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
) -> Path | None:

    if not path.exists():
        return None

    destination_dir = (
        BACKUP_DIR
        / f"before_hybrid_prediction_{stamp}"
    )

    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        destination_dir
        / path.name
    )

    shutil.copy2(
        path,
        destination,
    )

    return destination


def require_columns(
    frame: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:

    missing = sorted(
        set(required)
        - set(frame.columns)
    )

    if missing:
        raise RuntimeError(
            f"Faltan columnas en {label}: "
            f"{missing}"
        )


def confidence_class(
    effective_support: float,
    consistency: float,
) -> str:

    if (
        effective_support >= 6
        and consistency >= 0.80
    ):
        return "high"

    if (
        effective_support >= 4
        and consistency >= 0.50
    ):
        return "medium"

    if effective_support >= 2:
        return "low"

    return "very_low"


def direction_label(
    value,
) -> str:

    if pd.isna(
        value
    ):
        return "NA"

    return (
        "UP"
        if int(value) == 1
        else "DOWN"
    )


# =============================================================================
# CHAMPION OPERACIONAL
# =============================================================================

def load_operational_champion() -> dict:

    if not CHAMPION_STATE_FILE.exists():

        raise FileNotFoundError(
            "No existe el estado Champion–Challenger: "
            f"{CHAMPION_STATE_FILE}"
        )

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
            "Artifact Champion–Challenger inesperado."
        )

    if (
        state.get(
            "status"
        )
        != "validated_operational_state"
    ):

        raise RuntimeError(
            "El estado Champion–Challenger "
            "no está validado operacionalmente."
        )

    if (
        state.get(
            "scientific_configuration"
        )
        != "K20_A70"
    ):

        raise RuntimeError(
            "La configuración científica "
            "dejó de ser K20_A70."
        )

    if (
        state.get(
            "future_information_used"
        )
        is not False
    ):

        raise RuntimeError(
            "El estado Champion–Challenger "
            "declara uso de información futura."
        )

    if (
        state.get(
            "retroactive_predictions_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "El estado Champion–Challenger "
            "declara modificación retrospectiva."
        )

    config = str(
        state.get(
            "current_champion",
            ""
        )
    ).strip()

    if (
        not config.startswith(
            "K"
        )
        or "_A" not in config
    ):

        raise RuntimeError(
            "Identificador de champion inválido: "
            f"{config!r}"
        )

    try:

        k_text, alpha_text = (
            config.split(
                "_A",
                1,
            )
        )

        k_value = int(
            k_text[
                1:
            ]
        )

        alpha_percentage = int(
            alpha_text
        )

    except Exception as exc:

        raise RuntimeError(
            "No se pudo interpretar "
            f"el champion {config!r}."
        ) from exc

    if (
        k_value
        not in ALLOWED_K_VALUES
    ):

        raise RuntimeError(
            "K del champion fuera "
            f"del grid aprobado: {k_value}"
        )

    if (
        alpha_percentage
        not in ALLOWED_ALPHA_PERCENTAGES
    ):

        raise RuntimeError(
            "Alpha del champion fuera "
            "del grid aprobado: "
            f"{alpha_percentage}"
        )

    alpha_semantic = (
        alpha_percentage
        / 100.0
    )

    alpha_financial = (
        1.0
        - alpha_semantic
    )

    effective_from_raw = state.get(
        "current_champion_effective_from"
    )

    effective_from = pd.to_datetime(
        effective_from_raw,
        errors="coerce",
    )

    if pd.isna(
        effective_from
    ):

        raise RuntimeError(
            "current_champion_effective_from "
            "es inválido."
        )

    effective_from = pd.Timestamp(
        effective_from
    ).normalize()

    if (
        effective_from
        < OPERATIONAL_START
    ):

        raise RuntimeError(
            "La vigencia del champion "
            "está antes del inicio operacional."
        )

    return {
        "config_id":
            config,

        "k":
            k_value,

        "alpha_semantic":
            float(
                alpha_semantic
            ),

        "alpha_financial":
            float(
                alpha_financial
            ),

        "effective_from":
            effective_from.strftime(
                "%Y-%m-%d"
            ),

        "pending_champion":
            state.get(
                "pending_champion"
            ),

        "review_count":
            int(
                state.get(
                    "review_count",
                    0,
                )
            ),

        "last_review_date":
            state.get(
                "last_review_date"
            ),
    }


def apply_operational_champion(
    champion: dict,
) -> None:

    global CHAMPION_CONFIG_ID
    global K
    global ALPHA
    global FINANCIAL_WEIGHT
    global CHAMPION_EFFECTIVE_FROM

    CHAMPION_CONFIG_ID = str(
        champion[
            "config_id"
        ]
    )

    K = int(
        champion[
            "k"
        ]
    )

    ALPHA = float(
        champion[
            "alpha_semantic"
        ]
    )

    FINANCIAL_WEIGHT = float(
        champion[
            "alpha_financial"
        ]
    )

    CHAMPION_EFFECTIVE_FROM = str(
        champion[
            "effective_from"
        ]
    )


# =============================================================================
# FINANZAS
# =============================================================================

def load_financial() -> pd.DataFrame:

    if not FINANCIAL_FILE.exists():
        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    fin = pd.read_csv(
        FINANCIAL_FILE,
        low_memory=False,
    )

    require_columns(
        fin,
        [
            "ticker",
            "date",
            *FINANCIAL_FEATURES,
            "target_return_1d",
            "target_direction_1d",
        ],
        "financial_features_daily_target_t1",
    )

    fin[
        "ticker"
    ] = (
        fin[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    fin[
        "date"
    ] = parse_date(
        fin[
            "date"
        ]
    )

    if set(
        fin[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Universo financiero inesperado: "
            f"{sorted(fin['ticker'].unique())}"
        )

    if fin.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "Finanzas contiene duplicados "
            "ticker-date."
        )

    fin.sort_values(
        [
            "ticker",
            "date",
        ],
        inplace=True,
    )

    fin.reset_index(
        drop=True,
        inplace=True,
    )

    for column in [
        *FINANCIAL_FEATURES,
        "target_return_1d",
        "target_direction_1d",
    ]:

        fin[
            column
        ] = pd.to_numeric(
            fin[
                column
            ],
            errors="coerce",
        )

    target_values = set(
        fin[
            "target_direction_1d"
        ]
        .dropna()
        .astype(int)
        .unique()
    )

    if not target_values.issubset(
        {
            0,
            1,
        }
    ):
        raise RuntimeError(
            "target_direction_1d contiene "
            f"valores no binarios: {target_values}"
        )

    # -----------------------------------------------------------------
    # Momento real en el que t+1 se conoce.
    #
    # Exactamente la misma regla del modelo científico:
    # siguiente fecha de mercado del mismo ticker.
    # -----------------------------------------------------------------

    fin[
        "outcome_known_date"
    ] = (
        fin.groupby(
            "ticker",
            sort=False,
        )[
            "date"
        ]
        .shift(-1)
    )

    # -----------------------------------------------------------------
    # Dispersión histórica conocida ANTES de t.
    #
    # Exactamente:
    # expanding(min_periods=20).std(ddof=0).shift(1)
    # -----------------------------------------------------------------

    frames = []

    for ticker, group in fin.groupby(
        "ticker",
        sort=False,
    ):

        block = (
            group.copy()
            .sort_values(
                "date"
            )
            .reset_index(
                drop=True
            )
        )

        X = block[
            FINANCIAL_FEATURES
        ].astype(float)

        std = (
            X.expanding(
                min_periods=20
            )
            .std(
                ddof=0
            )
            .shift(1)
        )

        for feature in FINANCIAL_FEATURES:

            block[
                f"context_std__{feature}"
            ] = std[
                feature
            ]

        frames.append(
            block
        )

    fin = pd.concat(
        frames,
        ignore_index=True,
    )

    fin.sort_values(
        [
            "ticker",
            "date",
        ],
        inplace=True,
    )

    fin.reset_index(
        drop=True,
        inplace=True,
    )

    return fin


# =============================================================================
# BASELINE
# =============================================================================

def load_baseline(
    latest_date: pd.Timestamp,
) -> pd.DataFrame:

    if not BASELINE_FILE.exists():
        raise FileNotFoundError(
            BASELINE_FILE
        )

    baseline = pd.read_csv(
        BASELINE_FILE,
        low_memory=False,
    )

    require_columns(
        baseline,
        [
            "ticker",
            "reference_date",
            "y_pred_direction",
            "probability_up",
        ],
        "baseline_predictions_operational_t1",
    )

    baseline[
        "ticker"
    ] = (
        baseline[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    baseline[
        "reference_date"
    ] = parse_date(
        baseline[
            "reference_date"
        ]
    )

    baseline[
        "y_pred_direction"
    ] = pd.to_numeric(
        baseline[
            "y_pred_direction"
        ],
        errors="raise",
    ).astype(int)

    baseline[
        "probability_up"
    ] = pd.to_numeric(
        baseline[
            "probability_up"
        ],
        errors="coerce",
    )

    if baseline.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Baseline operacional contiene "
            "duplicados ticker-reference_date."
        )

    latest = baseline.loc[
        baseline[
            "reference_date"
        ].eq(
            latest_date
        )
    ].copy()

    if len(
        latest
    ) != 10:

        raise RuntimeError(
            "El baseline no contiene exactamente "
            f"10 filas para {latest_date.date()}: "
            f"{len(latest)}"
        )

    if set(
        latest[
            "ticker"
        ]
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Faltan tickers en baseline latest."
        )

    return latest


# =============================================================================
# SEMÁNTICA
# =============================================================================

def load_semantic(
    latest_date: pd.Timestamp,
):

    required = [
        EPISODES_FILE,
        ACTIVATIONS_FILE,
        EMBEDDINGS_FILE,
        SEMANTIC_STATE_MANIFEST,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Faltan artefactos semánticos:\n"
            + "\n".join(
                missing
            )
        )

    semantic_manifest = json.loads(
        SEMANTIC_STATE_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        semantic_manifest.get(
            "status"
        )
        != "validated_operational_state"
    ):
        raise RuntimeError(
            "El estado semántico no está "
            "validado operacionalmente."
        )

    if (
        semantic_manifest.get(
            "research_modified"
        )
        is not False
    ):
        raise RuntimeError(
            "Manifest semántico declara "
            "research_modified != False."
        )

    episodes = pd.read_csv(
        EPISODES_FILE,
        low_memory=False,
    )

    activations = pd.read_csv(
        ACTIVATIONS_FILE,
        low_memory=False,
    )

    embeddings = np.load(
        EMBEDDINGS_FILE,
        mmap_mode="r",
    )

    require_columns(
        episodes,
        [
            "ticker",
            "episode_id",
            "representative_embedding_row",
            "representative_title",
        ],
        "semantic_episodes_t1",
    )

    require_columns(
        activations,
        [
            "ticker",
            "reference_date",
            "episode_id",
            "motif_id",
        ],
        "semantic_motif_activations_t1",
    )

    episodes[
        "ticker"
    ] = (
        episodes[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    activations[
        "ticker"
    ] = (
        activations[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    activations[
        "reference_date"
    ] = parse_date(
        activations[
            "reference_date"
        ]
    )

    episodes[
        "representative_embedding_row"
    ] = pd.to_numeric(
        episodes[
            "representative_embedding_row"
        ],
        errors="raise",
    ).astype(int)

    if embeddings.ndim != 2:
        raise RuntimeError(
            "Matriz de embeddings no es 2D."
        )

    if embeddings.shape[1] != 384:
        raise RuntimeError(
            "Dimensión de embeddings inesperada: "
            f"{embeddings.shape}"
        )

    if (
        episodes[
            "representative_embedding_row"
        ].min()
        < 0
        or
        episodes[
            "representative_embedding_row"
        ].max()
        >= embeddings.shape[0]
    ):
        raise RuntimeError(
            "representative_embedding_row "
            "fuera de rango."
        )

    manifest_end_raw = (
        semantic_manifest.get(
            "operational_extension_end"
        )
    )

    if manifest_end_raw is None:

        raise RuntimeError(
            "Manifest semántico sin "
            "operational_extension_end."
        )

    manifest_end = pd.Timestamp(
        manifest_end_raw
    ).normalize()

    semantic_max_date = (
        activations[
            "reference_date"
        ].max()
        if not activations.empty
        else pd.NaT
    )

    if manifest_end < latest_date:

        raise RuntimeError(
            "La semántica oficial todavía no cubre "
            "la fecha operacional. "
            f"query={latest_date.date()}, "
            f"coverage={manifest_end.date()}"
        )

    if (
        pd.notna(
            semantic_max_date
        )
        and
        semantic_max_date
        > manifest_end
    ):

        raise RuntimeError(
            "Existen activaciones posteriores al "
            "coverage end del manifest semántico."
        )

    latest_tickers = set(
        activations.loc[
            activations[
                "reference_date"
            ].eq(
                latest_date
            ),
            "ticker",
        ]
    )

    print(
        "Tickers con al menos un episodio "
        "en fecha actual:",
        len(
            latest_tickers
        ),
    )

    return (
        episodes,
        activations,
        embeddings,
        semantic_manifest,
    )


# =============================================================================
# OCCURRENCES DEL MODELO FINAL
# =============================================================================

def build_occurrences(
    fin: pd.DataFrame,
    episodes: pd.DataFrame,
    activations: pd.DataFrame,
) -> pd.DataFrame:

    occ = (
        activations[
            [
                "ticker",
                "reference_date",
                "episode_id",
                "motif_id",
            ]
        ]
        .merge(
            episodes[
                [
                    "ticker",
                    "episode_id",
                    "representative_embedding_row",
                    "representative_title",
                ]
            ],
            on=[
                "ticker",
                "episode_id",
            ],
            how="left",
            validate="many_to_one",
        )
        .rename(
            columns={
                "reference_date":
                    "date",
            }
        )
    )

    if occ[
        "representative_embedding_row"
    ].isna().any():

        raise RuntimeError(
            "Hay activaciones sin episodio "
            "o embedding representativo."
        )

    occ = (
        occ.sort_values(
            [
                "ticker",
                "date",
                "episode_id",
            ]
        )
        .drop_duplicates(
            [
                "ticker",
                "date",
                "episode_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    financial_merge_columns = [
        "ticker",
        "date",
        *FINANCIAL_FEATURES,
        "target_direction_1d",
        "target_return_1d",
        "outcome_known_date",
        *[
            f"context_std__{feature}"
            for feature
            in FINANCIAL_FEATURES
        ],
    ]

    if "target_date" in fin.columns:
        financial_merge_columns.append(
            "target_date"
        )

    occ = occ.merge(
        fin[
            financial_merge_columns
        ],
        on=[
            "ticker",
            "date",
        ],
        how="left",
        validate="many_to_one",
    )

    occ[
        "target_direction_1d"
    ] = pd.to_numeric(
        occ[
            "target_direction_1d"
        ],
        errors="coerce",
    )

    occ[
        "feature_complete"
    ] = (
        occ[
            FINANCIAL_FEATURES
        ]
        .notna()
        .all(
            axis=1
        )
    )

    return occ


# =============================================================================
# K05_A70 POR TICKER
# =============================================================================

def predict_ticker(
    ticker: str,
    ticker_occ: pd.DataFrame,
    embeddings: np.ndarray,
    query_date: pd.Timestamp,
) -> list[dict]:

    block = (
        ticker_occ.copy()
        .sort_values(
            [
                "date",
                "episode_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    query_positions = np.flatnonzero(
        block[
            "date"
        ]
        .eq(
            query_date
        )
        .to_numpy()
    )

    if len(
        query_positions
    ) == 0:
        return []

    embed_rows = (
        block[
            "representative_embedding_row"
        ]
        .to_numpy(
            dtype=int
        )
    )

    X = (
        block[
            FINANCIAL_FEATURES
        ]
        .to_numpy(
            dtype=float
        )
    )

    target = (
        block[
            "target_direction_1d"
        ]
        .to_numpy(
            dtype=float
        )
    )

    signed_target = np.where(
        target == 1,
        1.0,
        -1.0,
    )

    known_dates = (
        pd.to_datetime(
            block[
                "outcome_known_date"
            ]
        )
        .to_numpy(
            dtype="datetime64[ns]"
        )
    )

    query_dates = (
        block[
            "date"
        ]
        .to_numpy(
            dtype="datetime64[ns]"
        )
    )

    complete = (
        block[
            "feature_complete"
        ]
        .to_numpy(
            dtype=bool
        )
    )

    std_matrix = (
        block[
            [
                f"context_std__{feature}"
                for feature
                in FINANCIAL_FEATURES
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    records = []

    for i in query_positions:

        qdate = pd.Timestamp(
            query_dates[
                i
            ]
        )

        if not complete[
            i
        ]:
            continue

        current_std = (
            std_matrix[
                i
            ]
        )

        if not np.isfinite(
            current_std
        ).all():
            continue

        current_std = np.where(
            np.abs(
                current_std
            )
            > 1e-12,
            current_std,
            1.0,
        )

        # -------------------------------------------------------------
        # ANTECEDENTES VÁLIDOS
        #
        # - mismo ticker (ya estamos dentro del block)
        # - features completas
        # - target resuelto
        # - outcome conocido como máximo en qdate
        # -------------------------------------------------------------

        valid = (
            complete
            & np.isfinite(
                target
            )
            & (
                known_dates
                <= query_dates[
                    i
                ]
            )
        )

        # Guardrail explícito.
        valid[
            i
        ] = False

        candidate_idx = np.flatnonzero(
            valid
        )

        if len(
            candidate_idx
        ) == 0:
            continue

        if (
            known_dates[
                candidate_idx
            ]
            > query_dates[
                i
            ]
        ).any():

            raise RuntimeError(
                f"{ticker}: antecedente futuro "
                "detectado."
            )

        # -------------------------------------------------------------
        # SIMILITUD SEMÁNTICA
        #
        # embeddings L2-normalizados:
        # producto punto = cosine similarity.
        # -------------------------------------------------------------

        query_embedding = np.asarray(
            embeddings[
                embed_rows[
                    i
                ]
            ],
            dtype=np.float32,
        )

        candidate_embeddings = np.asarray(
            embeddings[
                embed_rows[
                    candidate_idx
                ]
            ],
            dtype=np.float32,
        )

        similarities = (
            candidate_embeddings
            @ query_embedding
        )

        pool_size = min(
            SEMANTIC_POOL,
            len(
                candidate_idx
            ),
        )

        if (
            len(
                candidate_idx
            )
            > pool_size
        ):

            part = np.argpartition(
                similarities,
                -pool_size,
            )[
                -pool_size:
            ]

            pool_idx = (
                candidate_idx[
                    part
                ]
            )

            sem = (
                similarities[
                    part
                ]
            )

        else:

            pool_idx = (
                candidate_idx
            )

            sem = (
                similarities
            )

        order = np.argsort(
            sem
        )[::-1]

        pool_idx = (
            pool_idx[
                order
            ]
        )

        sem = (
            sem[
                order
            ]
        )

        sem = np.clip(
            sem.astype(float),
            0.0,
            1.0,
        )

        # -------------------------------------------------------------
        # SIMILITUD DEL CONTEXTO FINANCIERO
        #
        # La dispersión utilizada es exclusivamente la conocida
        # antes de la fecha actual.
        # -------------------------------------------------------------

        diff = (
            X[
                pool_idx
            ]
            - X[
                i
            ]
        ) / current_std

        mean_sq = np.mean(
            np.square(
                np.clip(
                    diff,
                    -10.0,
                    10.0,
                )
            ),
            axis=1,
        )

        fin_sim = np.exp(
            -0.5
            * mean_sq
        )

        # -------------------------------------------------------------
        # K05_A70
        # -------------------------------------------------------------

        combined = (
            ALPHA
            * sem
            + FINANCIAL_WEIGHT
            * fin_sim
        )

        combined_order = (
            np.argsort(
                combined
            )[::-1]
        )

        kk = min(
            K,
            len(
                combined_order
            ),
        )

        selected = (
            combined_order[
                :kk
            ]
        )

        weights = (
            combined[
                selected
            ]
            .astype(float)
        )

        weights = np.maximum(
            weights,
            1e-8,
        )

        values = (
            signed_target[
                pool_idx[
                    selected
                ]
            ]
        )

        sum_w = float(
            weights.sum()
        )

        score = float(
            np.dot(
                weights,
                values,
            )
            / sum_w
        )

        if score > 1e-12:
            direction_signed = 1

        elif score < -1e-12:
            direction_signed = -1

        else:
            direction_signed = 0

        if direction_signed == 0:

            consistency = 0.5

        else:

            consistency = float(
                weights[
                    values
                    == direction_signed
                ].sum()
                / sum_w
            )

        effective_support = float(
            (
                sum_w
                ** 2
            )
            / np.square(
                weights
            ).sum()
        )

        confidence = confidence_class(
            effective_support,
            consistency,
        )

        selected_pool_idx = (
            pool_idx[
                selected
            ]
        )

        antecedent_dates = (
            block.loc[
                selected_pool_idx,
                "date",
            ]
            .dt.strftime(
                "%Y-%m-%d"
            )
            .tolist()
        )

        antecedent_episode_ids = (
            block.loc[
                selected_pool_idx,
                "episode_id",
            ]
            .astype(str)
            .tolist()
        )

        antecedent_titles = (
            block.loc[
                selected_pool_idx,
                "representative_title",
            ]
            .astype(str)
            .tolist()
        )

        antecedent_outcomes = (
            block.loc[
                selected_pool_idx,
                "target_direction_1d",
            ]
            .astype(int)
            .tolist()
        )

        antecedent_semantic_similarity = (
            sem[
                selected
            ]
            .astype(float)
            .tolist()
        )

        antecedent_financial_similarity = (
            fin_sim[
                selected
            ]
            .astype(float)
            .tolist()
        )

        antecedent_combined_similarity = (
            weights
            .astype(float)
            .tolist()
        )

        records.append(
            {
                "ticker":
                    ticker,

                "date":
                    qdate,

                "config_id":
                    CHAMPION_CONFIG_ID,

                "episode_id":
                    str(
                        block.loc[
                            i,
                            "episode_id",
                        ]
                    ),

                "motif_id_trace_only":
                    str(
                        block.loc[
                            i,
                            "motif_id",
                        ]
                    ),

                "representative_title":
                    str(
                        block.loc[
                            i,
                            "representative_title",
                        ]
                    ),

                "episode_direction_score":
                    score,

                "episode_evidence_strength":
                    float(
                        np.mean(
                            weights
                        )
                    ),

                "effective_support":
                    effective_support,

                "weighted_consistency":
                    consistency,

                "confidence":
                    confidence,

                "confidence_rank":
                    CONFIDENCE_RANK[
                        confidence
                    ],

                "mean_semantic_similarity":
                    float(
                        np.mean(
                            sem[
                                selected
                            ]
                        )
                    ),

                "max_semantic_similarity":
                    float(
                        np.max(
                            sem[
                                selected
                            ]
                        )
                    ),

                "mean_financial_similarity":
                    float(
                        np.mean(
                            fin_sim[
                                selected
                            ]
                        )
                    ),

                "mean_combined_similarity":
                    float(
                        np.mean(
                            weights
                        )
                    ),

                # significant movement fue solo atributo/auditoría
                # en el modelo científico y NO participa en el score.
                # No se reconstruye aquí artificialmente.
                "significant_antecedent_share":
                    np.nan,

                "k":
                    K,

                "alpha":
                    ALPHA,

                "semantic_pool":
                    SEMANTIC_POOL,

                "antecedent_count":
                    kk,

                "antecedent_episode_ids":
                    json.dumps(
                        antecedent_episode_ids,
                        ensure_ascii=False,
                    ),

                "antecedent_dates":
                    json.dumps(
                        antecedent_dates,
                        ensure_ascii=False,
                    ),

                "antecedent_outcomes":
                    json.dumps(
                        antecedent_outcomes,
                    ),

                "antecedent_titles":
                    json.dumps(
                        antecedent_titles,
                        ensure_ascii=False,
                    ),

                "antecedent_semantic_similarity":
                    json.dumps(
                        antecedent_semantic_similarity,
                    ),

                "antecedent_financial_similarity":
                    json.dumps(
                        antecedent_financial_similarity,
                    ),

                "antecedent_combined_similarity":
                    json.dumps(
                        antecedent_combined_similarity,
                    ),

                "maximum_antecedent_outcome_known_date":
                    pd.to_datetime(
                        block.loc[
                            selected_pool_idx,
                            "outcome_known_date",
                        ]
                    ).max(),
            }
        )

    return records


# =============================================================================
# AGREGACIÓN EMPRESA-FECHA
#
# Copia del contrato científico aggregate_daily().
# =============================================================================

def aggregate_daily(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    if frame.empty:
        return pd.DataFrame()

    records = []

    for (
        ticker,
        date,
    ), group in frame.groupby(
        [
            "ticker",
            "date",
        ],
        sort=True,
    ):

        weights = (
            pd.to_numeric(
                group[
                    "episode_evidence_strength"
                ],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy(
                dtype=float
            )
        )

        weights = np.maximum(
            weights,
            1e-8,
        )

        scores = (
            group[
                "episode_direction_score"
            ]
            .to_numpy(
                dtype=float
            )
        )

        daily_score = float(
            np.average(
                scores,
                weights=weights,
            )
        )

        if daily_score > 1e-12:

            pred = 1
            has_direction = True

        elif daily_score < -1e-12:

            pred = 0
            has_direction = True

        else:

            pred = np.nan
            has_direction = False

        max_rank = int(
            group[
                "confidence_rank"
            ].max()
        )

        selected_confidence = (
            group.loc[
                group[
                    "confidence_rank"
                ].eq(
                    max_rank
                ),
                "confidence",
            ]
            .iloc[0]
        )

        records.append(
            {
                "ticker":
                    ticker,

                "reference_date":
                    date,

                "config_id":
                    CHAMPION_CONFIG_ID,

                "semantic_prediction":
                    pred,

                "has_semantic_direction":
                    has_direction,

                "semantic_score":
                    daily_score,

                "selected_confidence":
                    selected_confidence,

                "episode_count":
                    int(
                        group[
                            "episode_id"
                        ].nunique()
                    ),

                "maximum_effective_support":
                    float(
                        group[
                            "effective_support"
                        ].max()
                    ),

                "maximum_consistency":
                    float(
                        group[
                            "weighted_consistency"
                        ].max()
                    ),

                "mean_semantic_similarity":
                    float(
                        group[
                            "mean_semantic_similarity"
                        ].mean()
                    ),

                "mean_financial_similarity":
                    float(
                        group[
                            "mean_financial_similarity"
                        ].mean()
                    ),

                "mean_combined_similarity":
                    float(
                        group[
                            "mean_combined_similarity"
                        ].mean()
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


# =============================================================================
# HISTORIAL — NO REESCRIBIR PREDICCIONES
# =============================================================================

def validate_existing_prediction_overlap(
    existing: pd.DataFrame,
    new_rows: pd.DataFrame,
) -> None:

    if existing.empty:
        return

    overlap = existing.merge(
        new_rows,
        on=[
            "ticker",
            "reference_date",
        ],
        how="inner",
        suffixes=(
            "_old",
            "_new",
        ),
    )

    if overlap.empty:
        return

    exact_columns = [
        "config_id",
        "baseline_predicted_direction",
        "semantic_used",
        "final_predicted_direction",
        "decision_source",
    ]

    for column in exact_columns:

        mismatch = (
            overlap[
                f"{column}_old"
            ]
            .astype(str)
            .ne(
                overlap[
                    f"{column}_new"
                ]
                .astype(str)
            )
        )

        if mismatch.any():

            raise RuntimeError(
                "Intento de reescribir una predicción "
                f"histórica en {column}: "
                f"{int(mismatch.sum())} discrepancias."
            )

    numeric_columns = [
        "baseline_probability_up",
        "semantic_score",
    ]

    for column in numeric_columns:

        old = pd.to_numeric(
            overlap[
                f"{column}_old"
            ],
            errors="coerce",
        )

        new = pd.to_numeric(
            overlap[
                f"{column}_new"
            ],
            errors="coerce",
        )

        both = (
            old.notna()
            & new.notna()
        )

        if both.any():

            maximum = float(
                (
                    old.loc[
                        both
                    ]
                    - new.loc[
                        both
                    ]
                )
                .abs()
                .max()
            )

            if maximum > 1e-10:

                raise RuntimeError(
                    "Intento de cambiar score/probabilidad "
                    f"histórica en {column}: "
                    f"max_diff={maximum}"
                )


def resolve_history_outcomes(
    history: pd.DataFrame,
    fin: pd.DataFrame,
) -> pd.DataFrame:

    if history.empty:
        return history

    result = (
        history.copy()
    )

    outcome_map = fin[
        [
            "ticker",
            "date",
            "target_direction_1d",
            "target_return_1d",
            "outcome_known_date",
        ]
    ].rename(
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

    result = result.merge(
        outcome_map,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="many_to_one",
    )

    for old_column, resolved_column in [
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
                "Outcome histórico previamente resuelto "
                f"cambió en {old_column}: "
                f"{int(conflict.sum())}"
            )

        result[
            old_column
        ] = old.where(
            old.notna(),
            resolved,
        )

    if "outcome_known_date" not in result.columns:
        result[
            "outcome_known_date"
        ] = pd.NaT

    result[
        "outcome_known_date"
    ] = pd.to_datetime(
        result[
            "outcome_known_date"
        ],
        errors="coerce",
    )

    resolved_known = pd.to_datetime(
        result[
            "_resolved_known_date"
        ],
        errors="coerce",
    )

    result[
        "outcome_known_date"
    ] = (
        result[
            "outcome_known_date"
        ]
        .where(
            result[
                "outcome_known_date"
            ].notna(),
            resolved_known,
        )
    )

    result.drop(
        columns=[
            "_resolved_direction",
            "_resolved_return",
            "_resolved_known_date",
        ],
        inplace=True,
    )

    # OUTCOME STATUS CONTRACT — SYNCHRONIZED
    # outcome_status es metadato derivado del outcome real.
    # No forma parte de la predicción y debe mantenerse
    # sincronizado cuando t+1 pasa a estar disponible.
    resolved_direction = pd.to_numeric(
        result[
            "actual_direction"
        ],
        errors="coerce",
    )
    
    resolved_mask = (
        resolved_direction.isin(
            [
                0,
                1,
            ]
        )
    )
    
    result[
        "outcome_status"
    ] = np.where(
        resolved_mask,
        "RESOLVED",
        "PENDING_T1",
    )
    
    invalid_resolved = (
        result[
            "outcome_status"
        ].eq(
            "RESOLVED"
        )
        &
        pd.to_datetime(
            result[
                "outcome_known_date"
            ],
            errors="coerce",
        ).isna()
    )
    
    if invalid_resolved.any():
    
        raise RuntimeError(
            "OUTCOME_STATUS_CONTRACT_FAILED: "
            "existen outcomes RESOLVED sin "
            "outcome_known_date."
        )
    
    return result



# =============================================================================
# RELOJ OPERACIONAL AUTOMÁTICO
# =============================================================================

def discover_next_operational_date(
    fin: pd.DataFrame,
):
    """
    Descubre automáticamente la siguiente fecha que debe
    predecirse.

    No recibe fechas del usuario ni del botón.

    Contrato:
    - financial debe tener panel completo de 10 tickers;
    - baseline debe tener panel completo;
    - semantic manifest define coverage temporal;
    - hybrid history debe ser un prefijo cronológico completo;
    - se selecciona el primer gap pendiente;
    - si no existen gaps, devuelve None.
    """

    # -------------------------------------------------------------------------
    # FINANCIAL
    # -------------------------------------------------------------------------

    financial_coverage = (
        fin.groupby(
            "date"
        )[
            "ticker"
        ]
        .nunique()
        .sort_index()
    )

    incomplete_financial = (
        financial_coverage.loc[
            financial_coverage.ne(
                len(
                    EXPECTED_TICKERS
                )
            )
        ]
    )

    if not incomplete_financial.empty:

        raise RuntimeError(
            "Existen sesiones financieras "
            "sin los 10 tickers: "
            + ", ".join(
                pd.Timestamp(value).strftime(
                    "%Y-%m-%d"
                )
                for value
                in incomplete_financial.index[
                    -10:
                ]
            )
        )

    financial_dates = [
        pd.Timestamp(value).normalize()
        for value
        in financial_coverage.index
        if pd.Timestamp(value).normalize()
        >= OPERATIONAL_START
    ]

    if not financial_dates:

        raise RuntimeError(
            "No existen sesiones financieras "
            "operacionales."
        )

    financial_max = max(
        financial_dates
    )

    # -------------------------------------------------------------------------
    # BASELINE
    # -------------------------------------------------------------------------

    if not BASELINE_FILE.exists():

        raise FileNotFoundError(
            BASELINE_FILE
        )

    baseline_clock = pd.read_csv(
        BASELINE_FILE,
        usecols=[
            "ticker",
            "reference_date",
        ],
        low_memory=False,
    )

    baseline_clock[
        "ticker"
    ] = (
        baseline_clock[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    baseline_clock[
        "reference_date"
    ] = parse_date(
        baseline_clock[
            "reference_date"
        ]
    )

    if baseline_clock.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Baseline contiene duplicados "
            "ticker-reference_date."
        )

    baseline_operational = baseline_clock.loc[
        baseline_clock[
            "reference_date"
        ].ge(
            OPERATIONAL_START
        )
    ].copy()

    baseline_coverage = (
        baseline_operational.groupby(
            "reference_date"
        )[
            "ticker"
        ]
        .nunique()
        .sort_index()
    )

    incomplete_baseline = (
        baseline_coverage.loc[
            baseline_coverage.ne(
                len(
                    EXPECTED_TICKERS
                )
            )
        ]
    )

    if not incomplete_baseline.empty:

        raise RuntimeError(
            "Existen sesiones baseline "
            "sin los 10 tickers."
        )

    if baseline_coverage.empty:

        raise RuntimeError(
            "No existe baseline operacional."
        )

    baseline_max = pd.Timestamp(
        baseline_coverage.index.max()
    ).normalize()

    # -------------------------------------------------------------------------
    # SEMANTIC COVERAGE
    # -------------------------------------------------------------------------

    if not SEMANTIC_STATE_MANIFEST.exists():

        raise FileNotFoundError(
            SEMANTIC_STATE_MANIFEST
        )

    semantic_manifest = json.loads(
        SEMANTIC_STATE_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        semantic_manifest.get(
            "status"
        )
        !=
        "validated_operational_state"
    ):

        raise RuntimeError(
            "El estado semántico no está "
            "validado operacionalmente."
        )

    if (
        semantic_manifest.get(
            "research_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Manifest semántico declara "
            "research_modified != False."
        )

    semantic_end_raw = (
        semantic_manifest.get(
            "operational_extension_end"
        )
    )

    if semantic_end_raw is None:

        raise RuntimeError(
            "Manifest semántico sin "
            "operational_extension_end."
        )

    semantic_end = pd.Timestamp(
        semantic_end_raw
    ).normalize()

    # -------------------------------------------------------------------------
    # TARGET SEGURO DEL PREDICTOR
    #
    # Nunca perseguimos simplemente financial_max.
    # Solo podemos predecir una sesión soportada simultáneamente por:
    # financial + baseline + semantic coverage.
    # -------------------------------------------------------------------------

    safe_target = min(
        financial_max,
        baseline_max,
        semantic_end,
    )

    if safe_target < OPERATIONAL_START:

        raise RuntimeError(
            "Safe target anterior al inicio "
            "operacional."
        )

    expected_dates = [
        value
        for value
        in financial_dates
        if value <= safe_target
    ]

    baseline_date_set = {
        pd.Timestamp(value).normalize()
        for value
        in baseline_coverage.index
    }

    missing_baseline_dates = [
        value
        for value
        in expected_dates
        if value not in baseline_date_set
    ]

    if missing_baseline_dates:

        raise RuntimeError(
            "Baseline tiene gaps antes del safe target: "
            + ", ".join(
                value.strftime(
                    "%Y-%m-%d"
                )
                for value
                in missing_baseline_dates
            )
        )

    # -------------------------------------------------------------------------
    # HISTORIAL HÍBRIDO
    # -------------------------------------------------------------------------

    existing_dates = set()

    hybrid_max = None

    if HYBRID_HISTORY_FILE.exists():

        hybrid_clock = pd.read_csv(
            HYBRID_HISTORY_FILE,
            usecols=[
                "ticker",
                "reference_date",
            ],
            low_memory=False,
        )

        hybrid_clock[
            "ticker"
        ] = (
            hybrid_clock[
                "ticker"
            ]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        hybrid_clock[
            "reference_date"
        ] = parse_date(
            hybrid_clock[
                "reference_date"
            ]
        )

        operational_hybrid = hybrid_clock.loc[
            hybrid_clock[
                "reference_date"
            ].ge(
                OPERATIONAL_START
            )
        ].copy()

        if operational_hybrid.duplicated(
            [
                "ticker",
                "reference_date",
            ]
        ).any():

            raise RuntimeError(
                "Hybrid history contiene "
                "duplicados ticker-date."
            )

        if not operational_hybrid.empty:

            hybrid_coverage = (
                operational_hybrid.groupby(
                    "reference_date"
                )[
                    "ticker"
                ]
                .nunique()
                .sort_index()
            )

            incomplete_hybrid = (
                hybrid_coverage.loc[
                    hybrid_coverage.ne(
                        len(
                            EXPECTED_TICKERS
                        )
                    )
                ]
            )

            if not incomplete_hybrid.empty:

                raise RuntimeError(
                    "Hybrid history contiene "
                    "sesiones incompletas."
                )

            for date_value, group in (
                operational_hybrid.groupby(
                    "reference_date"
                )
            ):

                if set(
                    group[
                        "ticker"
                    ]
                ) != EXPECTED_TICKER_SET:

                    raise RuntimeError(
                        "Hybrid history tiene "
                        "universo incorrecto en "
                        f"{pd.Timestamp(date_value).date()}."
                    )

            existing_dates = {
                pd.Timestamp(value).normalize()
                for value
                in hybrid_coverage.index
            }

            hybrid_max = max(
                existing_dates
            )

    # -------------------------------------------------------------------------
    # GAP DISCOVERY
    # -------------------------------------------------------------------------

    missing_dates = [
        value
        for value
        in expected_dates
        if value not in existing_dates
    ]

    if not missing_dates:

        print("")
        print(
            "Financial max:",
            financial_max.date(),
        )

        print(
            "Baseline max:",
            baseline_max.date(),
        )

        print(
            "Semantic coverage end:",
            semantic_end.date(),
        )

        print(
            "Safe operational target:",
            safe_target.date(),
        )

        print(
            "Hybrid hasta:",
            (
                hybrid_max.date()
                if hybrid_max is not None
                else "SIN HISTORIAL"
            ),
        )

        print(
            "Gaps pendientes:",
            0,
        )

        return (
            None,
            None,
            {
                "financial_max":
                    financial_max,

                "baseline_max":
                    baseline_max,

                "semantic_end":
                    semantic_end,

                "safe_target":
                    safe_target,

                "hybrid_max":
                    hybrid_max,

                "pending_gaps":
                    0,
            },
        )

    next_date = min(
        missing_dates
    )

    # -------------------------------------------------------------------------
    # NO PERMITIR UN HUECO INTERNO DESPUÉS DE HABER EMITIDO FECHAS POSTERIORES.
    #
    # Un catch-up normal solo añade al final.
    # Si existe una predicción posterior al gap, reconstruir el gap con
    # el champion actual podría ser históricamente incorrecto.
    # -------------------------------------------------------------------------

    later_existing = [
        value
        for value
        in existing_dates
        if value > next_date
    ]

    if later_existing:

        raise RuntimeError(
            "HYBRID_INTERNAL_GAP_REQUIRES_AUDIT: "
            f"gap={next_date.date()}, "
            f"existen predicciones posteriores "
            f"hasta={max(later_existing).date()}."
        )

    latest_financial = fin.loc[
        fin[
            "date"
        ].eq(
            next_date
        )
    ].copy()

    if len(
        latest_financial
    ) != len(
        EXPECTED_TICKERS
    ):

        raise RuntimeError(
            "No existen exactamente 10 filas "
            f"financieras para {next_date.date()}."
        )

    if set(
        latest_financial[
            "ticker"
        ]
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Panel financiero de query date "
            "no contiene los 10 tickers."
        )

    # -------------------------------------------------------------------------
    # AS-OF:
    #
    # Aunque el fichero financiero global ya contenga t+1,
    # al emitir la predicción de t el outcome de t+1 todavía
    # NO puede considerarse conocido.
    # -------------------------------------------------------------------------

    not_known_asof_query = (
        latest_financial[
            "outcome_known_date"
        ].isna()
        |
        latest_financial[
            "outcome_known_date"
        ].gt(
            next_date
        )
    )

    latest_financial.loc[
        not_known_asof_query,
        [
            "target_direction_1d",
            "target_return_1d",
        ],
    ] = np.nan

    print("")
    print(
        "Financial max:",
        financial_max.date(),
    )

    print(
        "Baseline max:",
        baseline_max.date(),
    )

    print(
        "Semantic coverage end:",
        semantic_end.date(),
    )

    print(
        "Safe operational target:",
        safe_target.date(),
    )

    print(
        "Hybrid hasta:",
        (
            hybrid_max.date()
            if hybrid_max is not None
            else "SIN HISTORIAL"
        ),
    )

    print(
        "Gaps pendientes:",
        len(
            missing_dates
        ),
    )

    print(
        "Siguiente gap:",
        next_date.date(),
    )

    return (
        next_date,
        latest_financial,
        {
            "financial_max":
                financial_max,

            "baseline_max":
                baseline_max,

            "semantic_end":
                semantic_end,

            "safe_target":
                safe_target,

            "hybrid_max":
                hybrid_max,

            "pending_gaps":
                len(
                    missing_dates
                ),
        },
    )

# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    started_at = utc_now()

    champion_state = (
        load_operational_champion()
    )

    apply_operational_champion(
        champion_state
    )

    print(
        "=" * 100
    )

    print(
        "PREDICCIÓN OPERACIONAL T+1 — "
        f"{CHAMPION_CONFIG_ID}"
    )

    print(
        "=" * 100
    )

    print(
        "Champion:",
        CHAMPION_CONFIG_ID,
    )

    print(
        "Champion vigente desde:",
        CHAMPION_EFFECTIVE_FROM,
    )

    print(
        "Champion state:",
        CHAMPION_STATE_FILE.relative_to(
            ROOT
        ),
    )

    print(
        "K:",
        K,
    )

    print(
        "Alpha semántica:",
        ALPHA,
    )

    print(
        "Peso financiero:",
        FINANCIAL_WEIGHT,
    )

    print(
        "Semantic pool:",
        SEMANTIC_POOL,
    )

    print(
        "Workers:",
        WORKERS,
    )

    print(
        "Confidence como filtro:",
        "NO",
    )

    print(
        "Significant movement como filtro:",
        "NO",
    )

    print(
        "Research modificado:",
        "NO",
    )


    # =================================================================
    # 1. FINANZAS
    # =================================================================

    fin = load_financial()

    (
        latest_date,
        latest_financial,
        operational_clock,
    ) = discover_next_operational_date(
        fin
    )

    if latest_date is None:

        print("")
        print(
            "Predicción nueva requerida:",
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
            "HYBRID_OPERATIONAL_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    print("")
    print(
        "Fecha operacional derivada:",
        latest_date.date(),
    )

    champion_effective_date = pd.Timestamp(
        CHAMPION_EFFECTIVE_FROM
    ).normalize()

    if (
        latest_date
        < champion_effective_date
    ):

        raise RuntimeError(
            "El champion vigente todavía no "
            "es aplicable a la fecha operacional. "
            f"Fecha={latest_date.date()}, "
            f"vigente_desde="
            f"{champion_effective_date.date()}"
        )

    if latest_date < OPERATIONAL_START:

        raise RuntimeError(
            "La fecha está antes del inicio "
            "operacional aprobado."
        )


    # =================================================================
    # 2. HISTORIAL PREVIO
    # =================================================================

    if HYBRID_HISTORY_FILE.exists():

        existing_history = pd.read_csv(
            HYBRID_HISTORY_FILE,
            low_memory=False,
        )

        existing_history[
            "reference_date"
        ] = parse_date(
            existing_history[
                "reference_date"
            ]
        )

        existing_history = (
            resolve_history_outcomes(
                existing_history,
                fin,
            )
        )

        print(
            "Predicciones operacionales previas:",
            f"{len(existing_history):,}",
        )

    else:

        existing_history = pd.DataFrame()

        print(
            "Predicciones operacionales previas:",
            0,
        )

        if latest_date != OPERATIONAL_START:

            raise RuntimeError(
                "No existe historial operacional y "
                "la primera fecha no es 2026-08-10. "
                "Se aborta para no saltar el inicio "
                "prospectivo aprobado."
            )


    # =================================================================
    # 3. BASELINE
    # =================================================================

    baseline_latest = load_baseline(
        latest_date
    )

    print(
        "Baseline rows latest:",
        len(
            baseline_latest
        ),
    )


    # =================================================================
    # 4. SEMÁNTICA
    # =================================================================

    (
        episodes,
        activations,
        embeddings,
        semantic_manifest,
    ) = load_semantic(
        latest_date
    )

    print(
        "Semantic episodes:",
        f"{len(episodes):,}",
    )

    print(
        "Semantic activations:",
        f"{len(activations):,}",
    )

    print(
        "Embeddings:",
        embeddings.shape,
    )


    # =================================================================
    # 5. OCCURRENCES
    # =================================================================

    occ = build_occurrences(
        fin,
        episodes,
        activations,
    )

    latest_occ = occ.loc[
        occ[
            "date"
        ].eq(
            latest_date
        )
    ]

    print(
        "Episodios query latest:",
        f"{len(latest_occ):,}",
    )

    print(
        "Tickers con query latest:",
        latest_occ[
            "ticker"
        ].nunique(),
    )


    # =================================================================
    # 6. K05_A70 — 4 WORKERS
    # =================================================================

    print("")
    print(
        "=" * 100
    )

    print(
        "RETRIEVAL K05_A70"
    )

    print(
        "=" * 100
    )

    print(
        "Ejecutando con workers:",
        WORKERS,
    )

    ticker_groups = {
        ticker:
            occ.loc[
                occ[
                    "ticker"
                ].eq(
                    ticker
                )
            ].copy()
        for ticker in EXPECTED_TICKERS
    }

    results = Parallel(
        n_jobs=WORKERS,
        prefer="threads",
        verbose=10,
    )(
        delayed(
            predict_ticker
        )(
            ticker,
            ticker_groups[
                ticker
            ],
            embeddings,
            latest_date,
        )
        for ticker in EXPECTED_TICKERS
    )

    evidence_records = [
        record
        for ticker_records in results
        for record in ticker_records
    ]

    evidence = pd.DataFrame(
        evidence_records
    )

    if not evidence.empty:

        evidence[
            "date"
        ] = parse_date(
            evidence[
                "date"
            ]
        )

        evidence.sort_values(
            [
                "ticker",
                "date",
                "episode_id",
            ],
            inplace=True,
        )

        evidence.reset_index(
            drop=True,
            inplace=True,
        )

    print("")
    print(
        "Episode evidence rows:",
        f"{len(evidence):,}",
    )

    print(
        "Tickers con evidencia:",
        (
            evidence[
                "ticker"
            ].nunique()
            if not evidence.empty
            else 0
        ),
    )


    # =================================================================
    # 7. AGREGACIÓN EMPRESA-FECHA
    # =================================================================

    daily_semantic = aggregate_daily(
        evidence
    )

    if not daily_semantic.empty:

        daily_semantic[
            "reference_date"
        ] = parse_date(
            daily_semantic[
                "reference_date"
            ]
        )

        daily_semantic[
            "semantic_prediction"
        ] = pd.to_numeric(
            daily_semantic[
                "semantic_prediction"
            ],
            errors="coerce",
        )

    print(
        "Señales semánticas empresa-fecha:",
        len(
            daily_semantic
        ),
    )


    # =================================================================
    # 8. PANEL COMPLETO DE 10 EMPRESAS
    # =================================================================

    current = (
        latest_financial[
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
                    "actual_direction",

                "target_return_1d":
                    "actual_return",
            }
        )
    )

    baseline_columns = [
        "ticker",
        "reference_date",
        "y_pred_direction",
        "probability_up",
    ]

    if (
        "target_date"
        in baseline_latest.columns
    ):
        baseline_columns.append(
            "target_date"
        )

    baseline_panel = (
        baseline_latest[
            baseline_columns
        ]
        .rename(
            columns={
                "y_pred_direction":
                    "baseline_predicted_direction",

                "probability_up":
                    "baseline_probability_up",
            }
        )
    )

    current = current.merge(
        baseline_panel,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    if not daily_semantic.empty:

        current = current.merge(
            daily_semantic,
            on=[
                "ticker",
                "reference_date",
            ],
            how="left",
            validate="one_to_one",
        )

    else:

        current[
            "config_id"
        ] = np.nan

        current[
            "semantic_prediction"
        ] = np.nan

        current[
            "has_semantic_direction"
        ] = False

        current[
            "semantic_score"
        ] = np.nan

        current[
            "selected_confidence"
        ] = np.nan

        current[
            "episode_count"
        ] = np.nan

        current[
            "maximum_effective_support"
        ] = np.nan

        current[
            "maximum_consistency"
        ] = np.nan

        current[
            "mean_semantic_similarity"
        ] = np.nan

        current[
            "mean_financial_similarity"
        ] = np.nan

        current[
            "mean_combined_similarity"
        ] = np.nan


    if "config_id" not in current.columns:
        current[
            "config_id"
        ] = np.nan

    current[
        "config_id"
    ] = current[
        "config_id"
    ].fillna(
        CHAMPION_CONFIG_ID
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
        "decision_source"
    ] = np.where(
        current[
            "semantic_used"
        ],
        CHAMPION_CONFIG_ID,
        "BASELINE_FALLBACK",
    )

    current[
        "baseline_semantic_disagreement"
    ] = (
        current[
            "semantic_used"
        ]
        & (
            current[
                "semantic_prediction"
            ].astype(
                "Int64"
            )
            != current[
                "baseline_predicted_direction"
            ].astype(
                "Int64"
            )
        )
    )

    current[
        "baseline_direction_label"
    ] = current[
        "baseline_predicted_direction"
    ].map(
        {
            0:
                "DOWN",

            1:
                "UP",
        }
    )

    current[
        "semantic_direction_label"
    ] = current[
        "semantic_prediction"
    ].map(
        {
            0.0:
                "DOWN",

            1.0:
                "UP",
        }
    ).fillna(
        "NO_SIGNAL"
    )

    current[
        "final_direction_label"
    ] = current[
        "final_predicted_direction"
    ].map(
        {
            0:
                "DOWN",

            1:
                "UP",
        }
    )

    current[
        "outcome_status"
    ] = np.where(
        current[
            "actual_direction"
        ].isin(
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
        "champion_effective_from"
    ] = CHAMPION_EFFECTIVE_FROM

    current[
        "research_configuration"
    ] = "K20_A70"

    current[
        "research_configuration_role"
    ] = "scientific_confirmatory_frozen"

    current[
        "operational_configuration_role"
    ] = "prospective_champion"

    current.sort_values(
        [
            "reference_date",
            "ticker",
        ],
        inplace=True,
    )

    current.reset_index(
        drop=True,
        inplace=True,
    )


    # =================================================================
    # 9. VALIDACIONES DE LA PREDICCIÓN
    # =================================================================

    if len(
        current
    ) != 10:

        raise RuntimeError(
            "La salida no contiene "
            "exactamente 10 filas."
        )

    if set(
        current[
            "ticker"
        ]
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "La salida no contiene "
            "los 10 tickers esperados."
        )

    if not current[
        "reference_date"
    ].eq(
        latest_date
    ).all():

        raise RuntimeError(
            "Hay fechas distintas "
            "a la fecha operacional."
        )

    if not set(
        current[
            "baseline_predicted_direction"
        ].astype(int)
    ).issubset(
        {
            0,
            1,
        }
    ):

        raise RuntimeError(
            "Baseline contiene "
            "direcciones inválidas."
        )

    if not set(
        current[
            "final_predicted_direction"
        ].astype(int)
    ).issubset(
        {
            0,
            1,
        }
    ):

        raise RuntimeError(
            "Final contiene "
            "direcciones inválidas."
        )

    # La fecha actual debe seguir pendiente.
    # Si ya se resolvió porque se ejecuta en una fecha posterior,
    # no es error; se registra como outcome resuelto.
    semantic_rows = int(
        current[
            "semantic_used"
        ].sum()
    )

    fallback_rows = int(
        (
            ~current[
                "semantic_used"
            ]
        ).sum()
    )

    disagreements = int(
        current[
            "baseline_semantic_disagreement"
        ].sum()
    )


    # =================================================================
    # 10. NO REESCRIBIR HISTORIA
    # =================================================================

    if existing_history.empty:

        history = (
            current.copy()
        )

    else:

        validate_existing_prediction_overlap(
            existing_history,
            current,
        )

        existing_keys = set(
            zip(
                existing_history[
                    "ticker"
                ],
                existing_history[
                    "reference_date"
                ],
            )
        )

        append_mask = [
            (
                ticker,
                date,
            )
            not in existing_keys
            for ticker, date
            in zip(
                current[
                    "ticker"
                ],
                current[
                    "reference_date"
                ],
            )
        ]

        new_only = current.loc[
            append_mask
        ].copy()

        history = pd.concat(
            [
                existing_history,
                new_only,
            ],
            ignore_index=True,
            sort=False,
        )

    history = resolve_history_outcomes(
        history,
        fin,
    )

    history.sort_values(
        [
            "reference_date",
            "ticker",
        ],
        inplace=True,
    )

    history.reset_index(
        drop=True,
        inplace=True,
    )


    # =================================================================
    # 11. EPISODE EVIDENCE HISTORY
    # =================================================================

    if not evidence.empty:

        evidence_to_write = (
            evidence.copy()
        )

        evidence_to_write.rename(
            columns={
                "date":
                    "reference_date",
            },
            inplace=True,
        )

        if EPISODE_EVIDENCE_FILE.exists():

            existing_evidence = pd.read_csv(
                EPISODE_EVIDENCE_FILE,
                low_memory=False,
            )

            existing_evidence[
                "reference_date"
            ] = parse_date(
                existing_evidence[
                    "reference_date"
                ]
            )

            old_keys = set(
                zip(
                    existing_evidence[
                        "ticker"
                    ].astype(str),
                    existing_evidence[
                        "reference_date"
                    ],
                    existing_evidence[
                        "episode_id"
                    ].astype(str),
                    existing_evidence[
                        "config_id"
                    ].astype(str),
                )
            )

            evidence_mask = [
                (
                    str(ticker),
                    date,
                    str(episode_id),
                    str(config_id),
                )
                not in old_keys
                for (
                    ticker,
                    date,
                    episode_id,
                    config_id,
                )
                in zip(
                    evidence_to_write[
                        "ticker"
                    ],
                    evidence_to_write[
                        "reference_date"
                    ],
                    evidence_to_write[
                        "episode_id"
                    ],
                    evidence_to_write[
                        "config_id"
                    ],
                )
            ]

            evidence_history = pd.concat(
                [
                    existing_evidence,
                    evidence_to_write.loc[
                        evidence_mask
                    ],
                ],
                ignore_index=True,
                sort=False,
            )

        else:

            evidence_history = (
                evidence_to_write.copy()
            )

        evidence_history.sort_values(
            [
                "reference_date",
                "ticker",
                "episode_id",
            ],
            inplace=True,
        )

        evidence_history.reset_index(
            drop=True,
            inplace=True,
        )

    else:

        evidence_history = None


    # =================================================================
    # 12. BACKUPS + PERSISTENCIA
    # =================================================================

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    for output_path in [
        HYBRID_HISTORY_FILE,
        EPISODE_EVIDENCE_FILE,
        APP_OUTPUT_FILE,
        PREDICTION_MANIFEST_FILE,
    ]:
        backup_file(
            output_path,
            stamp,
        )

    atomic_csv(
        history,
        HYBRID_HISTORY_FILE,
    )

    if evidence_history is not None:

        atomic_csv(
            evidence_history,
            EPISODE_EVIDENCE_FILE,
        )

    # El output para la app contiene todo el historial operacional,
    # pero únicamente las columnas útiles de decisión.
    app_columns = [
        "ticker",
        "reference_date",
        "config_id",
        "baseline_predicted_direction",
        "baseline_direction_label",
        "baseline_probability_up",
        "semantic_prediction",
        "semantic_direction_label",
        "semantic_score",
        "semantic_used",
        "selected_confidence",
        "episode_count",
        "maximum_effective_support",
        "maximum_consistency",
        "mean_semantic_similarity",
        "mean_financial_similarity",
        "mean_combined_similarity",
        "baseline_semantic_disagreement",
        "final_predicted_direction",
        "final_direction_label",
        "decision_source",
        "actual_direction",
        "actual_return",
        "outcome_known_date",
        "outcome_status",
        "prediction_created_at_utc",
        "champion_effective_from",
        "research_configuration",
        "research_configuration_role",
        "operational_configuration_role",
    ]

    available_app_columns = [
        column
        for column in app_columns
        if column in history.columns
    ]

    atomic_csv(
        history[
            available_app_columns
        ],
        APP_OUTPUT_FILE,
    )


    # =================================================================
    # 13. MANIFEST
    # =================================================================

    manifest = {
        "artifact":
            "operational_hybrid_prediction_t1",

        "status":
            "validated_operational_prediction",

        "created_at_utc":
            utc_now(),

        "started_at_utc":
            started_at,

        "reference_date":
            latest_date.strftime(
                "%Y-%m-%d"
            ),

        "prediction_rows":
            10,

        "tickers":
            EXPECTED_TICKERS,

        "champion": {
            "config_id":
                CHAMPION_CONFIG_ID,

            "k":
                K,

            "alpha_semantic":
                ALPHA,

            "alpha_financial":
                FINANCIAL_WEIGHT,

            "semantic_pool":
                SEMANTIC_POOL,

            "effective_from":
                CHAMPION_EFFECTIVE_FROM,

            "role":
                "operational_prospective_champion",
        },

        "scientific_configuration": {
            "config_id":
                "K20_A70",

            "role":
                "scientific_confirmatory_frozen",

            "modified":
                False,
        },

        "daily_result": {
            "semantic_rows":
                semantic_rows,

            "baseline_fallback_rows":
                fallback_rows,

            "baseline_semantic_disagreements":
                disagreements,

            "episode_evidence_rows":
                int(
                    len(
                        evidence
                    )
                ),
        },

        "methodological_controls": {
            "same_ticker_only":
                True,

            "same_motif_required":
                False,

            "resolved_outcomes_only":
                True,

            "outcome_known_date_le_query_date":
                True,

            "self_query_excluded":
                True,

            "semantic_pool":
                SEMANTIC_POOL,

            "confidence_used_as_filter":
                False,

            "significant_movement_used_as_filter":
                False,

            "description_used":
                False,

            "baseline_used_as_fallback_only":
                True,

            "retroactive_prediction_rewrite":
                False,

            "workers":
                WORKERS,

            "workers_are_methodological_parameter":
                False,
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

            "episodes":
                sha256_file(
                    EPISODES_FILE
                ),

            "activations":
                sha256_file(
                    ACTIVATIONS_FILE
                ),

            "embeddings":
                sha256_file(
                    EMBEDDINGS_FILE
                ),

            "semantic_state_manifest":
                sha256_file(
                    SEMANTIC_STATE_MANIFEST
                ),

            "champion_challenger_state":
                sha256_file(
                    CHAMPION_STATE_FILE
                ),
        },

        "outputs": {
            "prediction_history":
                str(
                    HYBRID_HISTORY_FILE.relative_to(
                        ROOT
                    )
                ),

            "episode_evidence":
                str(
                    EPISODE_EVIDENCE_FILE.relative_to(
                        ROOT
                    )
                ),

            "app_output":
                str(
                    APP_OUTPUT_FILE.relative_to(
                        ROOT
                    )
                ),
        },

        "output_hashes": {
            "prediction_history":
                sha256_file(
                    HYBRID_HISTORY_FILE
                ),

            "app_output":
                sha256_file(
                    APP_OUTPUT_FILE
                ),
        },

        "research_modified":
            False,
    }

    if EPISODE_EVIDENCE_FILE.exists():

        manifest[
            "output_hashes"
        ][
            "episode_evidence"
        ] = sha256_file(
            EPISODE_EVIDENCE_FILE
        )

    atomic_json(
        manifest,
        PREDICTION_MANIFEST_FILE,
    )


    # =================================================================
    # 14. RESULTADO
    # =================================================================

    display_columns = [
        "ticker",
        "baseline_direction_label",
        "baseline_probability_up",
        "semantic_direction_label",
        "semantic_score",
        "selected_confidence",
        "episode_count",
        "final_direction_label",
        "decision_source",
        "outcome_status",
    ]

    print("")
    print(
        "=" * 100
    )

    print(
        f"RESULTADO OPERACIONAL {latest_date.date()}"
    )

    print(
        "=" * 100
    )

    print(
        current[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("")
    print(
        "Semantic signal rows:",
        semantic_rows,
    )

    print(
        "Baseline fallback rows:",
        fallback_rows,
    )

    print(
        "Baseline vs semantic disagreements:",
        disagreements,
    )

    print(
        "Episode evidence rows:",
        len(
            evidence
        ),
    )

    resolved_antecedents = int(
        occ[
            "target_direction_1d"
        ].isin(
            [
                0,
                1,
            ]
        ).sum()
    )

    print(
        "Resolved episode antecedents available:",
        f"{resolved_antecedents:,}",
    )

    print("")
    print(
        "Prediction history:",
        HYBRID_HISTORY_FILE.relative_to(
            ROOT
        ),
    )

    print(
        "Episode evidence:",
        EPISODE_EVIDENCE_FILE.relative_to(
            ROOT
        ),
    )

    print(
        "App output:",
        APP_OUTPUT_FILE.relative_to(
            ROOT
        ),
    )

    print(
        "Manifest:",
        PREDICTION_MANIFEST_FILE.relative_to(
            ROOT
        ),
    )

    print("")
    print(
        "RESEARCH MODIFICADO: NO"
    )

    print(
        "RETROACTIVE PREDICTIONS: NO"
    )

    print(
        "CHAMPION:",
        CHAMPION_CONFIG_ID,
    )

    print(
        "RUN_STATUS: VALIDATED_OPERATIONAL_PREDICTION"
    )


if __name__ == "__main__":
    main()
