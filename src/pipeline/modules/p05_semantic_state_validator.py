#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


# =============================================================================
# ROOT
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


# =============================================================================
# RUTAS OFICIALES
# =============================================================================

STATE_DIR = (
    ROOT
    / "data/runtime"
)

MANIFEST_DIR = (
    ROOT
    / "manifests/runtime"
)

FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

UNITS_FILE = (
    STATE_DIR
    / "semantic_units_t1.csv.gz"
)

EMBEDDING_INDEX_FILE = (
    STATE_DIR
    / "semantic_embedding_index_t1.csv.gz"
)

EMBEDDINGS_FILE = (
    STATE_DIR
    / "semantic_title_embeddings_t1.npy"
)

ASSIGNMENTS_FILE = (
    STATE_DIR
    / "semantic_unit_episode_motif_assignments_t1.csv.gz"
)

EPISODES_FILE = (
    STATE_DIR
    / "semantic_episodes_t1.csv.gz"
)

MOTIFS_FILE = (
    STATE_DIR
    / "semantic_motifs_t1.csv.gz"
)

ACTIVATIONS_FILE = (
    STATE_DIR
    / "semantic_motif_activations_t1.csv.gz"
)

STATE_MANIFEST_FILE = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)


# =============================================================================
# CONTRATO CONGELADO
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

EXPECTED_DIMENSIONS = 384

SCIENTIFIC_CUTOFF = pd.Timestamp(
    "2026-07-09"
)

EPISODE_THRESHOLD = 0.51
EPISODE_MAX_GAP = 2
MOTIF_THRESHOLD = 0.72


# =============================================================================
# UTILIDADES
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def relative(
    path: Path,
) -> str:
    return str(
        path.relative_to(
            ROOT
        )
    )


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


def parse_mixed_date(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype(
            "string"
        ).str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()


def normalize_boolean(
    series: pd.Series,
) -> pd.Series:

    if pd.api.types.is_bool_dtype(
        series
    ):
        return (
            series
            .fillna(False)
            .astype(bool)
        )

    normalized = (
        series.astype(
            "string"
        )
        .fillna("")
        .str.strip()
        .str.lower()
    )

    true_values = {
        "true",
        "1",
        "yes",
        "y",
    }

    false_values = {
        "false",
        "0",
        "no",
        "n",
        "",
        "<na>",
        "nan",
        "none",
    }

    unexpected = sorted(
        set(
            normalized.unique()
        )
        - true_values
        - false_values
    )

    if unexpected:
        raise RuntimeError(
            "Valores booleanos inesperados: "
            f"{unexpected[:20]}"
        )

    return normalized.isin(
        true_values
    )


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:

    missing = sorted(
        required
        - set(
            frame.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"{label}: faltan columnas "
            f"{missing}"
        )


def require_file(
    path: Path,
) -> None:

    if not path.exists():
        raise FileNotFoundError(
            path
        )


# =============================================================================
# MANIFEST OFICIAL
# =============================================================================

def load_manifest() -> dict:

    require_file(
        STATE_MANIFEST_FILE
    )

    manifest = json.loads(
        STATE_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest.get(
            "artifact"
        )
        != "semantic_operational_state_t1"
    ):
        raise RuntimeError(
            "Artifact inesperado en "
            "semantic_state_manifest_t1.json."
        )

    if (
        manifest.get(
            "status"
        )
        != "validated_operational_state"
    ):
        raise RuntimeError(
            "El estado semántico oficial "
            "no está validado."
        )

    if (
        manifest.get(
            "research_modified"
        )
        is not False
    ):
        raise RuntimeError(
            "El manifest declara "
            "research_modified != False."
        )

    if (
        manifest.get(
            "scientific_history_rewritten"
        )
        is not False
    ):
        raise RuntimeError(
            "El manifest declara reescritura "
            "de historia científica."
        )

    scientific_cutoff = pd.to_datetime(
        manifest.get(
            "scientific_cutoff"
        ),
        errors="coerce",
    )

    if pd.isna(
        scientific_cutoff
    ):
        raise RuntimeError(
            "scientific_cutoff inválido."
        )

    scientific_cutoff = pd.Timestamp(
        scientific_cutoff
    ).normalize()

    if scientific_cutoff != SCIENTIFIC_CUTOFF:
        raise RuntimeError(
            "Scientific cutoff cambió: "
            f"{scientific_cutoff.date()}"
        )

    contract = manifest.get(
        "semantic_contract",
        {},
    )

    if not np.isclose(
        float(
            contract.get(
                "episode_similarity_threshold",
                np.nan,
            )
        ),
        EPISODE_THRESHOLD,
    ):
        raise RuntimeError(
            "Episode threshold cambió."
        )

    if int(
        contract.get(
            "episode_maximum_session_gap",
            -1,
        )
    ) != EPISODE_MAX_GAP:
        raise RuntimeError(
            "Episode max gap cambió."
        )

    if not np.isclose(
        float(
            contract.get(
                "motif_similarity_threshold",
                np.nan,
            )
        ),
        MOTIF_THRESHOLD,
    ):
        raise RuntimeError(
            "Motif threshold cambió."
        )

    if (
        contract.get(
            "representatives_frozen"
        )
        is not True
    ):
        raise RuntimeError(
            "representatives_frozen "
            "dejó de ser True."
        )

    if (
        contract.get(
            "description_used"
        )
        is not False
    ):
        raise RuntimeError(
            "description_used dejó "
            "de ser False."
        )

    return manifest


# =============================================================================
# FINANZAS
# =============================================================================

def validate_financial() -> tuple[
    pd.DataFrame,
    pd.Timestamp,
]:

    require_file(
        FINANCIAL_FILE
    )

    frame = pd.read_csv(
        FINANCIAL_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        {
            "ticker",
            "date",
            "target_direction_1d",
            "target_return_1d",
        },
        "financial",
    )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    frame[
        "date"
    ] = parse_mixed_date(
        frame[
            "date"
        ]
    )

    if set(
        frame[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:
        raise RuntimeError(
            "Universo financiero inesperado."
        )

    if frame.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():
        raise RuntimeError(
            "Duplicados ticker-date "
            "en estado financiero."
        )

    latest_by_ticker = (
        frame.groupby(
            "ticker"
        )[
            "date"
        ]
        .max()
    )

    if (
        latest_by_ticker
        .nunique()
        != 1
    ):
        raise RuntimeError(
            "Los 10 tickers financieros "
            "no terminan en la misma fecha."
        )

    latest = pd.Timestamp(
        latest_by_ticker.iloc[
            0
        ]
    ).normalize()

    # -----------------------------------------------------------------
    # TARGET OPERACIONAL SEGURO
    #
    # La semántica no persigue necesariamente financial_max.
    # Solo puede avanzar hasta la última sesión financiera
    # que sea <= ayer en America/New_York.
    # -----------------------------------------------------------------

    # El estado financiero oficial ya controla qué sesión
    # puede considerarse cerrada y disponible operacionalmente.
    #
    # No debe aplicarse nuevamente "ayer calendario" aquí:
    # hacerlo retrasaría artificialmente una sesión al sistema
    # semántico después del cierre del mercado.
    safe_calendar_cutoff = pd.Timestamp(
        frame["date"].max()
    ).normalize()

    eligible_dates = sorted(
        frame.loc[
            frame[
                "date"
            ].le(
                safe_calendar_cutoff
            ),
            "date",
        ]
        .drop_duplicates()
        .tolist()
    )

    if not eligible_dates:

        raise RuntimeError(
            "No existe ninguna sesión financiera "
            "elegible para el target operacional."
        )

    safe_target = pd.Timestamp(
        eligible_dates[
            -1
        ]
    ).normalize()

    coverage = (
        frame.groupby(
            "date"
        )[
            "ticker"
        ]
        .nunique()
    )

    incomplete = coverage.loc[
        coverage.ne(
            len(
                EXPECTED_TICKERS
            )
        )
    ]

    if not incomplete.empty:
        raise RuntimeError(
            "Hay sesiones financieras "
            "incompletas."
        )

    return (
        frame,
        latest,
        safe_target,
    )


# =============================================================================
# UNIDADES SEMÁNTICAS
# =============================================================================

def validate_units() -> pd.DataFrame:

    require_file(
        UNITS_FILE
    )

    frame = pd.read_csv(
        UNITS_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        {
            "news_unit_id_t1",
            "ticker",
            "first_available_market_date",
            "first_session_index",
            "representative_news_id",
            "representative_source",
            "representative_canonical_title",
            "semantic_source_column",
            "description_used",
            "legacy_semantic_labels_used",
            "financial_targets_used",
        },
        "semantic_units",
    )

    frame[
        "news_unit_id_t1"
    ] = (
        frame[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    frame[
        "first_available_market_date"
    ] = parse_mixed_date(
        frame[
            "first_available_market_date"
        ]
    )

    if frame[
        "news_unit_id_t1"
    ].isna().any():
        raise RuntimeError(
            "Hay unit IDs nulos."
        )

    if frame[
        "news_unit_id_t1"
    ].eq("").any():
        raise RuntimeError(
            "Hay unit IDs vacíos."
        )

    if frame[
        "news_unit_id_t1"
    ].duplicated().any():
        raise RuntimeError(
            "Hay unidades semánticas "
            "duplicadas."
        )

    if set(
        frame[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:
        raise RuntimeError(
            "Universo semántico inesperado."
        )

    blank_titles = (
        frame[
            "representative_canonical_title"
        ]
        .astype("string")
        .fillna("")
        .str.strip()
        .eq("")
    )

    if blank_titles.any():
        raise RuntimeError(
            "Hay representative_canonical_title "
            "vacíos."
        )

    source_column = (
        frame[
            "semantic_source_column"
        ]
        .astype("string")
        .fillna("")
        .str.strip()
    )

    if not source_column.eq(
        "representative_canonical_title"
    ).all():
        raise RuntimeError(
            "semantic_source_column no es "
            "representative_canonical_title "
            "en todas las unidades."
        )

    for column in [
        "description_used",
        "legacy_semantic_labels_used",
        "financial_targets_used",
    ]:

        values = normalize_boolean(
            frame[
                column
            ]
        )

        if values.any():
            raise RuntimeError(
                f"{column}=True detectado."
            )

    session_index = pd.to_numeric(
        frame[
            "first_session_index"
        ],
        errors="raise",
    )

    if session_index.lt(
        0
    ).any():
        raise RuntimeError(
            "first_session_index negativo."
        )

    return (
        frame.sort_values(
            [
                "ticker",
                "first_session_index",
                "news_unit_id_t1",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# =============================================================================
# EMBEDDINGS
# =============================================================================

def validate_embeddings(
    units: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
]:

    require_file(
        EMBEDDING_INDEX_FILE
    )

    require_file(
        EMBEDDINGS_FILE
    )

    index = pd.read_csv(
        EMBEDDING_INDEX_FILE,
        low_memory=False,
    )

    require_columns(
        index,
        {
            "news_unit_id_t1",
            "embedding_row",
        },
        "semantic_embedding_index",
    )

    index[
        "news_unit_id_t1"
    ] = (
        index[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    if len(
        index
    ) != len(
        units
    ):
        raise RuntimeError(
            "El índice de embeddings no tiene "
            "una fila por unidad."
        )

    if index[
        "news_unit_id_t1"
    ].duplicated().any():
        raise RuntimeError(
            "Embedding index contiene "
            "unit IDs duplicados."
        )

    if set(
        index[
            "news_unit_id_t1"
        ]
    ) != set(
        units[
            "news_unit_id_t1"
        ]
    ):
        raise RuntimeError(
            "Embedding index y semantic units "
            "no contienen los mismos IDs."
        )

    index[
        "embedding_row"
    ] = pd.to_numeric(
        index[
            "embedding_row"
        ],
        errors="raise",
    ).astype(
        np.int64
    )

    embeddings = np.load(
        EMBEDDINGS_FILE,
        mmap_mode="r",
    )

    if embeddings.ndim != 2:
        raise RuntimeError(
            "Embeddings no son matriz 2D."
        )

    if embeddings.shape[
        1
    ] != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            "Dimensión de embeddings "
            f"inesperada: {embeddings.shape}"
        )

    if index[
        "embedding_row"
    ].lt(
        0
    ).any():
        raise RuntimeError(
            "embedding_row negativo."
        )

    if index[
        "embedding_row"
    ].ge(
        embeddings.shape[
            0
        ]
    ).any():
        raise RuntimeError(
            "embedding_row fuera "
            "del array."
        )

    used_rows = set(
        index[
            "embedding_row"
        ].astype(int)
    )

    expected_rows = set(
        range(
            embeddings.shape[
                0
            ]
        )
    )

    if used_rows != expected_rows:
        raise RuntimeError(
            "Existen embeddings sin uso "
            "o filas de embedding faltantes."
        )

    return (
        index,
        embeddings,
    )


# =============================================================================
# ASSIGNMENTS / EPISODES / MOTIFS / ACTIVATIONS
# =============================================================================

def validate_structure(
    units: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    for path in [
        ASSIGNMENTS_FILE,
        EPISODES_FILE,
        MOTIFS_FILE,
        ACTIVATIONS_FILE,
    ]:
        require_file(
            path
        )

    assignments = pd.read_csv(
        ASSIGNMENTS_FILE,
        low_memory=False,
    )

    episodes = pd.read_csv(
        EPISODES_FILE,
        low_memory=False,
    )

    motifs = pd.read_csv(
        MOTIFS_FILE,
        low_memory=False,
    )

    activations = pd.read_csv(
        ACTIVATIONS_FILE,
        low_memory=False,
    )

    require_columns(
        assignments,
        {
            "news_unit_id_t1",
            "episode_id",
            "motif_id",
            "embedding_row",
        },
        "assignments",
    )

    require_columns(
        episodes,
        {
            "episode_id",
            "motif_id",
            "representative_unit_id",
            "representative_embedding_row",
            "representative_title",
        },
        "episodes",
    )

    require_columns(
        motifs,
        {
            "motif_id",
            "representative_episode_id",
            "representative_unit_id",
            "representative_embedding_row",
            "representative_title",
        },
        "motifs",
    )

    if len(
        assignments
    ) != len(
        units
    ):
        raise RuntimeError(
            "Assignments no tiene una fila "
            "por unidad semántica."
        )

    assignments[
        "news_unit_id_t1"
    ] = (
        assignments[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    if assignments[
        "news_unit_id_t1"
    ].duplicated().any():
        raise RuntimeError(
            "Assignments contiene "
            "unit IDs duplicados."
        )

    if set(
        assignments[
            "news_unit_id_t1"
        ]
    ) != set(
        units[
            "news_unit_id_t1"
        ]
    ):
        raise RuntimeError(
            "Assignments y units no tienen "
            "los mismos IDs."
        )

    if episodes[
        "episode_id"
    ].duplicated().any():
        raise RuntimeError(
            "Episode IDs duplicados."
        )

    if motifs[
        "motif_id"
    ].duplicated().any():
        raise RuntimeError(
            "Motif IDs duplicados."
        )

    episode_ids = set(
        episodes[
            "episode_id"
        ].astype(str)
    )

    motif_ids = set(
        motifs[
            "motif_id"
        ].astype(str)
    )

    assignment_episode_ids = set(
        assignments[
            "episode_id"
        ].astype(str)
    )

    assignment_motif_ids = set(
        assignments[
            "motif_id"
        ].astype(str)
    )

    if not assignment_episode_ids.issubset(
        episode_ids
    ):
        raise RuntimeError(
            "Assignments referencia "
            "episodios inexistentes."
        )

    if not assignment_motif_ids.issubset(
        motif_ids
    ):
        raise RuntimeError(
            "Assignments referencia "
            "motifs inexistentes."
        )

    episode_motif_ids = set(
        episodes[
            "motif_id"
        ].astype(str)
    )

    if not episode_motif_ids.issubset(
        motif_ids
    ):
        raise RuntimeError(
            "Episodes referencia "
            "motifs inexistentes."
        )

    unit_ids = set(
        units[
            "news_unit_id_t1"
        ]
    )

    if not set(
        episodes[
            "representative_unit_id"
        ].astype(str)
    ).issubset(
        unit_ids
    ):
        raise RuntimeError(
            "Hay episode representatives "
            "fuera de units."
        )

    if not set(
        motifs[
            "representative_unit_id"
        ].astype(str)
    ).issubset(
        unit_ids
    ):
        raise RuntimeError(
            "Hay motif representatives "
            "fuera de units."
        )

    # El constructor actual produce una activación por episodio.
    if len(
        activations
    ) != len(
        episodes
    ):
        raise RuntimeError(
            "Número de activations diferente "
            "al número de episodes."
        )

    return (
        assignments,
        episodes,
        motifs,
        activations,
    )


# =============================================================================
# HASHES DEL MANIFEST
# =============================================================================

def validate_output_hashes(
    manifest: dict,
) -> None:

    declared = manifest.get(
        "outputs_sha256",
        {},
    )

    expected = {
        UNITS_FILE.name:
            UNITS_FILE,

        EMBEDDING_INDEX_FILE.name:
            EMBEDDING_INDEX_FILE,

        EMBEDDINGS_FILE.name:
            EMBEDDINGS_FILE,

        ASSIGNMENTS_FILE.name:
            ASSIGNMENTS_FILE,

        EPISODES_FILE.name:
            EPISODES_FILE,

        MOTIFS_FILE.name:
            MOTIFS_FILE,

        ACTIVATIONS_FILE.name:
            ACTIVATIONS_FILE,
    }

    if set(
        declared
    ) != set(
        expected
    ):
        raise RuntimeError(
            "outputs_sha256 del manifest "
            "no contiene exactamente "
            "los siete artefactos oficiales."
        )

    print("")
    print(
        "=" * 100
    )

    print(
        "HASHES DEL ESTADO OFICIAL"
    )

    print(
        "=" * 100
    )

    for name, path in expected.items():

        actual = sha256_file(
            path
        )

        wanted = str(
            declared[
                name
            ]
        ).strip()

        ok = (
            actual
            == wanted
        )

        print(
            f"{name:58s}",
            "OK"
            if ok
            else "MISMATCH",
        )

        if not ok:
            raise RuntimeError(
                "Hash del estado oficial cambió "
                f"sin actualizar manifest: {name}"
            )


# =============================================================================
# VALIDACIÓN INTEGRAL
# =============================================================================

def validate_state() -> dict:

    print(
        "=" * 100
    )

    print(
        "SEMÁNTICA OPERACIONAL T+1 "
        "— VALIDACIÓN DE ESTADO"
    )

    print(
        "=" * 100
    )

    print(
        "Modo:",
        "VALIDATE ONLY / NO WRITE",
    )

    print(
        "Research modificado:",
        "NO",
    )

    print(
        "description:",
        "PROHIBIDO / NO USADO",
    )

    manifest = load_manifest()

    (
        financial,
        financial_max,
        safe_target,
    ) = validate_financial()

    units = validate_units()

    (
        embedding_index,
        embeddings,
    ) = validate_embeddings(
        units
    )

    (
        assignments,
        episodes,
        motifs,
        activations,
    ) = validate_structure(
        units
    )

    counts = manifest.get(
        "counts",
        {},
    )

    observed_counts = {
        "units":
            int(
                len(
                    units
                )
            ),

        "embedding_rows":
            int(
                embeddings.shape[
                    0
                ]
            ),

        "episodes":
            int(
                len(
                    episodes
                )
            ),

        "motifs":
            int(
                len(
                    motifs
                )
            ),

        "activations":
            int(
                len(
                    activations
                )
            ),
    }

    print("")
    print(
        "=" * 100
    )

    print(
        "CONTEOS"
    )

    print(
        "=" * 100
    )

    for key, actual in observed_counts.items():

        expected = int(
            counts.get(
                key,
                -1,
            )
        )

        print(
            f"{key:20s}",
            f"actual={actual:,}",
            f"manifest={expected:,}",
        )

        if actual != expected:
            raise RuntimeError(
                f"Conteo {key} no coincide "
                "con el manifest."
            )

    if len(
        embedding_index
    ) != len(
        units
    ):
        raise RuntimeError(
            "Embedding index no conserva "
            "una fila por unidad."
        )

    manifest_end = pd.to_datetime(
        manifest.get(
            "operational_extension_end"
        ),
        errors="coerce",
    )

    if pd.isna(
        manifest_end
    ):
        raise RuntimeError(
            "operational_extension_end "
            "inválido."
        )

    manifest_end = pd.Timestamp(
        manifest_end
    ).normalize()

    operational_units = units.loc[
        units[
            "first_available_market_date"
        ].gt(
            SCIENTIFIC_CUTOFF
        )
    ].copy()

    semantic_data_max = (
        operational_units[
            "first_available_market_date"
        ].max()
        if not operational_units.empty
        else SCIENTIFIC_CUTOFF
    )

    print("")
    print(
        "=" * 100
    )

    print(
        "ALINEACIÓN TEMPORAL"
    )

    print(
        "=" * 100
    )

    print(
        "Scientific cutoff:",
        SCIENTIFIC_CUTOFF.date(),
    )

    print(
        "Unidades científicas:",
        f"{int(units['first_available_market_date'].le(SCIENTIFIC_CUTOFF).sum()):,}",
    )

    print(
        "Unidades operacionales:",
        f"{len(operational_units):,}",
    )

    print(
        "Máxima fecha en unidades operacionales:",
        semantic_data_max.date(),
    )

    print(
        "Manifest operational_extension_end:",
        manifest_end.date(),
    )

    print(
        "Financial max:",
        financial_max.date(),
    )

    print(
        "Target operacional seguro:",
        safe_target.date(),
    )

    if semantic_data_max > manifest_end:
        raise RuntimeError(
            "Hay unidades semánticas posteriores "
            "al corte declarado en manifest."
        )

    if manifest_end > safe_target:
        raise RuntimeError(
            "El estado semántico está por delante "
            "del target operacional seguro. "
            f"semantic={manifest_end.date()}, "
            f"safe_target={safe_target.date()}"
        )

    validate_output_hashes(
        manifest
    )

    aligned = (
        manifest_end
        == safe_target
    )

    summary = {
        "validated_at_utc":
            utc_now(),

        "financial_max":
            financial_max.strftime(
                "%Y-%m-%d"
            ),

        "safe_operational_target":
            safe_target.strftime(
                "%Y-%m-%d"
            ),

        "semantic_manifest_end":
            manifest_end.strftime(
                "%Y-%m-%d"
            ),

        "semantic_data_max":
            semantic_data_max.strftime(
                "%Y-%m-%d"
            ),

        "aligned":
            bool(
                aligned
            ),

        "counts":
            observed_counts,

        "research_modified":
            False,

        "description_used":
            False,
    }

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

    if aligned:

        print(
            "Estado semántico:",
            "ALINEADO",
        )

        print(
            "Actualización requerida:",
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
            "SEMANTIC_OPERATIONAL_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

    else:

        print(
            "Estado semántico:",
            "VALIDADO PERO ATRASADO",
        )

        print(
            "Actualización requerida:",
            "SÍ",
        )

        print(
            "Desde:",
            (
                manifest_end
                + pd.Timedelta(
                    days=1
                )
            ).date(),
        )

        print(
            "Hasta:",
            safe_target.date(),
        )

        print("")
        print(
            "SEMANTIC_OPERATIONAL_STATUS: "
            "UPDATE_REQUIRED"
        )

        print(
            "RUN_STATUS: UPDATE_REQUIRED"
        )

    return summary


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Valida el estado semántico oficial "
            "sin modificar archivos."
        ),
    )

    args = parser.parse_args()

    # Por seguridad, esta primera versión solo valida.
    # La escritura/promoción se añadirá después de demostrar
    # el NO-OP perfecto sobre el golden state actual.
    if not args.validate_only:

        raise RuntimeError(
            "Esta primera versión requiere "
            "--validate-only. "
            "No se permite escritura todavía."
        )

    validate_state()


if __name__ == "__main__":
    main()
