#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


# =============================================================================
# ROOT / RUTAS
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
    / "data/runtime/candidates"
    / "semantic_identity_resolution_candidate"
)

FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

SEMANTIC_UNITS_FILE = (
    STATE_DIR
    / "semantic_units_t1.csv.gz"
)

SEMANTIC_STATE_MANIFEST_FILE = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)

IDENTITY_REGISTRY_FILE = (
    STATE_DIR
    / "semantic_identity_registry_t1.csv.gz"
)

IDENTITY_REGISTRY_MANIFEST_FILE = (
    MANIFEST_DIR
    / "semantic_identity_registry_manifest_t1.json"
)

GOLDEN_BUILDER_FILE = (
    ROOT
    / "src/pipeline/modules"
    / "p05_semantic_candidate_builder.py"
)

RESOLVED_ARTICLES_FILE = (
    OUTPUT_DIR
    / "semantic_articles_identity_resolved_candidate_t1.csv.gz"
)

NEW_UNITS_FILE = (
    OUTPUT_DIR
    / "semantic_new_units_candidate_t1.csv.gz"
)

REGISTRY_DELTA_FILE = (
    OUTPUT_DIR
    / "semantic_identity_registry_delta_t1.csv.gz"
)

RESOLUTION_MANIFEST_FILE = (
    OUTPUT_DIR
    / "semantic_identity_resolution_manifest_t1.json"
)


# =============================================================================
# CONTRATO
# =============================================================================

EXPECTED_TICKERS = {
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
}

TITLE_MAX_SESSION_GAP = 20
URL_TITLE_MAX_SESSION_GAP = 60

REGISTRY_COLUMNS = [
    "news_id",
    "ticker",
    "news_available_market_date",
    "news_available_session_index",
    "canonical_title_t1",
    "canonical_url_t1",
    "news_unit_id_t1",
    "registry_source",
]

ARTICLE_OUTPUT_COLUMNS = [
    "news_id",
    "provider_family",
    "ticker",
    "published_datetime_utc",
    "news_available_market_date",
    "news_available_session_index",
    "canonical_title_t1",
    "canonical_url_t1",
    "relevance_score",
    "news_unit_id_t1",
    "candidate_status",
    "identity_resolution",
]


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


def load_json(
    path: Path,
) -> dict:

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def parse_date(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype(
            "string"
        ).str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()


def normalize_text(
    series: pd.Series,
) -> pd.Series:

    return (
        series
        .astype("string")
        .fillna("")
        .str.strip()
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

    if temporary.exists():

        temporary.unlink()

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression={
            "method":
                "gzip",

            "compresslevel":
                6,

            "mtime":
                0,
        },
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

    if temporary.exists():

        temporary.unlink()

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


def backup_output_directory() -> None:

    if not OUTPUT_DIR.exists():

        return

    if not any(
        OUTPUT_DIR.iterdir()
    ):

        return

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    destination = (
        OUTPUT_DIR.parent
        / (
            OUTPUT_DIR.name
            + "_backup_"
            + stamp
        )
    )

    shutil.copytree(
        OUTPUT_DIR,
        destination,
    )

    print(
        "Backup candidate anterior:",
        relative(
            destination
        ),
    )


# =============================================================================
# IMPORT DEL CONSTRUCTOR GOLDEN
# =============================================================================

def load_golden_builder():

    if not GOLDEN_BUILDER_FILE.exists():

        raise FileNotFoundError(
            GOLDEN_BUILDER_FILE
        )

    spec = (
        importlib.util
        .spec_from_file_location(
            "semantic_incremental_golden",
            GOLDEN_BUILDER_FILE,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            "No se pudo importar "
            "el constructor golden."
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

    for function_name in [
        "build_article_base",
        "build_identity",
        "union_consecutive_groups",
        "DisjointSet",
    ]:

        if not hasattr(
            module,
            function_name,
        ):

            raise RuntimeError(
                "El constructor golden perdió "
                f"{function_name}."
            )

    if (
        int(
            module.TITLE_MAX_SESSION_GAP
        )
        != TITLE_MAX_SESSION_GAP
    ):

        raise RuntimeError(
            "TITLE_MAX_SESSION_GAP cambió."
        )

    if (
        int(
            module.URL_TITLE_MAX_SESSION_GAP
        )
        != URL_TITLE_MAX_SESSION_GAP
    ):

        raise RuntimeError(
            "URL_TITLE_MAX_SESSION_GAP cambió."
        )

    return module


# =============================================================================
# ESTADO ACTUAL
# =============================================================================

def load_financial_dates() -> tuple[
    pd.Timestamp,
    pd.Timestamp,
]:

    if not FINANCIAL_FILE.exists():

        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    frame = pd.read_csv(
        FINANCIAL_FILE,
        usecols=[
            "ticker",
            "date",
        ],
        low_memory=False,
    )

    frame[
        "ticker"
    ] = (
        normalize_text(
            frame[
                "ticker"
            ]
        )
        .str.upper()
    )

    frame[
        "date"
    ] = parse_date(
        frame[
            "date"
        ]
    )

    if set(
        frame[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKERS:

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
            "en financiero."
        )

    latest = (
        frame.groupby(
            "ticker"
        )[
            "date"
        ]
        .max()
    )

    if latest.nunique() != 1:

        raise RuntimeError(
            "Los 10 tickers no terminan "
            "en la misma fecha."
        )

    financial_max = pd.Timestamp(
        latest.iloc[
            0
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
            "Existen sesiones financieras "
            "sin los 10 tickers."
        )

    # ------------------------------------------------------------------------
    # TARGET OPERACIONAL SEGURO
    #
    # Solo utilizamos sesiones <= ayer en Nueva York.
    # Esto permite que financial contenga una sesión más reciente
    # sin obligar a la semántica a utilizar noticias todavía incompletas.
    # ------------------------------------------------------------------------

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
            "cerrada elegible."
        )

    automatic_target = pd.Timestamp(
        eligible_dates[
            -1
        ]
    ).normalize()

    # El target es siempre interno y automático.
    # Nunca se recibe desde usuario, botón o CLI.
    target = automatic_target

    return (
        financial_max,
        target,
    )



def next_market_session_after(
    state_end: pd.Timestamp,
    safe_target: pd.Timestamp,
) -> pd.Timestamp:
    """
    Devuelve únicamente la primera sesión financiera
    posterior al estado semántico y no posterior al
    target operacional seguro.

    No recibe fechas del usuario.
    """

    frame = pd.read_csv(
        FINANCIAL_FILE,
        usecols=[
            "ticker",
            "date",
        ],
        low_memory=False,
    )

    frame[
        "ticker"
    ] = (
        normalize_text(
            frame[
                "ticker"
            ]
        )
        .str.upper()
    )

    frame[
        "date"
    ] = parse_date(
        frame[
            "date"
        ]
    )

    coverage = (
        frame.groupby(
            "date"
        )[
            "ticker"
        ]
        .nunique()
        .sort_index()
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
            "Existen sesiones financieras "
            "incompletas."
        )

    candidates = [
        pd.Timestamp(
            value
        ).normalize()
        for value in coverage.index
        if (
            pd.Timestamp(
                value
            ).normalize()
            > state_end
            and
            pd.Timestamp(
                value
            ).normalize()
            <= safe_target
        )
    ]

    if not candidates:

        raise RuntimeError(
            "No existe próxima sesión financiera "
            "entre semantic state y safe target."
        )

    return min(
        candidates
    )


def load_state_and_registry():

    for path in [
        SEMANTIC_UNITS_FILE,
        SEMANTIC_STATE_MANIFEST_FILE,
        IDENTITY_REGISTRY_FILE,
        IDENTITY_REGISTRY_MANIFEST_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    state_manifest = load_json(
        SEMANTIC_STATE_MANIFEST_FILE
    )

    registry_manifest = load_json(
        IDENTITY_REGISTRY_MANIFEST_FILE
    )

    if (
        state_manifest.get(
            "artifact"
        )
        != "semantic_operational_state_t1"
    ):

        raise RuntimeError(
            "Artifact del estado semántico "
            "inesperado."
        )

    if (
        state_manifest.get(
            "status"
        )
        != "validated_operational_state"
    ):

        raise RuntimeError(
            "Estado semántico no validado."
        )

    if (
        state_manifest.get(
            "research_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "research_modified != False."
        )

    if (
        state_manifest.get(
            "scientific_history_rewritten"
        )
        is not False
    ):

        raise RuntimeError(
            "scientific_history_rewritten "
            "!= False."
        )

    if (
        registry_manifest.get(
            "artifact"
        )
        != "semantic_identity_registry_t1"
    ):

        raise RuntimeError(
            "Artifact de identity registry "
            "inesperado."
        )

    if (
        registry_manifest.get(
            "status"
        )
        !=
        "validated_operational_identity_registry"
    ):

        raise RuntimeError(
            "Identity registry no validada."
        )

    state_end = pd.Timestamp(
        state_manifest[
            "operational_extension_end"
        ]
    ).normalize()

    registry_end = pd.Timestamp(
        registry_manifest[
            "operational_end"
        ]
    ).normalize()

    if state_end != registry_end:

        raise RuntimeError(
            "Estado semántico e identity registry "
            "no terminan en la misma fecha. "
            f"semantic={state_end.date()}, "
            f"registry={registry_end.date()}"
        )

    registry_hash = sha256_file(
        IDENTITY_REGISTRY_FILE
    )

    if (
        registry_hash
        !=
        registry_manifest[
            "output_sha256"
        ]
    ):

        raise RuntimeError(
            "Hash de identity registry "
            "no coincide con su manifest."
        )

    registry = pd.read_csv(
        IDENTITY_REGISTRY_FILE,
        low_memory=False,
    )

    require_columns(
        registry,
        set(
            REGISTRY_COLUMNS
        ),
        "identity registry",
    )

    for column in [
        "news_id",
        "ticker",
        "canonical_title_t1",
        "canonical_url_t1",
        "news_unit_id_t1",
        "registry_source",
    ]:

        registry[
            column
        ] = normalize_text(
            registry[
                column
            ]
        )

    registry[
        "ticker"
    ] = (
        registry[
            "ticker"
        ]
        .str.upper()
    )

    registry[
        "news_available_market_date"
    ] = parse_date(
        registry[
            "news_available_market_date"
        ]
    )

    registry[
        "news_available_session_index"
    ] = pd.to_numeric(
        registry[
            "news_available_session_index"
        ],
        errors="raise",
    ).astype(
        "int64"
    )

    if registry[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "Identity registry contiene "
            "news_id duplicados."
        )

    if len(
        registry
    ) != int(
        registry_manifest[
            "counts"
        ][
            "registry_rows"
        ]
    ):

        raise RuntimeError(
            "Conteo de registry no coincide "
            "con manifest."
        )

    registry_units = int(
        registry[
            "news_unit_id_t1"
        ].nunique()
    )

    expected_units = int(
        state_manifest[
            "counts"
        ][
            "units"
        ]
    )

    if registry_units != expected_units:

        raise RuntimeError(
            "La registry no cubre exactamente "
            "las unidades del estado. "
            f"registry={registry_units:,}, "
            f"state={expected_units:,}"
        )

    state_units = pd.read_csv(
        SEMANTIC_UNITS_FILE,
        usecols=[
            "news_unit_id_t1",
        ],
        low_memory=False,
    )

    state_units[
        "news_unit_id_t1"
    ] = normalize_text(
        state_units[
            "news_unit_id_t1"
        ]
    )

    state_unit_ids = set(
        state_units[
            "news_unit_id_t1"
        ]
    )

    if set(
        registry[
            "news_unit_id_t1"
        ]
    ) != state_unit_ids:

        raise RuntimeError(
            "Los unit IDs de registry y "
            "semantic_units no coinciden."
        )

    return (
        state_manifest,
        registry_manifest,
        state_end,
        registry,
        state_unit_ids,
    )


# =============================================================================
# CONTROL DE NEWS_ID YA CONOCIDOS
# =============================================================================

def validate_known_news_ids(
    article_base: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:

    known_ids = set(
        registry[
            "news_id"
        ]
    )

    known = article_base.loc[
        article_base[
            "news_id"
        ].isin(
            known_ids
        )
    ].copy()

    if known.empty:

        return article_base.copy()

    registry_known = registry[
        [
            "news_id",
            "ticker",
            "news_available_market_date",
            "news_available_session_index",
            "canonical_title_t1",
            "canonical_url_t1",
            "news_unit_id_t1",
        ]
    ].copy()

    comparison = known.merge(
        registry_known,
        on="news_id",
        how="left",
        validate="many_to_one",
        suffixes=(
            "_source",
            "_registry",
        ),
    )

    comparison[
        "news_available_market_date_source"
    ] = parse_date(
        comparison[
            "news_available_market_date_source"
        ]
    )

    checks = {
        "ticker":
            (
                comparison[
                    "ticker_source"
                ]
                .astype("string")
                .str.upper()
                .str.strip()
                ==
                comparison[
                    "ticker_registry"
                ]
                .astype("string")
                .str.upper()
                .str.strip()
            ),

        "market_date":
            (
                comparison[
                    "news_available_market_date_source"
                ]
                ==
                comparison[
                    "news_available_market_date_registry"
                ]
            ),

        "session_index":
            (
                pd.to_numeric(
                    comparison[
                        "news_available_session_index_source"
                    ],
                    errors="raise",
                )
                ==
                pd.to_numeric(
                    comparison[
                        "news_available_session_index_registry"
                    ],
                    errors="raise",
                )
            ),

        "canonical_title":
            (
                normalize_text(
                    comparison[
                        "canonical_title_t1_source"
                    ]
                )
                ==
                normalize_text(
                    comparison[
                        "canonical_title_t1_registry"
                    ]
                )
            ),

        "canonical_url":
            (
                normalize_text(
                    comparison[
                        "canonical_url_t1_source"
                    ]
                )
                ==
                normalize_text(
                    comparison[
                        "canonical_url_t1_registry"
                    ]
                )
            ),
    }

    for label, mask in checks.items():

        if not mask.all():

            bad = (
                comparison.loc[
                    ~mask,
                    "news_id",
                ]
                .astype(str)
                .head(10)
                .tolist()
            )

            raise RuntimeError(
                "KNOWN_NEWS_ID_DRIFT "
                f"({label}): {bad}"
            )

    return article_base.loc[
        ~article_base[
            "news_id"
        ].isin(
            known_ids
        )
    ].copy()


# =============================================================================
# RESOLUCIÓN DE UNA SESIÓN
# =============================================================================

def resolve_session(
    builder,
    session_articles: pd.DataFrame,
    working_registry: pd.DataFrame,
    known_unit_ids: set[str],
):

    if session_articles.empty:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            known_unit_ids,
        )

    session_value = int(
        session_articles[
            "news_available_session_index"
        ].iloc[0]
    )

    minimum_context_session = (
        session_value
        - URL_TITLE_MAX_SESSION_GAP
    )

    context = working_registry.loc[
        working_registry[
            "news_available_session_index"
        ].between(
            minimum_context_session,
            session_value,
            inclusive="both",
        )
    ].copy()

    # Solo necesitamos estas columnas para reconstruir
    # exactamente los enlaces del constructor histórico.
    context_graph = pd.DataFrame(
        {
            "news_id":
                context[
                    "news_id"
                ].astype("string"),

            "ticker":
                context[
                    "ticker"
                ].astype("string"),

            "canonical_url_t1":
                context[
                    "canonical_url_t1"
                ].astype("string"),

            "canonical_title_t1":
                context[
                    "canonical_title_t1"
                ].astype("string"),

            "news_available_session_index":
                context[
                    "news_available_session_index"
                ].astype(int),

            "published_datetime_utc":
                pd.to_datetime(
                    context[
                        "news_available_market_date"
                    ],
                    utc=True,
                    errors="raise",
                ),

            "_existing_unit_id":
                context[
                    "news_unit_id_t1"
                ].astype("string"),

            "_is_existing":
                True,
        }
    )

    new_graph = pd.DataFrame(
        {
            "news_id":
                session_articles[
                    "news_id"
                ].astype("string"),

            "ticker":
                session_articles[
                    "ticker"
                ].astype("string"),

            "canonical_url_t1":
                session_articles[
                    "canonical_url_t1"
                ].astype("string"),

            "canonical_title_t1":
                session_articles[
                    "canonical_title_t1"
                ].astype("string"),

            "news_available_session_index":
                pd.to_numeric(
                    session_articles[
                        "news_available_session_index"
                    ],
                    errors="raise",
                ).astype(int),

            "published_datetime_utc":
                pd.to_datetime(
                    session_articles[
                        "published_datetime_utc"
                    ],
                    utc=True,
                    errors="raise",
                ),

            "_existing_unit_id":
                "",

            "_is_existing":
                False,
        }
    )

    graph = pd.concat(
        [
            context_graph,
            new_graph,
        ],
        ignore_index=True,
    )

    graph.sort_values(
        [
            "ticker",
            "news_available_session_index",
            "published_datetime_utc",
            "news_id",
        ],
        inplace=True,
    )

    graph.reset_index(
        drop=True,
        inplace=True,
    )

    disjoint_set = builder.DisjointSet(
        len(
            graph
        )
    )

    builder.union_consecutive_groups(
        data=graph,
        disjoint_set=disjoint_set,
        group_columns=[
            "ticker",
            "canonical_url_t1",
            "canonical_title_t1",
        ],
        maximum_session_gap=
            URL_TITLE_MAX_SESSION_GAP,
    )

    builder.union_consecutive_groups(
        data=graph,
        disjoint_set=disjoint_set,
        group_columns=[
            "ticker",
            "canonical_title_t1",
        ],
        maximum_session_gap=
            TITLE_MAX_SESSION_GAP,
    )

    graph[
        "_component"
    ] = [
        disjoint_set.find(
            index
        )
        for index in range(
            len(
                graph
            )
        )
    ]

    assignments = {}
    resolution = {}
    new_unit_frames = []

    new_news_ids = set(
        session_articles[
            "news_id"
        ].astype(str)
    )

    relevant_components = (
        graph.loc[
            graph[
                "news_id"
            ].astype(str).isin(
                new_news_ids
            ),
            "_component",
        ]
        .drop_duplicates()
        .tolist()
    )

    for component_id in relevant_components:

        component = graph.loc[
            graph[
                "_component"
            ].eq(
                component_id
            )
        ].copy()

        component_new_ids = (
            component.loc[
                ~component[
                    "_is_existing"
                ],
                "news_id",
            ]
            .astype(str)
            .tolist()
        )

        if not component_new_ids:

            continue

        existing_units = sorted(
            set(
                component.loc[
                    component[
                        "_is_existing"
                    ],
                    "_existing_unit_id",
                ]
                .astype(str)
                .str.strip()
            )
            - {""}
        )

        if len(
            existing_units
        ) > 1:

            raise RuntimeError(
                "IDENTITY_BRIDGE_CONFLICT: "
                f"session={session_value}; "
                f"existing_units="
                f"{existing_units[:10]}; "
                f"new_news_ids="
                f"{component_new_ids[:10]}"
            )

        if len(
            existing_units
        ) == 1:

            unit_id = existing_units[
                0
            ]

            for news_id in component_new_ids:

                assignments[
                    news_id
                ] = unit_id

                resolution[
                    news_id
                ] = (
                    "MATCH_EXISTING_FROZEN_UNIT"
                )

            continue

        # ---------------------------------------------------------------------
        # Componente realmente nuevo.
        # Dejamos que EL CONSTRUCTOR GOLDEN genere
        # exactamente el UNIT_T1 y sus metadatos.
        # ---------------------------------------------------------------------

        component_base = (
            session_articles.loc[
                session_articles[
                    "news_id"
                ]
                .astype(str)
                .isin(
                    component_new_ids
                )
            ]
            .copy()
        )

        # INDEX CONTRACT — GOLDEN IDENTITY BUILDER
        # El golden builder trabaja con índices posicionales
        # contiguos. Los slices por sesión pueden conservar
        # labels procedentes del DataFrame completo.
        component_base = (
            component_base
            .copy()
            .reset_index(
                drop=True
            )
        )
        
        expected_index = pd.RangeIndex(
            start=0,
            stop=len(component_base),
            step=1,
        )
        
        if not component_base.index.equals(
            expected_index
        ):
        
            raise RuntimeError(
                "IDENTITY_INPUT_INDEX_CONTRACT_FAILED"
            )
        
        (
            component_articles,
            component_units,
            _,
        ) = builder.build_identity(
            component_base
        )

        if len(
            component_units
        ) != 1:

            raise RuntimeError(
                "El componente nuevo no produjo "
                "exactamente una unidad con el "
                "constructor golden. "
                f"session={session_value}; "
                f"units={len(component_units)}"
            )

        unit_id = str(
            component_units[
                "news_unit_id_t1"
            ].iloc[
                0
            ]
        )

        if unit_id in known_unit_ids:

            raise RuntimeError(
                "COLISIÓN DE UNIT ID: "
                f"{unit_id}"
            )

        produced_ids = set(
            component_articles[
                "news_id"
            ].astype(str)
        )

        expected_ids = set(
            component_new_ids
        )

        if produced_ids != expected_ids:

            raise RuntimeError(
                "El constructor golden no "
                "conservó exactamente los "
                "news_id del componente."
            )

        produced_unit_ids = set(
            component_articles[
                "news_unit_id_t1"
            ].astype(str)
        )

        if produced_unit_ids != {
            unit_id
        }:

            raise RuntimeError(
                "El constructor golden produjo "
                "más de un unit ID en un "
                "componente conectado."
            )

        for news_id in component_new_ids:

            assignments[
                news_id
            ] = unit_id

            resolution[
                news_id
            ] = "CREATE_NEW_FROZEN_UNIT"

        new_unit_frames.append(
            component_units.copy()
        )

        known_unit_ids = set(
            known_unit_ids
        )

        known_unit_ids.add(
            unit_id
        )

    if set(
        assignments
    ) != new_news_ids:

        missing = sorted(
            new_news_ids
            - set(
                assignments
            )
        )

        raise RuntimeError(
            "No se resolvieron todos "
            "los artículos nuevos: "
            f"{missing[:20]}"
        )

    resolved = session_articles.copy()

    resolved[
        "news_unit_id_t1"
    ] = (
        resolved[
            "news_id"
        ]
        .astype(str)
        .map(
            assignments
        )
    )

    resolved[
        "candidate_status"
    ] = (
        "identity_valid_candidate"
    )

    resolved[
        "identity_resolution"
    ] = (
        resolved[
            "news_id"
        ]
        .astype(str)
        .map(
            resolution
        )
    )

    require_columns(
        resolved,
        set(
            ARTICLE_OUTPUT_COLUMNS
        ),
        "artículos resueltos",
    )

    resolved = resolved[
        ARTICLE_OUTPUT_COLUMNS
    ].copy()

    delta = pd.DataFrame(
        {
            "news_id":
                resolved[
                    "news_id"
                ],

            "ticker":
                resolved[
                    "ticker"
                ],

            "news_available_market_date":
                resolved[
                    "news_available_market_date"
                ],

            "news_available_session_index":
                resolved[
                    "news_available_session_index"
                ],

            "canonical_title_t1":
                resolved[
                    "canonical_title_t1"
                ],

            "canonical_url_t1":
                resolved[
                    "canonical_url_t1"
                ],

            "news_unit_id_t1":
                resolved[
                    "news_unit_id_t1"
                ],

            "registry_source":
                resolved[
                    "identity_resolution"
                ].map(
                    {
                        "MATCH_EXISTING_FROZEN_UNIT":
                            "operational_incremental_existing_unit",

                        "CREATE_NEW_FROZEN_UNIT":
                            "operational_incremental_new_unit",
                    }
                ),
        }
    )

    if new_unit_frames:

        new_units = pd.concat(
            new_unit_frames,
            ignore_index=True,
        )

    else:

        new_units = pd.DataFrame()

    return (
        resolved,
        new_units,
        delta,
        known_unit_ids,
    )


# =============================================================================
# PROCESO COMPLETO
# =============================================================================

def run():

    print("=" * 100)
    print("RESOLUCIÓN DE IDENTIDAD SEMÁNTICA OPERACIONAL T+1")
    print("=" * 100)

    print(
        "Modo:",
        "CANDIDATE ONLY / NO STATE WRITE",
    )

    print(
        "Title gap:",
        TITLE_MAX_SESSION_GAP,
    )

    print(
        "URL+title gap:",
        URL_TITLE_MAX_SESSION_GAP,
    )

    print(
        "description:",
        "NO USADO",
    )

    print(
        "targets financieros:",
        "NO USADOS",
    )

    print(
        "Research:",
        "NO MODIFICADO",
    )

    (
        state_manifest,
        registry_manifest,
        state_end,
        registry,
        state_unit_ids,
    ) = load_state_and_registry()

    (
        financial_end,
        safe_target_end,
    ) = load_financial_dates()

    print("")
    print(
        "Semantic state hasta:",
        state_end.date(),
    )

    print(
        "Identity registry hasta:",
        pd.Timestamp(
            registry_manifest[
                "operational_end"
            ]
        ).date(),
    )

    print(
        "Financial state hasta:",
        financial_end.date(),
    )

    print(
        "Target operacional seguro:",
        safe_target_end.date(),
    )

    if state_end > safe_target_end:

        raise RuntimeError(
            "Semantic state está por delante "
            "del target operacional seguro."
        )

    if state_end == safe_target_end:

        target_end = safe_target_end

    else:

        target_end = next_market_session_after(
            state_end,
            safe_target_end,
        )

        print(
            "Target incremental:",
            target_end.date(),
        )

    if state_end > safe_target_end:

        raise RuntimeError(
            "Estado semántico por delante "
            "del financiero."
        )

    # =========================================================================
    # NO-OP
    # =========================================================================

    if state_end == safe_target_end:

        print("")
        print(
            "Sesiones nuevas:",
            0,
        )

        print(
            "Candidate requerido:",
            "NO",
        )

        print(
            "Registry modificada:",
            "NO",
        )

        print(
            "Semantic state modificado:",
            "NO",
        )

        print(
            "Research modificado:",
            "NO",
        )

        print("")
        print(
            "IDENTITY_RESOLUTION_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    # =========================================================================
    # CONSTRUCCIÓN DE ARTÍCULOS CON EL GOLDEN BUILDER
    # =========================================================================

    builder = load_golden_builder()

    start_date = (
        state_end
        + pd.Timedelta(
            days=1
        )
    )

    (
        article_base,
        source_meta,
    ) = builder.build_article_base(
        start_date,
        target_end,
    )

    if article_base.empty:

        print("")
        print(
            "Artículos nuevos disponibles:",
            0,
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print("")
        print(
            "IDENTITY_RESOLUTION_STATUS: "
            "NO_ARTICLES_REQUIRES_COVERAGE_CHECK"
        )

        print(
            "RUN_STATUS: "
            "COVERAGE_CHECK_REQUIRED"
        )

        return

    required_article_columns = {
        "news_id",
        "provider_family",
        "ticker",
        "published_datetime_utc",
        "news_available_market_date",
        "news_available_session_index",
        "canonical_title_t1",
        "canonical_url_t1",
        "relevance_score",
    }

    require_columns(
        article_base,
        required_article_columns,
        "article base golden",
    )

    article_base[
        "news_id"
    ] = normalize_text(
        article_base[
            "news_id"
        ]
    )

    article_base[
        "ticker"
    ] = (
        normalize_text(
            article_base[
                "ticker"
            ]
        )
        .str.upper()
    )

    article_base[
        "canonical_title_t1"
    ] = normalize_text(
        article_base[
            "canonical_title_t1"
        ]
    )

    article_base[
        "canonical_url_t1"
    ] = normalize_text(
        article_base[
            "canonical_url_t1"
        ]
    )

    article_base[
        "news_available_market_date"
    ] = parse_date(
        article_base[
            "news_available_market_date"
        ]
    )

    article_base[
        "news_available_session_index"
    ] = pd.to_numeric(
        article_base[
            "news_available_session_index"
        ],
        errors="raise",
    ).astype(
        "int64"
    )

    if article_base[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "El article base golden contiene "
            "news_id duplicados."
        )

    if set(
        article_base[
            "ticker"
        ].unique()
    ) - EXPECTED_TICKERS:

        raise RuntimeError(
            "Hay tickers fuera del universo."
        )

    if (
        article_base[
            "canonical_title_t1"
        ]
        .eq("")
        .any()
    ):

        raise RuntimeError(
            "Canonical title vacío."
        )

    if not article_base[
        "news_available_market_date"
    ].gt(
        state_end
    ).all():

        raise RuntimeError(
            "El candidate contiene artículos "
            "de fechas ya promovidas."
        )

    if article_base[
        "news_available_market_date"
    ].gt(
        target_end
    ).any():

        raise RuntimeError(
            "El candidate supera "
            "financial_end."
        )

    # =========================================================================
    # NEWS IDS YA CONOCIDOS:
    # validar identidad y retirarlos del incremental.
    # =========================================================================

    rows_before_known_filter = len(
        article_base
    )

    article_base = validate_known_news_ids(
        article_base,
        registry,
    )

    known_rows_skipped = (
        rows_before_known_filter
        - len(
            article_base
        )
    )

    if article_base.empty:

        print("")
        print(
            "Todos los artículos del rango "
            "ya estaban registrados."
        )

        print(
            "Known rows skipped:",
            known_rows_skipped,
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print("")
        print(
            "RUN_STATUS: "
            "NO_NEW_IDENTITY_ROWS"
        )

        return

    # =========================================================================
    # SESIÓN POR SESIÓN
    # =========================================================================

    working_registry = registry.copy()

    known_unit_ids = set(
        state_unit_ids
    )

    all_resolved = []
    all_new_units = []
    all_registry_delta = []

    session_values = sorted(
        article_base[
            "news_available_session_index"
        ]
        .unique()
        .tolist()
    )

    print("")
    print("=" * 100)
    print("PROCESAMIENTO CRONOLÓGICO")
    print("=" * 100)

    for session_value in session_values:

        current = article_base.loc[
            article_base[
                "news_available_session_index"
            ].eq(
                session_value
            )
        ].copy()

        market_dates = (
            current[
                "news_available_market_date"
            ]
            .drop_duplicates()
            .tolist()
        )

        if len(
            market_dates
        ) != 1:

            raise RuntimeError(
                "Una sesión contiene más "
                "de una market date."
            )

        market_date = pd.Timestamp(
            market_dates[
                0
            ]
        ).normalize()

        (
            resolved,
            new_units,
            registry_delta,
            known_unit_ids,
        ) = resolve_session(
            builder,
            current,
            working_registry,
            known_unit_ids,
        )

        existing_matches = int(
            resolved[
                "identity_resolution"
            ]
            .eq(
                "MATCH_EXISTING_FROZEN_UNIT"
            )
            .sum()
        )

        new_unit_articles = int(
            resolved[
                "identity_resolution"
            ]
            .eq(
                "CREATE_NEW_FROZEN_UNIT"
            )
            .sum()
        )

        new_unit_count = int(
            new_units[
                "news_unit_id_t1"
            ].nunique()
            if not new_units.empty
            else 0
        )

        print(
            f"{market_date.date()} | "
            f"session={session_value} | "
            f"articles={len(current):,} | "
            f"existing={existing_matches:,} | "
            f"new_unit_articles={new_unit_articles:,} | "
            f"new_units={new_unit_count:,}"
        )

        all_resolved.append(
            resolved
        )

        if not new_units.empty:

            all_new_units.append(
                new_units
            )

        all_registry_delta.append(
            registry_delta
        )

        # Las siguientes sesiones del MISMO catch-up
        # ya deben conocer las decisiones tomadas aquí.
        working_registry = pd.concat(
            [
                working_registry,
                registry_delta,
            ],
            ignore_index=True,
        )

    resolved_articles = pd.concat(
        all_resolved,
        ignore_index=True,
    )

    registry_delta = pd.concat(
        all_registry_delta,
        ignore_index=True,
    )

    if all_new_units:

        new_units = pd.concat(
            all_new_units,
            ignore_index=True,
        )

    else:

        new_units = pd.DataFrame()

    # =========================================================================
    # AUDITORÍA FINAL
    # =========================================================================

    if resolved_articles[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicados en resolved articles."
        )

    if registry_delta[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicados en registry delta."
        )

    if set(
        resolved_articles[
            "news_id"
        ]
    ) != set(
        registry_delta[
            "news_id"
        ]
    ):

        raise RuntimeError(
            "Resolved articles y registry delta "
            "no tienen los mismos news_id."
        )

    old_news_ids = set(
        registry[
            "news_id"
        ]
    )

    overlap = (
        set(
            registry_delta[
                "news_id"
            ]
        )
        & old_news_ids
    )

    if overlap:

        raise RuntimeError(
            "Registry delta intenta reinsertar "
            "news_id históricos."
        )

    if not new_units.empty:

        if new_units[
            "news_unit_id_t1"
        ].duplicated().any():

            raise RuntimeError(
                "Nuevos unit IDs duplicados."
            )

        collision = (
            set(
                new_units[
                    "news_unit_id_t1"
                ]
            )
            & state_unit_ids
        )

        if collision:

            raise RuntimeError(
                "Nuevos unit IDs colisionan "
                "con estado histórico."
            )

        for column in [
            "description_used",
            "legacy_semantic_labels_used",
            "financial_targets_used",
        ]:

            if (
                new_units[
                    column
                ]
                .astype(bool)
                .any()
            ):

                raise RuntimeError(
                    f"{column}=True detectado."
                )

    matched_existing = int(
        resolved_articles[
            "identity_resolution"
        ]
        .eq(
            "MATCH_EXISTING_FROZEN_UNIT"
        )
        .sum()
    )

    created_articles = int(
        resolved_articles[
            "identity_resolution"
        ]
        .eq(
            "CREATE_NEW_FROZEN_UNIT"
        )
        .sum()
    )

    created_units = int(
        new_units[
            "news_unit_id_t1"
        ].nunique()
        if not new_units.empty
        else 0
    )

    # =========================================================================
    # OUTPUT CANDIDATE ÚNICAMENTE
    # =========================================================================

    backup_output_directory()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_csv(
        resolved_articles,
        RESOLVED_ARTICLES_FILE,
    )

    atomic_csv(
        registry_delta,
        REGISTRY_DELTA_FILE,
    )

    if not new_units.empty:

        atomic_csv(
            new_units,
            NEW_UNITS_FILE,
        )

    elif NEW_UNITS_FILE.exists():

        NEW_UNITS_FILE.unlink()

    manifest = {
        "artifact":
            "semantic_identity_resolution_candidate_t1",

        "status":
            "validated_candidate_no_promotion",

        "created_at_utc":
            utc_now(),

        "range": {
            "previous_semantic_end":
                state_end.strftime(
                    "%Y-%m-%d"
                ),

            "target_operational_end":
                target_end.strftime(
                    "%Y-%m-%d"
                ),

            "financial_state_end":
                financial_end.strftime(
                    "%Y-%m-%d"
                ),

            "sessions_processed":
                int(
                    len(
                        session_values
                    )
                ),
        },

        "identity_contract": {
            "title_max_session_gap":
                TITLE_MAX_SESSION_GAP,

            "url_title_max_session_gap":
                URL_TITLE_MAX_SESSION_GAP,

            "existing_unit_ids_frozen":
                True,

            "session_by_session_processing":
                True,

            "bridge_conflict_allowed":
                False,

            "description_used":
                False,

            "financial_targets_used":
                False,

            "retroactive_rewrite_allowed":
                False,
        },

        "counts": {
            "source_rows_before_known_filter":
                int(
                    rows_before_known_filter
                ),

            "known_news_ids_skipped":
                int(
                    known_rows_skipped
                ),

            "resolved_new_articles":
                int(
                    len(
                        resolved_articles
                    )
                ),

            "articles_matched_existing_unit":
                matched_existing,

            "articles_creating_new_units":
                created_articles,

            "new_units":
                created_units,

            "registry_delta_rows":
                int(
                    len(
                        registry_delta
                    )
                ),
        },

        "inputs": {
            "identity_registry":
                relative(
                    IDENTITY_REGISTRY_FILE
                ),

            "semantic_units":
                relative(
                    SEMANTIC_UNITS_FILE
                ),

            "semantic_state_manifest":
                relative(
                    SEMANTIC_STATE_MANIFEST_FILE
                ),

            "golden_builder":
                relative(
                    GOLDEN_BUILDER_FILE
                ),
        },

        "input_sha256": {
            "identity_registry":
                sha256_file(
                    IDENTITY_REGISTRY_FILE
                ),

            "semantic_units":
                sha256_file(
                    SEMANTIC_UNITS_FILE
                ),

            "semantic_state_manifest":
                sha256_file(
                    SEMANTIC_STATE_MANIFEST_FILE
                ),

            "golden_builder":
                sha256_file(
                    GOLDEN_BUILDER_FILE
                ),
        },

        "outputs": {
            "resolved_articles":
                relative(
                    RESOLVED_ARTICLES_FILE
                ),

            "new_units":
                (
                    relative(
                        NEW_UNITS_FILE
                    )
                    if not new_units.empty
                    else None
                ),

            "registry_delta":
                relative(
                    REGISTRY_DELTA_FILE
                ),
        },

        "state_modified":
            False,

        "registry_modified":
            False,

        "research_modified":
            False,

        "promotion_allowed":
            False,
    }

    atomic_json(
        manifest,
        RESOLUTION_MANIFEST_FILE,
    )

    print("")
    print("=" * 100)
    print("RESULTADO")
    print("=" * 100)

    print(
        "Sesiones procesadas:",
        len(
            session_values
        ),
    )

    print(
        "Artículos nuevos resueltos:",
        f"{len(resolved_articles):,}",
    )

    print(
        "Asociados a unidad congelada:",
        f"{matched_existing:,}",
    )

    print(
        "Artículos en unidades nuevas:",
        f"{created_articles:,}",
    )

    print(
        "Unidades nuevas:",
        f"{created_units:,}",
    )

    print(
        "Registry delta:",
        f"{len(registry_delta):,}",
    )

    print(
        "Bridge conflicts:",
        0,
    )

    print(
        "Semantic state modificado:",
        "NO",
    )

    print(
        "Identity registry modificada:",
        "NO",
    )

    print(
        "Research modificado:",
        "NO",
    )

    print("")
    print(
        "IDENTITY_RESOLUTION_STATUS: "
        "VALIDATED_CANDIDATE"
    )

    print(
        "RUN_STATUS: "
        "VALIDATED_SEMANTIC_IDENTITY_RESOLUTION"
    )


if __name__ == "__main__":

    run()
