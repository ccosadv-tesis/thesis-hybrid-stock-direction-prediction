#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd


# =============================================================================
# PROYECTO
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


# =============================================================================
# RUTAS
# =============================================================================

STATE_DIR = (
    ROOT
    / "data/runtime"
)

CANDIDATE_DIR = (
    ROOT
    / "data/runtime/candidates"
    / "semantic_incremental_candidate"
)

NEWSAPI_DIR = (
    ROOT
    / "data/runtime/candidates"
    / "newsapi_backfill_candidate"
)


FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

GDELT_FILE = (
    STATE_DIR
    / "gdelt_events_canonical_t1.csv.gz"
)

NEWSAPI_FILE = (
    NEWSAPI_DIR
    / "newsapi_events_candidate_t1.csv.gz"
)

STATE_MANIFEST_FILE = (
    STATE_DIR
    / "../manifests"
    / "semantic_state_manifest_t1.json"
).resolve()

PREFLIGHT_MANIFEST_FILE = (
    CANDIDATE_DIR
    / "semantic_preflight_manifest_t1.json"
)


# Candidate validado que NO se sobrescribe en esta fase.
VALIDATED_ARTICLES_FILE = (
    CANDIDATE_DIR
    / "semantic_articles_candidate_t1.csv.gz"
)

VALIDATED_UNITS_FILE = (
    CANDIDATE_DIR
    / "semantic_units_candidate_t1.csv.gz"
)


# =============================================================================
# CONTRATO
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

MARKET_TIMEZONE = (
    "America/New_York"
)

CUTOFF_HOUR_ET = 16
CUTOFF_MINUTE_ET = 0

TITLE_MAX_SESSION_GAP = 20
URL_TITLE_MAX_SESSION_GAP = 60

REPRODUCTION_START = pd.Timestamp(
    "2026-07-10"
)

REPRODUCTION_END = pd.Timestamp(
    "2026-08-10"
)

EXPECTED_REPRODUCTION_ARTICLES = 6_086
EXPECTED_REPRODUCTION_UNITS = 5_917

EXPECTED_PROVIDER_COUNTS = {
    "gdelt": 4_989,
    "newsapi": 1_097,
}


# =============================================================================
# UTILIDADES OPERACIONALES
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


def load_semantic_state_manifest() -> dict:

    if not STATE_MANIFEST_FILE.exists():

        raise FileNotFoundError(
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
        !=
        "semantic_operational_state_t1"
    ):

        raise RuntimeError(
            "Artifact semántico oficial inesperado."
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
            "El manifest semántico declara "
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

    contract = manifest.get(
        "semantic_contract",
        {}
    )

    if (
        contract.get(
            "description_used"
        )
        is not False
    ):

        raise RuntimeError(
            "description_used dejó de ser False."
        )

    return manifest


def load_financial_max_date() -> pd.Timestamp:

    if not FINANCIAL_FILE.exists():

        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    financial = pd.read_csv(
        FINANCIAL_FILE,
        usecols=[
            "ticker",
            "date",
        ],
        low_memory=False,
    )

    financial[
        "ticker"
    ] = normalize_ticker(
        financial[
            "ticker"
        ]
    )

    financial[
        "date"
    ] = parse_mixed_date(
        financial[
            "date"
        ]
    )

    if set(
        financial[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Universo financiero inesperado."
        )

    if financial.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "Duplicados ticker-date financieros."
        )

    latest = (
        financial.groupby(
            "ticker"
        )[
            "date"
        ]
        .max()
    )

    if latest.nunique() != 1:

        raise RuntimeError(
            "Los 10 tickers financieros "
            "no terminan en la misma fecha."
        )

    return pd.Timestamp(
        latest.iloc[
            0
        ]
    ).normalize()


def backup_previous_candidate() -> None:

    if not CANDIDATE_DIR.exists():
        return

    # No respaldamos una carpeta inexistente/vacía.
    if not any(
        CANDIDATE_DIR.iterdir()
    ):
        return

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_dir = (
        CANDIDATE_DIR.parent
        / (
            CANDIDATE_DIR.name
            + "_backup_"
            + stamp
        )
    )

    shutil.copytree(
        CANDIDATE_DIR,
        backup_dir,
    )

    print(
        "Candidate anterior respaldado:",
        relative(
            backup_dir
        ),
    )


# =============================================================================
# IDENTIDAD EXACTA HISTÓRICA
# =============================================================================

BOILERPLATE_TOKENS = {
    "www",
    "http",
    "https",
    "com",
    "html",
    "htm",
    "article",
    "articles",
    "news",
    "release",
    "releases",
    "story",
    "stories",
    "source",
    "content",
    "ext",
}


GENERIC_PATTERNS = [
    r"^tag [a-z0-9 ]+$",
    r"\binvesting stock\b",
    r"\bstock quotes company news\b",
    r"\bstock buy now\b",
    r"\bcompany news and chart analysis\b",
    r"\bresearch [a-z0-9]+ stock buy now\b",
]


class DisjointSet:

    def __init__(
        self,
        size: int,
    ) -> None:

        self.parent = list(
            range(
                size
            )
        )

        self.rank = [
            0
        ] * size


    def find(
        self,
        value: int,
    ) -> int:

        if (
            self.parent[
                value
            ]
            != value
        ):

            self.parent[
                value
            ] = self.find(
                self.parent[
                    value
                ]
            )

        return self.parent[
            value
        ]


    def union(
        self,
        left: int,
        right: int,
    ) -> None:

        root_left = self.find(
            left
        )

        root_right = self.find(
            right
        )

        if root_left == root_right:
            return

        if (
            self.rank[
                root_left
            ]
            <
            self.rank[
                root_right
            ]
        ):

            (
                root_left,
                root_right,
            ) = (
                root_right,
                root_left,
            )

        self.parent[
            root_right
        ] = root_left

        if (
            self.rank[
                root_left
            ]
            ==
            self.rank[
                root_right
            ]
        ):

            self.rank[
                root_left
            ] += 1


def canonicalize_text(
    value,
) -> str:

    text = (
        ""
        if pd.isna(
            value
        )
        else str(
            value
        )
    )

    # NFKD conserva la base latina de caracteres acentuados.
    # Se eliminan únicamente marcas combinantes; otros caracteres
    # no ASCII actuarán después como separadores. Esto reproduce,
    # entre otros, los casos validados:
    #
    # Google検索は売上17％アップでAI事業以外も好調
    # -> "google 17 ai"
    #
    # Appleが2026年度第3四半期...iPhone・Mac...iPad...
    # -> "apple 2026 3 iphone mac ipad"
    text = unicodedata.normalize(
        "NFKD",
        text,
    )

    text = "".join(
        character
        for character
        in text
        if not unicodedata.combining(
            character
        )
    )

    text = text.lower()

    text = re.sub(
        r"https?://",
        " ",
        text,
    )

    # Contrato del preflight operacional:
    # solo tokens a-z / 0-9; puntuación y cualquier otro
    # carácter actúan como separadores.
    #
    # Importante: NO se eliminan tokens como www/com/html.
    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def canonicalize_url(
    value,
) -> str:

    if pd.isna(
        value
    ):
        return ""

    raw = str(
        value
    ).strip()

    if not raw:
        return ""

    if not re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        raw,
    ):
        raw = (
            "https://"
            + raw
        )

    try:

        parsed = urlsplit(
            raw
        )

        scheme = (
            parsed.scheme
            .lower()
            .strip()
        )

        hostname = (
            parsed.hostname
            or ""
        ).lower()

        port = parsed.port

    except (
        ValueError,
        AttributeError,
    ):
        return ""

    if not hostname:
        return ""

    host = (
        hostname
        .removeprefix(
            "www."
        )
    )

    # El candidate operacional elimina únicamente
    # los puertos estándar correspondientes al esquema.
    #
    # https://example.com:443/x -> example.com/x
    # http://example.com:80/x   -> example.com/x
    # Puerto no estándar        -> se conserva.
    standard_port = (
        (
            scheme
            == "https"
            and port
            == 443
        )
        or
        (
            scheme
            == "http"
            and port
            == 80
        )
    )

    if (
        port is not None
        and not standard_port
    ):
        host = (
            host
            + f":{port}"
        )

    # IMPORTANTE:
    # el path del preflight operacional conserva case.
    #
    # /Opinion/...       permanece /Opinion/...
    # /collectConsent    permanece /collectConsent
    #
    # No aplicar .lower() al path.
    # El contrato operacional conserva el percent-encoding
    # original del path.
    #
    # %C3%A5 permanece %C3%A5
    # %E2%80%91 permanece %E2%80%91
    path = (
        parsed.path
        or ""
    )

    path = re.sub(
        r"/+",
        "/",
        path,
    )

    # En URLs normales eliminamos slash final.
    # Para raíz "/" se conserva explícitamente:
    # cubre el único edge case detectado en el snapshot.
    if path != "/":
        path = path.rstrip(
            "/"
        )

    # Query y fragment se excluyen deliberadamente.
    # Ejemplo:
    # /collectConsent?sessionId=...
    # -> /collectConsent
    return (
        host
        + path
    )


def union_consecutive_groups(
    data: pd.DataFrame,
    disjoint_set: DisjointSet,
    group_columns: list[str],
    maximum_session_gap: int,
) -> int:

    usable = (
        data.copy()
    )

    for column in group_columns:

        usable = usable.loc[
            usable[
                column
            ]
            .astype(
                "string"
            )
            .fillna(
                ""
            )
            .str.strip()
            .ne(
                ""
            )
        ].copy()

    grouped = (
        usable.groupby(
            group_columns,
            sort=False,
            dropna=False,
        )
    )

    connected = 0

    for _, group in grouped:

        if len(
            group
        ) < 2:

            continue

        ordered = (
            group.sort_values(
                [
                    "news_available_session_index",
                    "published_datetime_utc",
                ]
            )
        )

        indices = (
            ordered.index
            .to_numpy()
        )

        sessions = (
            ordered[
                "news_available_session_index"
            ]
            .astype(
                int
            )
            .to_numpy()
        )

        for position in range(
            1,
            len(
                indices
            ),
        ):

            gap = int(
                sessions[
                    position
                ]
                -
                sessions[
                    position
                    - 1
                ]
            )

            if (
                gap
                <=
                maximum_session_gap
            ):

                disjoint_set.union(
                    int(
                        indices[
                            position
                            - 1
                        ]
                    ),
                    int(
                        indices[
                            position
                        ]
                    ),
                )

                connected += 1

    return connected


def build_unit_ids(
    data: pd.DataFrame,
    disjoint_set: DisjointSet,
) -> dict[int, str]:

    members_by_root: dict[
        int,
        list[int],
    ] = {}

    for index in range(
        len(
            data
        )
    ):

        root = (
            disjoint_set.find(
                index
            )
        )

        members_by_root.setdefault(
            root,
            [],
        ).append(
            index
        )

    mapping: dict[
        int,
        str,
    ] = {}

    for members in (
        members_by_root.values()
    ):

        news_ids = sorted(
            data.loc[
                members,
                "news_id",
            ]
            .astype(
                str
            )
            .tolist()
        )

        digest = (
            hashlib.sha1(
                "|".join(
                    news_ids
                ).encode(
                    "utf-8"
                )
            )
            .hexdigest()[
                :16
            ]
        )

        unit_id = (
            f"UNIT_T1_{digest}"
        )

        for index in members:

            mapping[
                index
            ] = unit_id

    return mapping


# =============================================================================
# UTILIDADES
# =============================================================================

def normalize_ticker(
    series: pd.Series,
) -> pd.Series:

    return (
        series.astype(
            "string"
        )
        .str.upper()
        .str.strip()
    )


def parse_mixed_date(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype(
            "string"
        ).str.strip(),
        format="mixed",
        errors="coerce",
    ).dt.normalize()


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


def normalized_string(
    series: pd.Series,
) -> pd.Series:

    return (
        series.astype(
            "string"
        )
        .fillna(
            ""
        )
        .str.strip()
    )


# =============================================================================
# CALENDARIO FINANCIERO
# =============================================================================

def load_market_calendar() -> dict[
    str,
    pd.DataFrame,
]:

    if not FINANCIAL_FILE.exists():

        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    financial = pd.read_csv(
        FINANCIAL_FILE,
        low_memory=False,
        usecols=[
            "ticker",
            "date",
        ],
    )

    financial[
        "ticker"
    ] = normalize_ticker(
        financial[
            "ticker"
        ]
    )

    financial[
        "date"
    ] = parse_mixed_date(
        financial[
            "date"
        ]
    )

    if (
        financial[
            "date"
        ].isna().any()
    ):

        raise RuntimeError(
            "Hay fechas financieras inválidas."
        )

    if set(
        financial[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Universo financiero inesperado."
        )

    if financial.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "Calendario financiero contiene "
            "duplicados ticker-date."
        )

    calendars = {}

    for ticker in EXPECTED_TICKERS:

        block = (
            financial.loc[
                financial[
                    "ticker"
                ].eq(
                    ticker
                ),
                [
                    "date",
                ],
            ]
            .sort_values(
                "date"
            )
            .drop_duplicates()
            .reset_index(
                drop=True
            )
        )

        block[
            "session_index"
        ] = np.arange(
            len(
                block
            ),
            dtype=np.int64,
        )

        calendars[
            ticker
        ] = block

    latest = {
        ticker:
            calendars[
                ticker
            ][
                "date"
            ].max()
        for ticker
        in EXPECTED_TICKERS
    }

    if len(
        set(
            latest.values()
        )
    ) != 1:

        raise RuntimeError(
            "Los calendarios financieros "
            "no terminan en la misma sesión."
        )

    return calendars


# =============================================================================
# NORMALIZACIÓN DE FUENTES
# =============================================================================

def load_gdelt() -> pd.DataFrame:

    if not GDELT_FILE.exists():

        raise FileNotFoundError(
            GDELT_FILE
        )

    frame = pd.read_csv(
        GDELT_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        {
            "news_id",
            "ticker",
            "published_datetime",
            "source",
            "title",
            "url",
            "relevance_score",
            "source_quality_score",
        },
        "GDELT",
    )

    result = pd.DataFrame(
        {
            "news_id":
                normalized_string(
                    frame[
                        "news_id"
                    ]
                ),

            "provider_family":
                "gdelt",

            "ticker":
                normalize_ticker(
                    frame[
                        "ticker"
                    ]
                ),

            "published_datetime_utc":
                pd.to_datetime(
                    frame[
                        "published_datetime"
                    ],
                    format="mixed",
                    errors="coerce",
                    utc=True,
                ),

            "source":
                normalized_string(
                    frame[
                        "source"
                    ]
                ),

            "title":
                normalized_string(
                    frame[
                        "title"
                    ]
                ),

            "url":
                normalized_string(
                    frame[
                        "url"
                    ]
                ),

            "relevance_score":
                pd.to_numeric(
                    frame[
                        "relevance_score"
                    ],
                    errors="coerce",
                ),

            "source_quality_score":
                pd.to_numeric(
                    frame[
                        "source_quality_score"
                    ],
                    errors="coerce",
                ).fillna(
                    0.0
                ),
        }
    )

    return result


def load_newsapi() -> pd.DataFrame:

    if not NEWSAPI_FILE.exists():

        return pd.DataFrame(
            columns=[
                "news_id",
                "provider_family",
                "ticker",
                "published_datetime_utc",
                "source",
                "title",
                "url",
                "relevance_score",
                "source_quality_score",
            ]
        )

    frame = pd.read_csv(
        NEWSAPI_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        {
            "news_id",
            "published_date",
            "published_time",
            "ticker",
            "source",
            "title",
            "url",
            "relevance_score",
        },
        "NewsAPI",
    )

    timestamp_text = (
        normalized_string(
            frame[
                "published_date"
            ]
        )
        + " "
        + normalized_string(
            frame[
                "published_time"
            ]
        )
    )

    result = pd.DataFrame(
        {
            "news_id":
                normalized_string(
                    frame[
                        "news_id"
                    ]
                ),

            "provider_family":
                "newsapi",

            "ticker":
                normalize_ticker(
                    frame[
                        "ticker"
                    ]
                ),

            "published_datetime_utc":
                pd.to_datetime(
                    timestamp_text,
                    format="mixed",
                    errors="coerce",
                    utc=True,
                ),

            "source":
                normalized_string(
                    frame[
                        "source"
                    ]
                ),

            "title":
                normalized_string(
                    frame[
                        "title"
                    ]
                ),

            "url":
                normalized_string(
                    frame[
                        "url"
                    ]
                ),

            "relevance_score":
                pd.to_numeric(
                    frame[
                        "relevance_score"
                    ],
                    errors="coerce",
                ),

            # NewsAPI no tenía score de calidad equivalente
            # en el candidate validado.
            "source_quality_score":
                0.0,
        }
    )

    return result


# =============================================================================
# ALINEACIÓN TEMPORAL
# =============================================================================

def align_source_to_market(
    frame: pd.DataFrame,
    calendars: dict[
        str,
        pd.DataFrame,
    ],
) -> tuple[
    pd.DataFrame,
    int,
]:

    if frame.empty:

        return (
            frame.copy(),
            0,
        )

    source = (
        frame.copy()
    )

    invalid_timestamp = int(
        source[
            "published_datetime_utc"
        ].isna().sum()
    )

    source = source.loc[
        source[
            "published_datetime_utc"
        ].notna()
    ].copy()

    source[
        "published_datetime_et"
    ] = (
        source[
            "published_datetime_utc"
        ]
        .dt.tz_convert(
            MARKET_TIMEZONE
        )
    )

    source[
        "published_local_date_et"
    ] = (
        source[
            "published_datetime_et"
        ]
        .dt.tz_localize(
            None
        )
        .dt.normalize()
    )

    seconds_from_midnight = (
        source[
            "published_datetime_et"
        ].dt.hour
        * 3600
        +
        source[
            "published_datetime_et"
        ].dt.minute
        * 60
        +
        source[
            "published_datetime_et"
        ].dt.second
        +
        source[
            "published_datetime_et"
        ].dt.microsecond
        / 1_000_000.0
    )

    cutoff_seconds = (
        CUTOFF_HOUR_ET
        * 3600
        +
        CUTOFF_MINUTE_ET
        * 60
    )

    # El preflight operacional ya validado/promovido usa
    # 16:00:00 ET como frontera inclusiva.
    #
    # 16:00:00.000 -> sesión t
    # 16:00:00.001 -> siguiente sesión
    source[
        "published_before_cutoff_et"
    ] = (
        seconds_from_midnight
        <=
        cutoff_seconds
    )

    mapped_blocks = []
    deferred_rows = 0

    for ticker in EXPECTED_TICKERS:

        block = (
            source.loc[
                source[
                    "ticker"
                ].eq(
                    ticker
                )
            ]
            .copy()
        )

        if block.empty:
            continue

        calendar = calendars[
            ticker
        ]

        market_dates = (
            calendar[
                "date"
            ]
            .to_numpy(
                dtype="datetime64[ns]"
            )
        )

        session_index = (
            calendar[
                "session_index"
            ]
            .to_numpy(
                dtype=np.int64
            )
        )

        mapped_dates = []
        mapped_sessions = []

        for row in block.itertuples(
            index=False
        ):

            local_date = pd.Timestamp(
                row.published_local_date_et
            ).normalize()

            local64 = np.datetime64(
                local_date.to_datetime64()
            )

            is_market_date = bool(
                np.any(
                    market_dates
                    == local64
                )
            )

            if (
                is_market_date
                and bool(
                    row.published_before_cutoff_et
                )
            ):

                position = int(
                    np.searchsorted(
                        market_dates,
                        local64,
                        side="left",
                    )
                )

            else:

                position = int(
                    np.searchsorted(
                        market_dates,
                        local64,
                        side="right"
                        if is_market_date
                        else "left",
                    )
                )

            if position >= len(
                market_dates
            ):

                mapped_dates.append(
                    pd.NaT
                )

                mapped_sessions.append(
                    np.nan
                )

                deferred_rows += 1

                continue

            mapped_dates.append(
                pd.Timestamp(
                    market_dates[
                        position
                    ]
                )
            )

            mapped_sessions.append(
                int(
                    session_index[
                        position
                    ]
                )
            )

        block[
            "news_available_market_date"
        ] = mapped_dates

        block[
            "news_available_session_index"
        ] = mapped_sessions

        mapped_blocks.append(
            block
        )

    if not mapped_blocks:

        return (
            pd.DataFrame(),
            deferred_rows
            + invalid_timestamp,
        )

    result = pd.concat(
        mapped_blocks,
        ignore_index=True,
    )

    return (
        result,
        deferred_rows
        + invalid_timestamp,
    )


# =============================================================================
# CONSTRUCCIÓN DE ARTÍCULOS CANDIDATE
# =============================================================================

def build_article_base(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[
    pd.DataFrame,
    dict,
]:

    calendars = (
        load_market_calendar()
    )

    gdelt = load_gdelt()

    newsapi = load_newsapi()

    combined = pd.concat(
        [
            gdelt,
            newsapi,
        ],
        ignore_index=True,
        sort=False,
    )

    combined[
        "ticker"
    ] = normalize_ticker(
        combined[
            "ticker"
        ]
    )

    unexpected = sorted(
        set(
            combined[
                "ticker"
            ]
            .dropna()
            .unique()
        )
        - EXPECTED_TICKER_SET
    )

    if unexpected:

        raise RuntimeError(
            "Tickers inesperados "
            f"en noticias: {unexpected}"
        )

    blank_ids = (
        combined[
            "news_id"
        ]
        .astype(
            "string"
        )
        .fillna(
            ""
        )
        .str.strip()
        .eq(
            ""
        )
    )

    if blank_ids.any():

        raise RuntimeError(
            "Existen news_id vacíos."
        )

    duplicate_rows_before = int(
        combined[
            "news_id"
        ].duplicated(
            keep=False
        ).sum()
    )

    combined = (
        combined
        .sort_values(
            [
                "published_datetime_utc",
                "provider_family",
                "ticker",
                "news_id",
            ],
            kind="stable",
        )
        .drop_duplicates(
            subset=[
                "news_id",
            ],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    aligned, deferred = (
        align_source_to_market(
            combined,
            calendars,
        )
    )

    aligned = aligned.loc[
        aligned[
            "news_available_market_date"
        ].notna()
    ].copy()

    aligned[
        "news_available_market_date"
    ] = pd.to_datetime(
        aligned[
            "news_available_market_date"
        ],
        errors="raise",
    ).dt.normalize()

    aligned[
        "news_available_session_index"
    ] = pd.to_numeric(
        aligned[
            "news_available_session_index"
        ],
        errors="raise",
    ).astype(
        np.int64
    )

    pending = aligned.loc[
        aligned[
            "news_available_market_date"
        ].between(
            start_date,
            end_date,
        )
    ].copy()

    pending[
        "canonical_title_t1"
    ] = (
        pending[
            "title"
        ]
        .map(
            canonicalize_text
        )
    )

    pending[
        "canonical_url_t1"
    ] = (
        pending[
            "url"
        ]
        .map(
            canonicalize_url
        )
    )

    if (
        pending[
            "canonical_title_t1"
        ]
        .astype(
            "string"
        )
        .fillna(
            ""
        )
        .str.strip()
        .eq(
            ""
        )
        .any()
    ):

        raise RuntimeError(
            "Hay artículos sin "
            "canonical_title_t1."
        )

    pending[
        "relevance_score"
    ] = pd.to_numeric(
        pending[
            "relevance_score"
        ],
        errors="coerce",
    )

    pending[
        "source_quality_score"
    ] = (
        pd.to_numeric(
            pending[
                "source_quality_score"
            ],
            errors="coerce",
        )
        .fillna(
            0.0
        )
    )

    pending = (
        pending
        .sort_values(
            [
                "ticker",
                "news_available_session_index",
                "published_datetime_utc",
                "news_id",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

    metadata = {
        "duplicate_news_id_rows_before_dedup":
            duplicate_rows_before,

        "deferred_rows_without_next_session":
            deferred,

        "rows":
            len(
                pending
            ),

        "providers":
            pending[
                "provider_family"
            ]
            .value_counts()
            .sort_index()
            .to_dict(),
    }

    return (
        pending,
        metadata,
    )


# =============================================================================
# IDENTIDAD Y UNIDADES
# =============================================================================

def build_identity(
    articles: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:

    data = (
        articles.copy()
    )

    disjoint_set = DisjointSet(
        len(
            data
        )
    )

    url_links = (
        union_consecutive_groups(
            data=data,
            disjoint_set=disjoint_set,
            group_columns=[
                "ticker",
                "canonical_url_t1",
                "canonical_title_t1",
            ],
            maximum_session_gap=(
                URL_TITLE_MAX_SESSION_GAP
            ),
        )
    )

    title_links = (
        union_consecutive_groups(
            data=data,
            disjoint_set=disjoint_set,
            group_columns=[
                "ticker",
                "canonical_title_t1",
            ],
            maximum_session_gap=(
                TITLE_MAX_SESSION_GAP
            ),
        )
    )

    unit_mapping = (
        build_unit_ids(
            data,
            disjoint_set,
        )
    )

    data[
        "news_unit_id_t1"
    ] = (
        data.index
        .map(
            unit_mapping
        )
    )

    unit_rows = []

    for (
        unit_id,
        group,
    ) in data.groupby(
        "news_unit_id_t1",
        sort=False,
    ):

        group = (
            group.copy()
        )

        representative = (
            group.sort_values(
                [
                    "source_quality_score",
                    "published_datetime_utc",
                    "news_id",
                ],
                ascending=[
                    False,
                    True,
                    True,
                ],
                kind="stable",
            )
            .iloc[
                0
            ]
        )

        first_date = (
            group[
                "news_available_market_date"
            ].min()
        )

        first_session = int(
            group[
                "news_available_session_index"
            ].min()
        )

        text_identity_count = int(
            group[
                "canonical_title_t1"
            ].nunique(
                dropna=True
            )
        )

        url_identity_count = int(
            group[
                "canonical_url_t1"
            ].nunique(
                dropna=True
            )
        )

        identity_homogeneous = (
            text_identity_count
            == 1
        )

        if not identity_homogeneous:

            raise RuntimeError(
                "Unidad con más de una "
                "identidad textual canónica: "
                f"{unit_id}"
            )

        unit_rows.append(
            {
                "news_unit_id_t1":
                    str(
                        unit_id
                    ),

                "ticker":
                    str(
                        representative[
                            "ticker"
                        ]
                    ),

                "first_available_market_date":
                    first_date,

                "first_session_index":
                    first_session,

                "representative_news_id":
                    str(
                        representative[
                            "news_id"
                        ]
                    ),

                "representative_source":
                    str(
                        representative[
                            "source"
                        ]
                    ),

                "representative_title":
                    str(
                        representative[
                            "title"
                        ]
                    ),

                "representative_canonical_title":
                    str(
                        representative[
                            "canonical_title_t1"
                        ]
                    ),

                "representative_url":
                    str(
                        representative[
                            "url"
                        ]
                    ),

                "articles":
                    int(
                        len(
                            group
                        )
                    ),

                "sources":
                    int(
                        group[
                            "source"
                        ].nunique()
                    ),

                "maximum_source_quality":
                    float(
                        group[
                            "source_quality_score"
                        ].max()
                    ),

                "lifetime_articles":
                    int(
                        len(
                            group
                        )
                    ),

                "lifetime_sources":
                    int(
                        group[
                            "source"
                        ].nunique()
                    ),

                "lifetime_active_market_dates":
                    int(
                        group[
                            "news_available_market_date"
                        ].nunique()
                    ),

                "semantic_label_variation_corrected":
                    False,

                "taxonomy_version":
                    "semantic_taxonomy_v4_t1",

                "taxonomy_status":
                    "prospective_operational_preflight",

                "semantic_source_column":
                    "representative_canonical_title",

                "description_used":
                    False,

                "legacy_semantic_labels_used":
                    False,

                "financial_targets_used":
                    False,

                "within_development_cutoff_v4":
                    False,

                "text_identity_count":
                    text_identity_count,

                "url_identity_count":
                    url_identity_count,

                "identity_homogeneous_corrected":
                    True,

                "candidate_status":
                    "identity_valid_candidate",

                "provider_count":
                    int(
                        group[
                            "provider_family"
                        ].nunique()
                    ),

                "maximum_relevance_score":
                    float(
                        group[
                            "relevance_score"
                        ].max()
                    )
                    if (
                        group[
                            "relevance_score"
                        ].notna().any()
                    )
                    else np.nan,
            }
        )

    units = pd.DataFrame(
        unit_rows
    )

    units = (
        units.sort_values(
            [
                "ticker",
                "first_session_index",
                "news_unit_id_t1",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

    article_output = (
        data[
            [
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
            ]
        ]
        .copy()
    )

    article_output[
        "candidate_status"
    ] = (
        "identity_valid_candidate"
    )

    article_output = (
        article_output.sort_values(
            [
                "ticker",
                "news_available_session_index",
                "published_datetime_utc",
                "news_id",
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

    metadata = {
        "url_links":
            int(
                url_links
            ),

        "title_links":
            int(
                title_links
            ),
    }

    return (
        article_output,
        units,
        metadata,
    )


# =============================================================================
# COMPARACIÓN CONTRA CANDIDATE VALIDADO
# =============================================================================

def normalize_comparison_dates(
    frame: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    result = (
        frame.copy()
    )

    for column in columns:

        if column in result.columns:

            result[
                column
            ] = pd.to_datetime(
                result[
                    column
                ],
                format="mixed",
                errors="coerce",
                utc=(
                    column
                    ==
                    "published_datetime_utc"
                ),
            )

            if (
                column
                !=
                "published_datetime_utc"
            ):

                result[
                    column
                ] = (
                    result[
                        column
                    ]
                    .dt.normalize()
                )

    return result


def compare_string_column(
    merged: pd.DataFrame,
    column: str,
) -> int:

    left = (
        merged[
            column
            + "_generated"
        ]
        .astype(
            "string"
        )
        .fillna(
            ""
        )
        .str.strip()
    )

    right = (
        merged[
            column
            + "_validated"
        ]
        .astype(
            "string"
        )
        .fillna(
            ""
        )
        .str.strip()
    )

    return int(
        left.ne(
            right
        ).sum()
    )


def compare_numeric_column(
    merged: pd.DataFrame,
    column: str,
    tolerance: float = 1e-12,
) -> int:

    left = pd.to_numeric(
        merged[
            column
            + "_generated"
        ],
        errors="coerce",
    )

    right = pd.to_numeric(
        merged[
            column
            + "_validated"
        ],
        errors="coerce",
    )

    same_nan = (
        left.isna()
        & right.isna()
    )

    both = (
        left.notna()
        & right.notna()
    )

    equal = (
        pd.Series(
            False,
            index=merged.index,
        )
    )

    equal.loc[
        same_nan
    ] = True

    equal.loc[
        both
    ] = (
        (
            left.loc[
                both
            ]
            -
            right.loc[
                both
            ]
        )
        .abs()
        .le(
            tolerance
        )
    )

    return int(
        (
            ~equal
        ).sum()
    )


def compare_articles(
    generated: pd.DataFrame,
    validated: pd.DataFrame,
) -> dict:

    generated = (
        normalize_comparison_dates(
            generated,
            [
                "published_datetime_utc",
                "news_available_market_date",
            ],
        )
    )

    validated = (
        normalize_comparison_dates(
            validated,
            [
                "published_datetime_utc",
                "news_available_market_date",
            ],
        )
    )

    merged = generated.merge(
        validated,
        on=[
            "news_id",
        ],
        how="outer",
        suffixes=(
            "_generated",
            "_validated",
        ),
        indicator=True,
        validate="one_to_one",
    )

    result = {
        "generated_rows":
            len(
                generated
            ),

        "validated_rows":
            len(
                validated
            ),

        "missing_generated":
            int(
                merged[
                    "_merge"
                ].eq(
                    "right_only"
                ).sum()
            ),

        "extra_generated":
            int(
                merged[
                    "_merge"
                ].eq(
                    "left_only"
                ).sum()
            ),
    }

    both = (
        merged.loc[
            merged[
                "_merge"
            ].eq(
                "both"
            )
        ]
        .copy()
    )

    string_columns = [
        "provider_family",
        "ticker",
        "canonical_title_t1",
        "canonical_url_t1",
        "news_unit_id_t1",
        "candidate_status",
    ]

    numeric_columns = [
        "news_available_session_index",
        "relevance_score",
    ]

    for column in string_columns:

        result[
            column
            + "_mismatches"
        ] = compare_string_column(
            both,
            column,
        )

    for column in numeric_columns:

        result[
            column
            + "_mismatches"
        ] = compare_numeric_column(
            both,
            column,
        )

    # Fechas normalizadas.
    for column in [
        "published_datetime_utc",
        "news_available_market_date",
    ]:

        left = both[
            column
            + "_generated"
        ]

        right = both[
            column
            + "_validated"
        ]

        result[
            column
            + "_mismatches"
        ] = int(
            (
                left
                !=
                right
            ).sum()
        )

    return result


def compare_units(
    generated: pd.DataFrame,
    validated: pd.DataFrame,
) -> dict:

    generated = (
        normalize_comparison_dates(
            generated,
            [
                "first_available_market_date",
            ],
        )
    )

    validated = (
        normalize_comparison_dates(
            validated,
            [
                "first_available_market_date",
            ],
        )
    )

    merged = generated.merge(
        validated,
        on=[
            "news_unit_id_t1",
        ],
        how="outer",
        suffixes=(
            "_generated",
            "_validated",
        ),
        indicator=True,
        validate="one_to_one",
    )

    result = {
        "generated_rows":
            len(
                generated
            ),

        "validated_rows":
            len(
                validated
            ),

        "missing_generated":
            int(
                merged[
                    "_merge"
                ].eq(
                    "right_only"
                ).sum()
            ),

        "extra_generated":
            int(
                merged[
                    "_merge"
                ].eq(
                    "left_only"
                ).sum()
            ),
    }

    both = (
        merged.loc[
            merged[
                "_merge"
            ].eq(
                "both"
            )
        ]
        .copy()
    )

    string_columns = [
        "ticker",
        "representative_news_id",
        "representative_source",
        "representative_title",
        "representative_canonical_title",
        "representative_url",
        "taxonomy_version",
        "taxonomy_status",
        "semantic_source_column",
        "candidate_status",
    ]

    numeric_columns = [
        "first_session_index",
        "articles",
        "sources",
        "maximum_source_quality",
        "lifetime_articles",
        "lifetime_sources",
        "lifetime_active_market_dates",
        "text_identity_count",
        "url_identity_count",
        "provider_count",
        "maximum_relevance_score",
    ]

    boolean_columns = [
        "semantic_label_variation_corrected",
        "description_used",
        "legacy_semantic_labels_used",
        "financial_targets_used",
        "within_development_cutoff_v4",
        "identity_homogeneous_corrected",
    ]

    for column in string_columns:

        if (
            column
            in generated.columns
            and column
            in validated.columns
        ):

            result[
                column
                + "_mismatches"
            ] = compare_string_column(
                both,
                column,
            )

    for column in numeric_columns:

        if (
            column
            in generated.columns
            and column
            in validated.columns
        ):

            result[
                column
                + "_mismatches"
            ] = compare_numeric_column(
                both,
                column,
            )

    for column in boolean_columns:

        if (
            column
            in generated.columns
            and column
            in validated.columns
        ):

            left = (
                both[
                    column
                    + "_generated"
                ]
                .astype(
                    "string"
                )
                .str.strip()
                .str.lower()
            )

            right = (
                both[
                    column
                    + "_validated"
                ]
                .astype(
                    "string"
                )
                .str.strip()
                .str.lower()
            )

            result[
                column
                + "_mismatches"
            ] = int(
                left.ne(
                    right
                ).sum()
            )

    left_date = both[
        "first_available_market_date_generated"
    ]

    right_date = both[
        "first_available_market_date_validated"
    ]

    result[
        "first_available_market_date_mismatches"
    ] = int(
        (
            left_date
            !=
            right_date
        ).sum()
    )

    return result


def assert_zero_mismatches(
    report: dict,
    label: str,
) -> None:

    bad = {
        key:
            value
        for (
            key,
            value
        ) in report.items()
        if (
            (
                key.endswith(
                    "_mismatches"
                )
                or key in {
                    "missing_generated",
                    "extra_generated",
                }
            )
            and int(
                value
            )
            != 0
        )
    }

    if bad:

        raise RuntimeError(
            f"{label} NO reproduce "
            f"el candidate validado:\n"
            + "\n".join(
                f"- {key}: {value}"
                for (
                    key,
                    value
                ) in bad.items()
            )
        )


# =============================================================================
# CONSTRUCCIÓN INCREMENTAL RECURRENTE
# =============================================================================

def build_incremental_candidate() -> None:

    print(
        "=" * 100
    )

    print(
        "CANDIDATE SEMÁNTICO OPERACIONAL T+1 "
        "— MODO INCREMENTAL"
    )

    print(
        "=" * 100
    )

    print(
        "description:",
        "NO USADO",
    )

    print(
        "targets financieros:",
        "NO USADOS PARA SEMÁNTICA",
    )

    print(
        "Cutoff operacional:",
        "<= 16:00:00 America/New_York",
    )

    print(
        "Title gap:",
        TITLE_MAX_SESSION_GAP,
    )

    print(
        "URL+title gap:",
        URL_TITLE_MAX_SESSION_GAP,
    )

    manifest = (
        load_semantic_state_manifest()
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
            "es inválido."
        )

    manifest_end = pd.Timestamp(
        manifest_end
    ).normalize()

    financial_max = (
        load_financial_max_date()
    )

    print("")
    print(
        "Semantic state hasta:",
        manifest_end.date(),
    )

    print(
        "Financial state hasta:",
        financial_max.date(),
    )

    if manifest_end > financial_max:

        raise RuntimeError(
            "El estado semántico está "
            "por delante del financiero."
        )

    if manifest_end == financial_max:

        print("")
        print(
            "Candidate requerido:",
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
            "SEMANTIC_INCREMENTAL_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    start_date = (
        manifest_end
        + pd.Timedelta(
            days=1
        )
    )

    end_date = (
        financial_max
    )

    print("")
    print(
        "Rango incremental:",
        start_date.date(),
        "->",
        end_date.date(),
    )

    articles_base, source_meta = (
        build_article_base(
            start_date,
            end_date,
        )
    )

    if articles_base.empty:

        raise RuntimeError(
            "El financiero requiere actualización "
            "semántica, pero no se obtuvo ningún "
            "artículo disponible en el rango. "
            "No se promociona automáticamente: "
            "el orquestador deberá comprobar antes "
            "la cobertura de adquisición GDELT."
        )

    (
        candidate_articles,
        candidate_units,
        identity_meta,
    ) = build_identity(
        articles_base
    )

    if candidate_articles.empty:

        raise RuntimeError(
            "Candidate de artículos vacío "
            "después de identidad."
        )

    if candidate_units.empty:

        raise RuntimeError(
            "Candidate de unidades vacío "
            "después de identidad."
        )

    # -----------------------------------------------------------------
    # CONTROLES ESTRUCTURALES
    # -----------------------------------------------------------------

    candidate_articles[
        "news_available_market_date"
    ] = pd.to_datetime(
        candidate_articles[
            "news_available_market_date"
        ].astype("string").str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()

    candidate_units[
        "first_available_market_date"
    ] = pd.to_datetime(
        candidate_units[
            "first_available_market_date"
        ].astype("string").str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()

    if candidate_articles[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "Candidate contiene news_id duplicados."
        )

    if candidate_units[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Candidate contiene unit IDs duplicados."
        )

    if not candidate_articles[
        "news_available_market_date"
    ].gt(
        manifest_end
    ).all():

        raise RuntimeError(
            "Candidate contiene artículos "
            "ya cubiertos por el estado promovido."
        )

    if candidate_articles[
        "news_available_market_date"
    ].gt(
        financial_max
    ).any():

        raise RuntimeError(
            "Candidate contiene artículos "
            "posteriores al estado financiero."
        )

    if not candidate_units[
        "first_available_market_date"
    ].gt(
        manifest_end
    ).all():

        raise RuntimeError(
            "Candidate contiene unidades "
            "ya cubiertas por el estado promovido."
        )

    if candidate_units[
        "first_available_market_date"
    ].gt(
        financial_max
    ).any():

        raise RuntimeError(
            "Candidate contiene unidades "
            "posteriores al estado financiero."
        )

    if set(
        candidate_articles[
            "ticker"
        ].unique()
    ) - EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Candidate contiene tickers "
            "fuera del universo aprobado."
        )

    if (
        candidate_units[
            "description_used"
        ]
        .astype(bool)
        .any()
    ):

        raise RuntimeError(
            "description_used=True detectado."
        )

    if (
        candidate_units[
            "financial_targets_used"
        ]
        .astype(bool)
        .any()
    ):

        raise RuntimeError(
            "financial_targets_used=True detectado."
        )

    if (
        candidate_units[
            "legacy_semantic_labels_used"
        ]
        .astype(bool)
        .any()
    ):

        raise RuntimeError(
            "legacy_semantic_labels_used=True "
            "detectado."
        )

    candidate_status_counts = {
        str(key):
            int(value)
        for key, value
        in candidate_units[
            "candidate_status"
        ]
        .value_counts()
        .to_dict()
        .items()
    }

    if (
        candidate_status_counts
        != {
            "identity_valid_candidate":
                len(
                    candidate_units
                )
        }
    ):

        raise RuntimeError(
            "Candidate status inesperado: "
            f"{candidate_status_counts}"
        )

    providers = {
        str(key):
            int(value)
        for key, value
        in candidate_articles[
            "provider_family"
        ]
        .value_counts()
        .to_dict()
        .items()
    }

    units_by_ticker = {
        str(key):
            int(value)
        for key, value
        in candidate_units[
            "ticker"
        ]
        .value_counts()
        .sort_index()
        .to_dict()
        .items()
    }

    # -----------------------------------------------------------------
    # MANIFEST PREVIO A ESCRITURA
    # -----------------------------------------------------------------

    input_hashes = {
        "financial_features_daily_target_t1":
            sha256_file(
                FINANCIAL_FILE
            ),

        "gdelt_events_canonical_t1":
            sha256_file(
                GDELT_FILE
            ),

        "semantic_state_manifest_t1":
            sha256_file(
                STATE_MANIFEST_FILE
            ),
    }

    if NEWSAPI_FILE.exists():

        input_hashes[
            "newsapi_events_candidate_t1"
        ] = sha256_file(
            NEWSAPI_FILE
        )

    state_units_file = (
        STATE_DIR
        / "semantic_units_t1.csv.gz"
    )

    if state_units_file.exists():

        input_hashes[
            "semantic_units_t1"
        ] = sha256_file(
            state_units_file
        )

    preflight = {
        "artifact":
            "semantic_operational_preflight_t1",

        "created_at_utc":
            utc_now(),

        "mode":
            "candidate_no_state_promotion",

        "semantic_contract":
            "semantic_taxonomy_v4_t1",

        "market_timezone":
            MARKET_TIMEZONE,

        "daily_cutoff":
            "16:00:00_inclusive",

        "title_gap_sessions":
            TITLE_MAX_SESSION_GAP,

        "url_title_gap_sessions":
            URL_TITLE_MAX_SESSION_GAP,

        "frozen_semantic_max_date":
            manifest_end.strftime(
                "%Y-%m-%d"
            ),

        "frozen_state_rows":
            int(
                manifest.get(
                    "counts",
                    {}
                ).get(
                    "units",
                    -1,
                )
            ),

        "target_reference_date":
            financial_max.strftime(
                "%Y-%m-%d"
            ),

        "candidate_units":
            int(
                len(
                    candidate_units
                )
            ),

        "identity_valid_candidate_units":
            int(
                len(
                    candidate_units
                )
            ),

        "identity_valid_units_by_ticker":
            units_by_ticker,

        "candidate_status_counts":
            candidate_status_counts,

        "pending_article_rows":
            int(
                len(
                    candidate_articles
                )
            ),

        "pending_articles_by_source":
            providers,

        "deferred_rows_without_next_session":
            int(
                source_meta[
                    "deferred_rows_without_next_session"
                ]
            ),

        "duplicate_news_id_rows_before_dedup":
            int(
                source_meta[
                    "duplicate_news_id_rows_before_dedup"
                ]
            ),

        "url_title_links":
            int(
                identity_meta[
                    "url_links"
                ]
            ),

        "title_links":
            int(
                identity_meta[
                    "title_links"
                ]
            ),

        "description_used":
            False,

        "legacy_semantic_labels_used":
            False,

        "financial_targets_used":
            False,

        "state_modified":
            False,

        "promotion_allowed":
            False,

        "research_modified":
            False,

        "newsapi_present":
            bool(
                NEWSAPI_FILE.exists()
            ),

        "input_hashes":
            input_hashes,

        "outputs": {
            "article_candidate":
                relative(
                    VALIDATED_ARTICLES_FILE
                ),

            "unit_candidate":
                relative(
                    VALIDATED_UNITS_FILE
                ),
        },
    }

    # -----------------------------------------------------------------
    # BACKUP + ESCRITURA ATÓMICA
    #
    # Solo llegamos aquí después de todos los controles.
    # -----------------------------------------------------------------

    backup_previous_candidate()

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_csv(
        candidate_articles,
        VALIDATED_ARTICLES_FILE,
    )

    atomic_csv(
        candidate_units,
        VALIDATED_UNITS_FILE,
    )

    atomic_json(
        preflight,
        PREFLIGHT_MANIFEST_FILE,
    )

    print("")
    print(
        "=" * 100
    )

    print(
        "RESULTADO CANDIDATE INCREMENTAL"
    )

    print(
        "=" * 100
    )

    print(
        "Rango:",
        start_date.date(),
        "->",
        end_date.date(),
    )

    print(
        "Artículos:",
        f"{len(candidate_articles):,}",
    )

    print(
        "Unidades:",
        f"{len(candidate_units):,}",
    )

    print(
        "Providers:",
        providers,
    )

    print(
        "Deferred:",
        source_meta[
            "deferred_rows_without_next_session"
        ],
    )

    print(
        "description usado:",
        False,
    )

    print(
        "targets financieros usados:",
        False,
    )

    print(
        "Estado modificado:",
        False,
    )

    print(
        "Research modificado:",
        False,
    )

    print("")
    print(
        "Candidate:",
        relative(
            CANDIDATE_DIR
        ),
    )

    print(
        "Manifest:",
        relative(
            PREFLIGHT_MANIFEST_FILE
        ),
    )

    print("")

    print(
        "SEMANTIC_INCREMENTAL_STATUS: "
        "CANDIDATE_VALIDATED"
    )

    print(
        "RUN_STATUS: "
        "VALIDATED_SEMANTIC_INCREMENTAL_CANDIDATE"
    )


# =============================================================================
# REPRODUCCIÓN
# =============================================================================

def reproduce_validated_candidate() -> None:

    print(
        "=" * 100
    )

    print(
        "REPRODUCCIÓN DEL CANDIDATE "
        "SEMÁNTICO OPERACIONAL T+1"
    )

    print(
        "=" * 100
    )

    print(
        "Modo:",
        "VALIDATION_ONLY / NO WRITE",
    )

    print(
        "Rango:",
        REPRODUCTION_START.date(),
        "->",
        REPRODUCTION_END.date(),
    )

    print(
        "Cutoff:",
        "16:00 America/New_York",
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
        "NO USADOS PARA SEMÁNTICA",
    )

    if not VALIDATED_ARTICLES_FILE.exists():

        raise FileNotFoundError(
            VALIDATED_ARTICLES_FILE
        )

    if not VALIDATED_UNITS_FILE.exists():

        raise FileNotFoundError(
            VALIDATED_UNITS_FILE
        )

    validated_articles = pd.read_csv(
        VALIDATED_ARTICLES_FILE,
        low_memory=False,
    )

    validated_units = pd.read_csv(
        VALIDATED_UNITS_FILE,
        low_memory=False,
    )

    validated_articles[
        "news_id"
    ] = (
        validated_articles[
            "news_id"
        ]
        .astype(str)
        .str.strip()
    )

    articles_base_all, source_meta = (
        build_article_base(
            REPRODUCTION_START,
            REPRODUCTION_END,
        )
    )

    articles_base_all[
        "news_id"
    ] = (
        articles_base_all[
            "news_id"
        ]
        .astype(str)
        .str.strip()
    )

    validated_ids = set(
        validated_articles[
            "news_id"
        ]
    )

    current_candidate_ids = set(
        articles_base_all[
            "news_id"
        ]
    )

    missing_snapshot_ids = sorted(
        validated_ids
        -
        current_candidate_ids
    )

    source_additions_after_snapshot = sorted(
        current_candidate_ids
        -
        validated_ids
    )

    if missing_snapshot_ids:

        raise RuntimeError(
            "La fuente actual ya no contiene "
            "todos los artículos del snapshot "
            "validado. Faltantes="
            f"{missing_snapshot_ids}"
        )

    print("")
    print(
        "=" * 100
    )

    print(
        "CONTROL DE DRIFT DE FUENTE"
    )

    print(
        "=" * 100
    )

    print(
        "Filas dentro del rango en fuente actual:",
        f"{len(articles_base_all):,}",
    )

    print(
        "IDs del snapshot validado:",
        f"{len(validated_ids):,}",
    )

    print(
        "IDs validados faltantes en fuente actual:",
        len(
            missing_snapshot_ids
        ),
    )

    print(
        "IDs actuales adicionales al snapshot:",
        len(
            source_additions_after_snapshot
        ),
    )

    if source_additions_after_snapshot:

        print(
            "IDs adicionales:",
            source_additions_after_snapshot,
        )

    # La reproducción histórica debe usar exactamente
    # el universo de artículos con el que se creó el
    # candidate congelado. Los artículos adquiridos
    # posteriormente se tratarán en el modo recurrente;
    # nunca se incorporan silenciosamente a esta prueba.
    articles_base = (
        articles_base_all.loc[
            articles_base_all[
                "news_id"
            ].isin(
                validated_ids
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    if len(
        articles_base
    ) != len(
        validated_articles
    ):

        raise RuntimeError(
            "La restricción al snapshot validado "
            "no produjo exactamente "
            f"{len(validated_articles):,} artículos."
        )

    (
        generated_articles,
        generated_units,
        identity_meta,
    ) = build_identity(
        articles_base
    )

    print("")
    print(
        "=" * 100
    )

    print(
        "CONTEOS GENERADOS"
    )

    print(
        "=" * 100
    )

    print(
        "Artículos:",
        f"{len(generated_articles):,}",
    )

    print(
        "Unidades:",
        f"{len(generated_units):,}",
    )

    print(
        "Providers:",
        source_meta[
            "providers"
        ],
    )

    print(
        "Deferred en fuentes actuales:",
        source_meta[
            "deferred_rows_without_next_session"
        ],
    )

    print(
        "Nota:",
        (
            "el conteo deferred corresponde a las fuentes "
            "actuales; la equivalencia del candidate se prueba "
            "contra los news_id del snapshot validado."
        ),
    )

    print(
        "Duplicados news_id antes dedup:",
        source_meta[
            "duplicate_news_id_rows_before_dedup"
        ],
    )

    print(
        "Enlaces URL+título:",
        identity_meta[
            "url_links"
        ],
    )

    print(
        "Enlaces título:",
        identity_meta[
            "title_links"
        ],
    )

    if (
        len(
            generated_articles
        )
        !=
        EXPECTED_REPRODUCTION_ARTICLES
    ):

        raise RuntimeError(
            "Número de artículos diferente "
            "al candidate validado: "
            f"generados={len(generated_articles):,}, "
            f"esperados="
            f"{EXPECTED_REPRODUCTION_ARTICLES:,}"
        )

    if (
        len(
            generated_units
        )
        !=
        EXPECTED_REPRODUCTION_UNITS
    ):

        raise RuntimeError(
            "Número de unidades diferente "
            "al candidate validado: "
            f"generadas={len(generated_units):,}, "
            f"esperadas="
            f"{EXPECTED_REPRODUCTION_UNITS:,}"
        )

    actual_providers = {
        str(
            key
        ):
            int(
                value
            )
        for (
            key,
            value
        ) in (
            generated_articles[
                "provider_family"
            ]
            .value_counts()
            .to_dict()
            .items()
        )
    }

    if (
        actual_providers
        !=
        EXPECTED_PROVIDER_COUNTS
    ):

        raise RuntimeError(
            "Cobertura por provider diferente "
            "al candidate validado.\n"
            f"Actual={actual_providers}\n"
            f"Esperada={EXPECTED_PROVIDER_COUNTS}"
        )

    article_report = (
        compare_articles(
            generated_articles,
            validated_articles,
        )
    )

    unit_report = (
        compare_units(
            generated_units,
            validated_units,
        )
    )

    print("")
    print(
        "=" * 100
    )

    print(
        "AUDITORÍA ARTÍCULOS"
    )

    print(
        "=" * 100
    )

    for (
        key,
        value,
    ) in article_report.items():

        print(
            f"{key:45s} {value}"
        )

    print("")
    print(
        "=" * 100
    )

    print(
        "AUDITORÍA UNIDADES"
    )

    print(
        "=" * 100
    )

    for (
        key,
        value,
    ) in unit_report.items():

        print(
            f"{key:45s} {value}"
        )

    assert_zero_mismatches(
        article_report,
        "ARTÍCULOS",
    )

    assert_zero_mismatches(
        unit_report,
        "UNIDADES",
    )

    if (
        generated_units[
            "description_used"
        ].astype(
            bool
        ).any()
    ):

        raise RuntimeError(
            "description_used=True detectado."
        )

    if (
        generated_units[
            "financial_targets_used"
        ].astype(
            bool
        ).any()
    ):

        raise RuntimeError(
            "financial_targets_used=True detectado."
        )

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
        "Artículos reproducidos:",
        f"{len(generated_articles):,}",
    )

    print(
        "Unidades reproducidas:",
        f"{len(generated_units):,}",
    )

    print(
        "IDs faltantes:",
        0,
    )

    print(
        "IDs adicionales:",
        0,
    )

    print(
        "description usado:",
        False,
    )

    print(
        "targets financieros usados "
        "para semántica:",
        False,
    )

    print(
        "Estado modificado:",
        False,
    )

    print(
        "Research modificado:",
        False,
    )

    print("")

    print(
        "RUN_STATUS: "
        "VALIDATED_SEMANTIC_INCREMENTAL_REPRODUCTION"
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "reproduce",
            "incremental",
        ],
        default="reproduce",
    )

    args = parser.parse_args()

    if (
        args.mode
        == "reproduce"
    ):

        reproduce_validated_candidate()

        return

    if (
        args.mode
        == "incremental"
    ):

        build_incremental_candidate()

        return

    raise RuntimeError(
        "Modo no implementado."
    )


if __name__ == "__main__":
    main()
