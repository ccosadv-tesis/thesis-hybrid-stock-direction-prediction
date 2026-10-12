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
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

EMBEDDING_RUN_ID = "run_20260727_203300"

EMBEDDING_RUN_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / EMBEDDING_RUN_ID
)

EMBEDDING_MANIFEST_FILE = (
    EMBEDDING_RUN_DIRECTORY
    / "00_manifest"
    / "run_manifest_t1.json"
)

EMBEDDINGS_FILE = (
    EMBEDDING_RUN_DIRECTORY
    / "02_embeddings"
    / "semantic_title_embeddings_t1.npy"
)

EMBEDDING_INDEX_FILE = (
    EMBEDDING_RUN_DIRECTORY
    / "02_embeddings"
    / "semantic_embedding_index_t1.csv.gz"
)

CALIBRATION_RUN_ID = (
    "calibration_20260727_231117"
)

PARAMETER_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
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

PILOT_MANIFEST_FILE = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
    / "05_semantic_construction_pilot"
    / "reproducible_representative_pilot_t1"
    / "semantic_construction_representative_pilot_manifest_t1.json"
)

EXPECTED_PILOT_MANIFEST_SHA256 = (
    "1e482f9e8d02bae801fa241a8ad0d865"
    "bfff3df3cb941f32c901a55efc068453"
)

EXPECTED_SOURCE_ROWS = 100_911
EXPECTED_EMBEDDING_ROWS = 99_173
EXPECTED_EMBEDDING_DIMENSIONS = 384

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

WORKERS = 4

RUN_ID = (
    "run_"
    + datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S"
    )
)

RUN_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / RUN_ID
)

STAGING_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / (
        ".staging_"
        + RUN_ID
    )
)

MANIFEST_DIRECTORY = (
    STAGING_DIRECTORY
    / "00_manifest"
)

CONSTRUCTION_DIRECTORY = (
    STAGING_DIRECTORY
    / "03_semantic_construction"
)

REPORT_DIRECTORY = (
    STAGING_DIRECTORY
    / "08_reports"
)

UNIT_ASSIGNMENTS_NAME = (
    "semantic_unit_episode_motif_assignments_t1.csv.gz"
)

EPISODES_NAME = (
    "semantic_episodes_t1.csv.gz"
)

MOTIFS_NAME = (
    "semantic_motifs_t1.csv.gz"
)

ACTIVATIONS_NAME = (
    "semantic_motif_activations_t1.csv.gz"
)

SUMMARY_BY_TICKER_NAME = (
    "semantic_construction_summary_by_ticker_t1.csv"
)

SUMMARY_NAME = (
    "semantic_construction_summary_t1.json"
)

REPORT_NAME = (
    "semantic_construction_report_t1.txt"
)

MANIFEST_NAME = (
    "semantic_construction_manifest_t1.json"
)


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

    if path.name.endswith(
        ".csv.gz"
    ):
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


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    if denominator == 0:
        return None

    return float(
        numerator / denominator
    )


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


def validate_required_files() -> None:
    required = [
        CONFIG_FILE,
        EMBEDDING_MANIFEST_FILE,
        EMBEDDINGS_FILE,
        EMBEDDING_INDEX_FILE,
        SELECTED_PARAMETERS_FILE,
        PARAMETER_MANIFEST_FILE,
        PILOT_MANIFEST_FILE,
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


def load_and_validate_inputs() -> tuple[
    dict[str, Any],
    dict[str, Any],
    pd.DataFrame,
    np.ndarray,
    float,
    int,
    float,
]:
    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    embedding_manifest = json.loads(
        EMBEDDING_MANIFEST_FILE.read_text(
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

    pilot_manifest = json.loads(
        PILOT_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        sha256_file(
            PILOT_MANIFEST_FILE
        )
        != EXPECTED_PILOT_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "El manifiesto del piloto corregido "
            "no coincide con la ejecución validada."
        )

    if (
        pilot_manifest[
            "status"
        ]
        != "validated_functional_pilot"
    ):
        raise RuntimeError(
            "El piloto con representante "
            "congelado no está validado."
        )

    if (
        embedding_manifest[
            "run_status"
        ]
        != "validated"
    ):
        raise RuntimeError(
            "La ejecución de embeddings "
            "no está validada."
        )

    if (
        parameter_manifest[
            "status"
        ]
        != "validated_and_frozen"
    ):
        raise RuntimeError(
            "Los parámetros semánticos "
            "no están congelados."
        )

    if (
        selected_parameters[
            "status"
        ]
        != "selected_and_frozen"
    ):
        raise RuntimeError(
            "El archivo de parámetros "
            "no está congelado."
        )

    expected_embedding_hash = (
        embedding_manifest[
            "outputs"
        ][
            "embeddings"
        ][
            "sha256"
        ]
    )

    if (
        sha256_file(
            EMBEDDINGS_FILE
        )
        != expected_embedding_hash
    ):
        raise RuntimeError(
            "Los embeddings no coinciden "
            "con su manifiesto."
        )

    expected_index_hash = (
        embedding_manifest[
            "outputs"
        ][
            "index"
        ][
            "sha256"
        ]
    )

    if (
        sha256_file(
            EMBEDDING_INDEX_FILE
        )
        != expected_index_hash
    ):
        raise RuntimeError(
            "El índice de embeddings no "
            "coincide con su manifiesto."
        )

    expected_parameters_hash = (
        parameter_manifest[
            "outputs"
        ][
            "selected_parameters"
        ][
            "sha256"
        ]
    )

    if (
        sha256_file(
            SELECTED_PARAMETERS_FILE
        )
        != expected_parameters_hash
    ):
        raise RuntimeError(
            "Los parámetros seleccionados no "
            "coinciden con su manifiesto."
        )

    episode_threshold = float(
        selected_parameters[
            "episode"
        ][
            "similarity_threshold"
        ]
    )

    episode_gap = int(
        selected_parameters[
            "episode"
        ][
            "maximum_session_gap"
        ]
    )

    motif_threshold = float(
        selected_parameters[
            "motif"
        ][
            "similarity_threshold"
        ]
    )

    if not math.isclose(
        episode_threshold,
        0.51,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "Umbral de episodio inesperado: "
            f"{episode_threshold}"
        )

    if episode_gap != 2:
        raise RuntimeError(
            "Gap de episodio inesperado: "
            f"{episode_gap}"
        )

    if not math.isclose(
        motif_threshold,
        0.72,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "Umbral de motivo inesperado: "
            f"{motif_threshold}"
        )

    configured = config[
        "semantic_calibration"
    ]

    if not math.isclose(
        float(
            configured[
                "episode_similarity_threshold"
            ]
        ),
        episode_threshold,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "El umbral de episodio no coincide "
            "con la configuración."
        )

    if (
        int(
            configured[
                "episode_maximum_session_gap"
            ]
        )
        != episode_gap
    ):
        raise RuntimeError(
            "El gap de episodio no coincide "
            "con la configuración."
        )

    if not math.isclose(
        float(
            configured[
                "motif_similarity_threshold"
            ]
        ),
        motif_threshold,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "El umbral de motivo no coincide "
            "con la configuración."
        )

    if (
        config[
            "execution"
        ][
            "workers"
        ]
        != WORKERS
    ):
        raise RuntimeError(
            "La configuración no conserva "
            "los cuatro workers."
        )

    if (
        config[
            "temporal_evaluation"
        ][
            "first_out_of_sample_reference_date"
        ]
        != FIRST_EVALUATION_REFERENCE_DATE
    ):
        raise RuntimeError(
            "La fecha de evaluación no coincide."
        )

    source_file = (
        ROOT
        / config[
            "sources"
        ][
            "semantic_units"
        ]
    )

    input_manifest_file = (
        ROOT
        / config[
            "sources"
        ][
            "input_manifest"
        ]
    )

    if not source_file.exists():
        raise FileNotFoundError(
            source_file
        )

    if not input_manifest_file.exists():
        raise FileNotFoundError(
            input_manifest_file
        )

    input_manifest = json.loads(
        input_manifest_file.read_text(
            encoding="utf-8"
        )
    )

    expected_source_hash = (
        input_manifest[
            "sources"
        ][
            "semantic_units"
        ][
            "snapshot_sha256"
        ]
    )

    if (
        sha256_file(
            source_file
        )
        != expected_source_hash
    ):
        raise RuntimeError(
            "La fuente semántica no coincide "
            "con el snapshot congelado."
        )

    source_columns = [
        "news_unit_id_t1",
        "ticker",
        "first_available_market_date",
        "first_session_index",
        "representative_canonical_title",
        "representative_source",
        "articles",
        "sources",
        "maximum_source_quality",
        "description_used",
        "legacy_semantic_labels_used",
        "financial_targets_used",
        "within_development_cutoff_v4",
    ]

    source = pd.read_csv(
        source_file,
        usecols=source_columns,
        low_memory=False,
    )

    embedding_index = pd.read_csv(
        EMBEDDING_INDEX_FILE,
        usecols=[
            "news_unit_id_t1",
            "embedding_row",
        ],
        low_memory=False,
    )

    if len(source) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            "Número inesperado de unidades: "
            f"{len(source)}"
        )

    if (
        len(
            embedding_index
        )
        != EXPECTED_SOURCE_ROWS
    ):
        raise RuntimeError(
            "Número inesperado de filas en "
            "el índice: "
            f"{len(embedding_index)}"
        )

    source[
        "news_unit_id_t1"
    ] = (
        source[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    embedding_index[
        "news_unit_id_t1"
    ] = (
        embedding_index[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    if (
        source[
            "news_unit_id_t1"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "La fuente contiene IDs duplicados."
        )

    if (
        embedding_index[
            "news_unit_id_t1"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "El índice contiene IDs duplicados."
        )

    merged = source.merge(
        embedding_index,
        on="news_unit_id_t1",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            "La unión entre fuente e índice "
            "no conservó todas las unidades."
        )

    merged[
        "ticker"
    ] = (
        merged[
            "ticker"
        ]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    dates = pd.to_datetime(
        merged[
            "first_available_market_date"
        ],
        errors="coerce",
    )

    if dates.isna().any():
        raise RuntimeError(
            "Existen fechas inválidas."
        )

    merged[
        "first_available_market_date"
    ] = dates.dt.strftime(
        "%Y-%m-%d"
    )

    if (
        merged[
            "first_available_market_date"
        ].min()
        != EXPECTED_START_DATE
    ):
        raise RuntimeError(
            "Inicio inesperado de cobertura: "
            f"{merged['first_available_market_date'].min()}"
        )

    if (
        merged[
            "first_available_market_date"
        ].max()
        != EXPECTED_END_DATE
    ):
        raise RuntimeError(
            "Fin inesperado de cobertura: "
            f"{merged['first_available_market_date'].max()}"
        )

    for column in [
        "first_session_index",
        "embedding_row",
        "articles",
        "sources",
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

        if merged[column].mod(1).ne(0).any():
            raise RuntimeError(
                f"{column} contiene valores "
                "no enteros."
            )

        merged[column] = (
            merged[column]
            .astype(np.int64)
        )

    if (
        merged[
            "embedding_row"
        ].min()
        < 0
        or merged[
            "embedding_row"
        ].max()
        >= EXPECTED_EMBEDDING_ROWS
    ):
        raise RuntimeError(
            "Hay embedding_row fuera de rango."
        )

    date_session_map = (
        merged[
            [
                "first_available_market_date",
                "first_session_index",
            ]
        ]
        .drop_duplicates()
    )

    if (
        date_session_map
        .groupby(
            "first_available_market_date"
        )[
            "first_session_index"
        ]
        .nunique()
        .gt(1)
        .any()
    ):
        raise RuntimeError(
            "Una fecha tiene más de un "
            "first_session_index."
        )

    if (
        date_session_map
        .groupby(
            "first_session_index"
        )[
            "first_available_market_date"
        ]
        .nunique()
        .gt(1)
        .any()
    ):
        raise RuntimeError(
            "Un first_session_index corresponde "
            "a más de una fecha."
        )

    boolean_expectations = {
        "description_used":
            False,

        "legacy_semantic_labels_used":
            False,

        "financial_targets_used":
            False,

        "within_development_cutoff_v4":
            True,
    }

    for (
        column,
        expected_value,
    ) in boolean_expectations.items():
        converted = normalize_boolean(
            merged[column],
            column,
        )

        if converted.ne(
            expected_value
        ).any():
            raise RuntimeError(
                f"La fuente no cumple "
                f"{column}={expected_value}."
            )

    merged[
        "representative_canonical_title"
    ] = (
        merged[
            "representative_canonical_title"
        ]
        .astype("string")
        .str.strip()
    )

    if (
        merged[
            "representative_canonical_title"
        ]
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Existen títulos canónicos vacíos."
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

    merged.sort_values(
        [
            "ticker",
            "first_session_index",
            "news_unit_id_t1",
        ],
        inplace=True,
    )

    merged.reset_index(
        drop=True,
        inplace=True,
    )

    embeddings = np.load(
        EMBEDDINGS_FILE,
        mmap_mode="r",
    )

    if embeddings.shape != (
        EXPECTED_EMBEDDING_ROWS,
        EXPECTED_EMBEDDING_DIMENSIONS,
    ):
        raise RuntimeError(
            "Forma inesperada de embeddings: "
            f"{embeddings.shape}"
        )

    if embeddings.dtype != np.float32:
        raise RuntimeError(
            "Los embeddings no son float32."
        )

    return (
        config,
        embedding_manifest,
        merged,
        embeddings,
        episode_threshold,
        episode_gap,
        motif_threshold,
    )


def choose_best_index(
    similarities: np.ndarray,
) -> int:
    maximum = float(
        similarities.max()
    )

    candidates = np.flatnonzero(
        np.isclose(
            similarities,
            maximum,
            rtol=0.0,
            atol=1e-12,
        )
    )

    return int(
        candidates[0]
    )


def process_ticker(
    ticker: str,
    ticker_frame: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    episode_threshold: float,
    episode_gap: int,
    motif_threshold: float,
) -> dict[str, pd.DataFrame]:
    ticker_frame = (
        ticker_frame
        .sort_values(
            [
                "first_session_index",
                "news_unit_id_t1",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    episodes: dict[
        str,
        dict[str, Any],
    ] = {}

    motifs: dict[
        str,
        dict[str, Any],
    ] = {}

    active_episode_ids: list[str] = []

    maximum_motifs = len(
        ticker_frame
    )

    motif_matrix = np.empty(
        (
            maximum_motifs,
            EXPECTED_EMBEDDING_DIMENSIONS,
        ),
        dtype=np.float32,
    )

    motif_ids: list[str] = []
    motif_count = 0

    episode_counter = 0
    motif_counter = 0

    unit_records: list[
        dict[str, Any]
    ] = []

    for _, row in ticker_frame.iterrows():
        unit_id = str(
            row[
                "news_unit_id_t1"
            ]
        )

        current_date = str(
            row[
                "first_available_market_date"
            ]
        )

        current_session = int(
            row[
                "first_session_index"
            ]
        )

        embedding_row = int(
            row[
                "embedding_row"
            ]
        )

        vector = np.asarray(
            embeddings[
                embedding_row
            ],
            dtype=np.float32,
        )

        active_episode_ids = sorted(
            [
                episode_id
                for episode_id in active_episode_ids
                if (
                    current_session
                    - int(
                        episodes[
                            episode_id
                        ][
                            "last_session_index"
                        ]
                    )
                    <= episode_gap
                )
            ]
        )

        selected_episode_id: str | None = None
        episode_similarity = float(
            "-inf"
        )

        if active_episode_ids:
            representative_rows = np.asarray(
                [
                    int(
                        episodes[
                            episode_id
                        ][
                            "representative_embedding_row"
                        ]
                    )
                    for episode_id in active_episode_ids
                ],
                dtype=np.int64,
            )

            representative_matrix = np.asarray(
                embeddings[
                    representative_rows
                ],
                dtype=np.float32,
            )

            similarities = (
                representative_matrix
                @ vector
            )

            position = choose_best_index(
                similarities
            )

            episode_similarity = float(
                similarities[
                    position
                ]
            )

            if (
                episode_similarity
                >= episode_threshold
            ):
                selected_episode_id = (
                    active_episode_ids[
                        position
                    ]
                )

        new_episode_created = (
            selected_episode_id is None
        )

        if new_episode_created:
            episode_counter += 1

            selected_episode_id = (
                f"{ticker}-E"
                f"{episode_counter:06d}"
            )

            selected_motif_id: str | None = None
            motif_similarity = float(
                "-inf"
            )

            if motif_count > 0:
                motif_similarities = (
                    motif_matrix[
                        :motif_count
                    ]
                    @ vector
                )

                motif_position = (
                    choose_best_index(
                        motif_similarities
                    )
                )

                motif_similarity = float(
                    motif_similarities[
                        motif_position
                    ]
                )

                if (
                    motif_similarity
                    >= motif_threshold
                ):
                    selected_motif_id = (
                        motif_ids[
                            motif_position
                        ]
                    )

            new_motif_created = (
                selected_motif_id is None
            )

            if new_motif_created:
                motif_counter += 1

                selected_motif_id = (
                    f"{ticker}-M"
                    f"{motif_counter:06d}"
                )

                motif_similarity = 1.0

                motifs[
                    selected_motif_id
                ] = {
                    "ticker":
                        ticker,

                    "motif_id":
                        selected_motif_id,

                    "representative_episode_id":
                        selected_episode_id,

                    "representative_unit_id":
                        unit_id,

                    "representative_embedding_row":
                        embedding_row,

                    "representative_title":
                        str(
                            row[
                                "representative_canonical_title"
                            ]
                        ),

                    "first_date":
                        current_date,

                    "last_date":
                        current_date,

                    "first_session_index":
                        current_session,

                    "last_session_index":
                        current_session,

                    "episode_ids":
                        [],

                    "episode_start_sessions":
                        [],
                }

                motif_ids.append(
                    selected_motif_id
                )

                motif_matrix[
                    motif_count
                ] = vector

                motif_count += 1

            episodes[
                selected_episode_id
            ] = {
                "ticker":
                    ticker,

                "episode_id":
                    selected_episode_id,

                "motif_id":
                    selected_motif_id,

                "start_date":
                    current_date,

                "end_date":
                    current_date,

                "start_session_index":
                    current_session,

                "last_session_index":
                    current_session,

                "representative_unit_id":
                    unit_id,

                "representative_embedding_row":
                    embedding_row,

                "representative_title":
                    str(
                        row[
                            "representative_canonical_title"
                        ]
                    ),

                "representative_source":
                    (
                        ""
                        if pd.isna(
                            row[
                                "representative_source"
                            ]
                        )
                        else str(
                            row[
                                "representative_source"
                            ]
                        )
                    ),

                "member_unit_ids":
                    [unit_id],

                "member_sessions":
                    [current_session],

                "motif_assignment_similarity":
                    float(
                        motif_similarity
                    ),

                "motif_created_with_episode":
                    bool(
                        new_motif_created
                    ),
            }

            active_episode_ids.append(
                selected_episode_id
            )

            motifs[
                selected_motif_id
            ][
                "episode_ids"
            ].append(
                selected_episode_id
            )

            motifs[
                selected_motif_id
            ][
                "episode_start_sessions"
            ].append(
                current_session
            )

            motifs[
                selected_motif_id
            ][
                "last_date"
            ] = current_date

            motifs[
                selected_motif_id
            ][
                "last_session_index"
            ] = current_session

            episode_similarity = 1.0

        else:
            episode_state = episodes[
                selected_episode_id
            ]

            selected_motif_id = str(
                episode_state[
                    "motif_id"
                ]
            )

            episode_state[
                "end_date"
            ] = current_date

            episode_state[
                "last_session_index"
            ] = current_session

            episode_state[
                "member_unit_ids"
            ].append(
                unit_id
            )

            episode_state[
                "member_sessions"
            ].append(
                current_session
            )

            motif_similarity = float(
                episode_state[
                    "motif_assignment_similarity"
                ]
            )

            new_motif_created = False

        unit_records.append(
            {
                "news_unit_id_t1":
                    unit_id,

                "ticker":
                    ticker,

                "first_available_market_date":
                    current_date,

                "first_session_index":
                    current_session,

                "embedding_row":
                    embedding_row,

                "episode_id":
                    selected_episode_id,

                "motif_id":
                    selected_motif_id,

                "new_episode_created":
                    bool(
                        new_episode_created
                    ),

                "new_motif_created":
                    bool(
                        new_motif_created
                    ),

                "similarity_to_episode_representative":
                    float(
                        episode_similarity
                    ),

                "episode_assignment_threshold":
                    episode_threshold,

                "motif_assignment_similarity_at_episode_creation":
                    float(
                        motif_similarity
                    ),

                "motif_assignment_threshold":
                    motif_threshold,

                "representative_canonical_title":
                    str(
                        row[
                            "representative_canonical_title"
                        ]
                    ),

                "representative_source":
                    (
                        ""
                        if pd.isna(
                            row[
                                "representative_source"
                            ]
                        )
                        else str(
                            row[
                                "representative_source"
                            ]
                        )
                    ),

                "articles":
                    int(
                        row[
                            "articles"
                        ]
                    ),

                "sources":
                    int(
                        row[
                            "sources"
                        ]
                    ),

                "maximum_source_quality":
                    (
                        ""
                        if pd.isna(
                            row[
                                "maximum_source_quality"
                            ]
                        )
                        else str(
                            row[
                                "maximum_source_quality"
                            ]
                        )
                    ),
            }
        )

    episode_records: list[
        dict[str, Any]
    ] = []

    for episode_id in sorted(
        episodes
    ):
        state = episodes[
            episode_id
        ]

        member_sessions = state[
            "member_sessions"
        ]

        episode_records.append(
            {
                "ticker":
                    ticker,

                "episode_id":
                    episode_id,

                "motif_id":
                    str(
                        state[
                            "motif_id"
                        ]
                    ),

                "start_date":
                    str(
                        state[
                            "start_date"
                        ]
                    ),

                "end_date":
                    str(
                        state[
                            "end_date"
                        ]
                    ),

                "start_session_index":
                    int(
                        state[
                            "start_session_index"
                        ]
                    ),

                "end_session_index":
                    int(
                        state[
                            "last_session_index"
                        ]
                    ),

                "session_span":
                    int(
                        state[
                            "last_session_index"
                        ]
                        - state[
                            "start_session_index"
                        ]
                    ),

                "active_market_sessions":
                    int(
                        len(
                            set(
                                member_sessions
                            )
                        )
                    ),

                "member_units":
                    int(
                        len(
                            state[
                                "member_unit_ids"
                            ]
                        )
                    ),

                "representative_unit_id":
                    str(
                        state[
                            "representative_unit_id"
                        ]
                    ),

                "representative_embedding_row":
                    int(
                        state[
                            "representative_embedding_row"
                        ]
                    ),

                "representative_title":
                    str(
                        state[
                            "representative_title"
                        ]
                    ),

                "representative_source":
                    str(
                        state[
                            "representative_source"
                        ]
                    ),

                "motif_assignment_similarity":
                    float(
                        state[
                            "motif_assignment_similarity"
                        ]
                    ),

                "motif_created_with_episode":
                    bool(
                        state[
                            "motif_created_with_episode"
                        ]
                    ),
            }
        )

    motif_records: list[
        dict[str, Any]
    ] = []

    for motif_id in sorted(
        motifs
    ):
        state = motifs[
            motif_id
        ]

        start_sessions = state[
            "episode_start_sessions"
        ]

        motif_records.append(
            {
                "ticker":
                    ticker,

                "motif_id":
                    motif_id,

                "representative_episode_id":
                    str(
                        state[
                            "representative_episode_id"
                        ]
                    ),

                "representative_unit_id":
                    str(
                        state[
                            "representative_unit_id"
                        ]
                    ),

                "representative_embedding_row":
                    int(
                        state[
                            "representative_embedding_row"
                        ]
                    ),

                "representative_title":
                    str(
                        state[
                            "representative_title"
                        ]
                    ),

                "first_date":
                    str(
                        state[
                            "first_date"
                        ]
                    ),

                "last_date":
                    str(
                        state[
                            "last_date"
                        ]
                    ),

                "first_session_index":
                    int(
                        state[
                            "first_session_index"
                        ]
                    ),

                "last_session_index":
                    int(
                        state[
                            "last_session_index"
                        ]
                    ),

                "episode_count":
                    int(
                        len(
                            state[
                                "episode_ids"
                            ]
                        )
                    ),

                "unique_episode_start_sessions":
                    int(
                        len(
                            set(
                                start_sessions
                            )
                        )
                    ),

                "is_recurrent_two_or_more_episodes":
                    bool(
                        len(
                            state[
                                "episode_ids"
                            ]
                        )
                        >= 2
                    ),

                "is_recurrent_two_or_more_sessions":
                    bool(
                        len(
                            set(
                                start_sessions
                            )
                        )
                        >= 2
                    ),
            }
        )

    return {
        "units":
            pd.DataFrame(
                unit_records
            ),

        "episodes":
            pd.DataFrame(
                episode_records
            ),

        "motifs":
            pd.DataFrame(
                motif_records
            ),
    }


def build_activations(
    episodes: pd.DataFrame,
) -> pd.DataFrame:
    records: list[
        dict[str, Any]
    ] = []

    for (
        ticker,
        motif_id,
    ), group in episodes.groupby(
        [
            "ticker",
            "motif_id",
        ],
        sort=True,
    ):
        group = (
            group
            .sort_values(
                [
                    "start_session_index",
                    "episode_id",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        prior_episode_count = 0
        prior_start_sessions: set[
            int
        ] = set()

        for (
            session_index,
            session_group,
        ) in group.groupby(
            "start_session_index",
            sort=True,
        ):
            session_index = int(
                session_index
            )

            for _, row in (
                session_group.iterrows()
            ):
                records.append(
                    {
                        "ticker":
                            str(
                                ticker
                            ),

                        "reference_date":
                            str(
                                row[
                                    "start_date"
                                ]
                            ),

                        "session_index":
                            session_index,

                        "episode_id":
                            str(
                                row[
                                    "episode_id"
                                ]
                            ),

                        "motif_id":
                            str(
                                motif_id
                            ),

                        "prior_episode_count":
                            int(
                                prior_episode_count
                            ),

                        "prior_unique_start_sessions":
                            int(
                                len(
                                    prior_start_sessions
                                )
                            ),

                        "is_recurring_motif_activation":
                            bool(
                                prior_episode_count
                                >= 1
                            ),

                        "is_cross_session_recurrence":
                            bool(
                                len(
                                    prior_start_sessions
                                )
                                >= 1
                            ),
                    }
                )

            prior_episode_count += int(
                len(
                    session_group
                )
            )

            prior_start_sessions.add(
                session_index
            )

    activations = pd.DataFrame(
        records
    )

    activations.sort_values(
        [
            "ticker",
            "session_index",
            "episode_id",
        ],
        inplace=True,
    )

    activations.reset_index(
        drop=True,
        inplace=True,
    )

    return activations


def summarize_scope(
    scope: str,
    units: pd.DataFrame,
    episodes: pd.DataFrame,
    motifs: pd.DataFrame,
    activations: pd.DataFrame,
) -> dict[str, Any]:
    multiunit = episodes[
        episodes[
            "member_units"
        ]
        > 1
    ]

    recurring_motifs = motifs[
        motifs[
            "episode_count"
        ]
        >= 2
    ]

    cross_session_motifs = motifs[
        motifs[
            "unique_episode_start_sessions"
        ]
        >= 2
    ]

    recurring_activations = int(
        activations[
            "is_cross_session_recurrence"
        ]
        .sum()
    )

    return {
        "scope":
            scope,

        "units":
            int(
                len(
                    units
                )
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

        "singleton_episodes":
            int(
                episodes[
                    "member_units"
                ]
                .eq(1)
                .sum()
            ),

        "multiunit_episodes":
            int(
                len(
                    multiunit
                )
            ),

        "units_in_multiunit_episodes":
            int(
                multiunit[
                    "member_units"
                ]
                .sum()
            ),

        "episode_consolidation_rate":
            safe_ratio(
                int(
                    multiunit[
                        "member_units"
                    ]
                    .sum()
                ),
                len(
                    units
                ),
            ),

        "mean_units_per_multiunit_episode":
            (
                float(
                    multiunit[
                        "member_units"
                    ]
                    .mean()
                )
                if not multiunit.empty
                else None
            ),

        "maximum_episode_member_units":
            int(
                episodes[
                    "member_units"
                ]
                .max()
            ),

        "recurring_motifs_two_or_more_episodes":
            int(
                len(
                    recurring_motifs
                )
            ),

        "recurring_motifs_two_or_more_sessions":
            int(
                len(
                    cross_session_motifs
                )
            ),

        "motifs_with_at_least_3_episodes":
            int(
                motifs[
                    "episode_count"
                ]
                .ge(3)
                .sum()
            ),

        "motifs_with_at_least_5_episodes":
            int(
                motifs[
                    "episode_count"
                ]
                .ge(5)
                .sum()
            ),

        "motifs_with_at_least_8_episodes":
            int(
                motifs[
                    "episode_count"
                ]
                .ge(8)
                .sum()
            ),

        "maximum_motif_episode_count":
            int(
                motifs[
                    "episode_count"
                ]
                .max()
            ),

        "episode_activations":
            int(
                len(
                    activations
                )
            ),

        "cross_session_recurring_activations":
            recurring_activations,

        "cross_session_recurrence_rate":
            safe_ratio(
                recurring_activations,
                len(
                    activations
                ),
            ),
    }


def update_configuration(
    *,
    config: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
) -> Path:
    timestamp = utc_now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_full_semantic_"
            f"construction_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        backup,
    )

    outputs = manifest[
        "outputs"
    ]

    config[
        "semantic_construction"
    ] = {
        "status":
            "completed_and_validated",

        "run_id":
            RUN_ID,

        "run_directory":
            relative(
                RUN_DIRECTORY
            ),

        "method":
            (
                "chronological_frozen_"
                "representatives_without_"
                "indirect_chaining"
            ),

        "scope":
            "within_ticker",

        "episode_similarity_threshold":
            0.51,

        "episode_maximum_session_gap":
            2,

        "motif_similarity_threshold":
            0.72,

        "representatives_frozen":
            True,

        "indirect_chaining_allowed":
            False,

        "retroactive_merges":
            False,

        "unit_assignments":
            outputs[
                "unit_assignments"
            ][
                "path"
            ],

        "episodes":
            outputs[
                "episodes"
            ][
                "path"
            ],

        "motifs":
            outputs[
                "motifs"
            ][
                "path"
            ],

        "activations":
            outputs[
                "activations"
            ][
                "path"
            ],

        "summary_by_ticker":
            outputs[
                "summary_by_ticker"
            ][
                "path"
            ],

        "manifest":
            relative(
                manifest_path
            ),

        "predictive_feature_source":
            outputs[
                "activations"
            ][
                "path"
            ],

        "predictive_feature_rule":
            (
                "use_only_prior_episode_count_"
                "and_prior_unique_start_sessions_"
                "available_at_reference_date"
            ),

        "final_motif_episode_count_allowed_as_feature":
            False,

        "financial_data_used":
            False,

        "baseline_used":
            False,

        "post_reference_information_used":
            False,
    }

    config[
        "configuration_status"
    ] = (
        "semantic_construction_completed_"
        "signal_generation_pending"
    )

    atomic_json_write(
        CONFIG_FILE,
        config,
    )

    return backup


def main() -> None:
    started_at = utc_now()

    validate_required_files()

    if RUN_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe el directorio de ejecución:\n"
            f"{relative(RUN_DIRECTORY)}"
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

    MANIFEST_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    CONSTRUCTION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    (
        config,
        embedding_manifest,
        source,
        embeddings,
        episode_threshold,
        episode_gap,
        motif_threshold,
    ) = load_and_validate_inputs()

    print(
        "=== CONSTRUCCIÓN SEMÁNTICA COMPLETA T+1 ==="
    )

    print(
        "Run:",
        RUN_ID,
    )

    print(
        "Cobertura:",
        EXPECTED_START_DATE,
        "→",
        EXPECTED_END_DATE,
    )

    print(
        "Unidades:",
        f"{len(source):,}",
    )

    print(
        "Tickers:",
        EXPECTED_TICKERS,
    )

    print(
        "Umbral de episodio:",
        episode_threshold,
    )

    print(
        "Gap máximo de episodio:",
        episode_gap,
    )

    print(
        "Umbral de motivo:",
        motif_threshold,
    )

    print(
        "Representantes congelados:",
        True,
    )

    print(
        "Encadenamiento indirecto:",
        False,
    )

    print(
        "Procesamiento cronológico:",
        True,
    )

    print(
        "Información futura utilizada:",
        False,
    )

    print(
        "Workers:",
        WORKERS,
    )

    with threadpool_limits(
        limits=1
    ):
        results = Parallel(
            n_jobs=WORKERS,
            prefer="threads",
            verbose=10,
        )(
            delayed(
                process_ticker
            )(
                ticker,
                source[
                    source[
                        "ticker"
                    ]
                    == ticker
                ].copy(),
                embeddings,
                episode_threshold=
                    episode_threshold,
                episode_gap=
                    episode_gap,
                motif_threshold=
                    motif_threshold,
            )
            for ticker in EXPECTED_TICKERS
        )

    units = pd.concat(
        [
            result[
                "units"
            ]
            for result in results
        ],
        ignore_index=True,
    )

    episodes = pd.concat(
        [
            result[
                "episodes"
            ]
            for result in results
        ],
        ignore_index=True,
    )

    motifs = pd.concat(
        [
            result[
                "motifs"
            ]
            for result in results
        ],
        ignore_index=True,
    )

    units.sort_values(
        [
            "ticker",
            "first_session_index",
            "news_unit_id_t1",
        ],
        inplace=True,
    )

    episodes.sort_values(
        [
            "ticker",
            "start_session_index",
            "episode_id",
        ],
        inplace=True,
    )

    motifs.sort_values(
        [
            "ticker",
            "first_session_index",
            "motif_id",
        ],
        inplace=True,
    )

    units.reset_index(
        drop=True,
        inplace=True,
    )

    episodes.reset_index(
        drop=True,
        inplace=True,
    )

    motifs.reset_index(
        drop=True,
        inplace=True,
    )

    if len(units) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            "No se conservaron las "
            f"{EXPECTED_SOURCE_ROWS} unidades."
        )

    if (
        units[
            "news_unit_id_t1"
        ]
        .nunique()
        != EXPECTED_SOURCE_ROWS
    ):
        raise RuntimeError(
            "Existen unidades duplicadas "
            "o perdidas."
        )

    if (
        units[
            "episode_id"
        ]
        .isna()
        .any()
        or units[
            "episode_id"
        ]
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Existen unidades sin episodio."
        )

    if (
        units[
            "motif_id"
        ]
        .isna()
        .any()
        or units[
            "motif_id"
        ]
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Existen unidades sin motivo."
        )

    if (
        episodes[
            "episode_id"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Existen episode_id duplicados."
        )

    if (
        motifs[
            "motif_id"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Existen motif_id duplicados."
        )

    invalid_episode_assignments = units[
        (
            ~units[
                "new_episode_created"
            ]
        )
        & (
            units[
                "similarity_to_episode_representative"
            ]
            < episode_threshold
        )
    ]

    if not invalid_episode_assignments.empty:
        raise RuntimeError(
            "Existen asignaciones de episodio "
            "por debajo del umbral."
        )

    invalid_motif_assignments = episodes[
        (
            ~episodes[
                "motif_created_with_episode"
            ]
        )
        & (
            episodes[
                "motif_assignment_similarity"
            ]
            < motif_threshold
        )
    ]

    if not invalid_motif_assignments.empty:
        raise RuntimeError(
            "Existen asignaciones de motivo "
            "por debajo del umbral."
        )

    episode_count_validation = (
        units
        .groupby(
            "episode_id"
        )
        .size()
        .rename(
            "observed_member_units"
        )
        .reset_index()
        .merge(
            episodes[
                [
                    "episode_id",
                    "member_units",
                ]
            ],
            on="episode_id",
            how="inner",
            validate="one_to_one",
        )
    )

    if (
        episode_count_validation[
            "observed_member_units"
        ]
        .ne(
            episode_count_validation[
                "member_units"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Los conteos de unidades por "
            "episodio no coinciden."
        )

    motif_count_validation = (
        episodes
        .groupby(
            "motif_id"
        )
        .size()
        .rename(
            "observed_episode_count"
        )
        .reset_index()
        .merge(
            motifs[
                [
                    "motif_id",
                    "episode_count",
                ]
            ],
            on="motif_id",
            how="inner",
            validate="one_to_one",
        )
    )

    if (
        motif_count_validation[
            "observed_episode_count"
        ]
        .ne(
            motif_count_validation[
                "episode_count"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Los conteos de episodios por "
            "motivo no coinciden."
        )

    unit_episode_ticker_check = (
        units[
            [
                "episode_id",
                "ticker",
            ]
        ]
        .drop_duplicates()
        .merge(
            episodes[
                [
                    "episode_id",
                    "ticker",
                ]
            ],
            on="episode_id",
            how="inner",
            suffixes=(
                "_unit",
                "_episode",
            ),
            validate="one_to_one",
        )
    )

    if (
        unit_episode_ticker_check[
            "ticker_unit"
        ]
        .ne(
            unit_episode_ticker_check[
                "ticker_episode"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Existe una asignación de episodio "
            "entre tickers."
        )

    episode_motif_ticker_check = (
        episodes[
            [
                "motif_id",
                "ticker",
            ]
        ]
        .drop_duplicates()
        .merge(
            motifs[
                [
                    "motif_id",
                    "ticker",
                ]
            ],
            on="motif_id",
            how="inner",
            suffixes=(
                "_episode",
                "_motif",
            ),
            validate="one_to_one",
        )
    )

    if (
        episode_motif_ticker_check[
            "ticker_episode"
        ]
        .ne(
            episode_motif_ticker_check[
                "ticker_motif"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Existe una asignación de motivo "
            "entre tickers."
        )

    print(
        "Construyendo activaciones cronológicas..."
    )

    activations = build_activations(
        episodes
    )

    if len(activations) != len(episodes):
        raise RuntimeError(
            "Cada episodio debe tener una "
            "activación."
        )

    if (
        activations[
            "prior_episode_count"
        ]
        .lt(0)
        .any()
    ):
        raise RuntimeError(
            "Existen conteos históricos negativos."
        )

    summary_records = [
        summarize_scope(
            "GLOBAL",
            units,
            episodes,
            motifs,
            activations,
        )
    ]

    for ticker in EXPECTED_TICKERS:
        summary_records.append(
            summarize_scope(
                ticker,
                units[
                    units[
                        "ticker"
                    ]
                    == ticker
                ],
                episodes[
                    episodes[
                        "ticker"
                    ]
                    == ticker
                ],
                motifs[
                    motifs[
                        "ticker"
                    ]
                    == ticker
                ],
                activations[
                    activations[
                        "ticker"
                    ]
                    == ticker
                ],
            )
        )

    summary_by_ticker = pd.DataFrame(
        summary_records
    )

    global_summary = (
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
            global_summary[
                "cross_session_recurring_activations"
            ]
        )
        <= 0
    ):
        raise RuntimeError(
            "La construcción completa no "
            "produjo recurrencias."
        )

    summary = {
        "artifact":
            "semantic_construction_summary_t1",

        "project_id":
            "thesis_final_t1",

        "run_id":
            RUN_ID,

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
        },

        "parameters": {
            "episode_similarity_threshold":
                episode_threshold,

            "episode_maximum_session_gap":
                episode_gap,

            "motif_similarity_threshold":
                motif_threshold,

            "parameters_modified":
                False,
        },

        "construction": {
            "scope":
                "within_ticker",

            "chronological":
                True,

            "episode_assignment":
                (
                    "similarity_to_frozen_"
                    "episode_representative"
                ),

            "motif_assignment":
                (
                    "similarity_to_frozen_"
                    "motif_representative"
                ),

            "representatives_frozen":
                True,

            "indirect_chaining_allowed":
                False,

            "retroactive_merges":
                False,
        },

        "global_summary": {
            key: (
                None
                if pd.isna(
                    value
                )
                else (
                    value.item()
                    if hasattr(
                        value,
                        "item",
                    )
                    else value
                )
            )
            for key, value in (
                global_summary.items()
            )
        },

        "feature_safety": {
            "safe_feature_source":
                "semantic_motif_activations_t1.csv.gz",

            "safe_historical_fields": [
                "prior_episode_count",
                "prior_unique_start_sessions",
                "is_recurring_motif_activation",
                "is_cross_session_recurrence",
            ],

            "final_motif_episode_count_allowed_as_feature":
                False,

            "reason":
                (
                    "final motif totals include "
                    "episodes occurring after earlier "
                    "reference dates"
                ),
        },

        "methodological_controls": {
            "financial_data_read":
                False,

            "financial_targets_used":
                False,

            "baseline_read":
                False,

            "baseline_errors_used":
                False,

            "post_reference_information_used":
                False,

            "legacy_episode_outputs_used":
                False,

            "configuration_changed_only_after_validation":
                True,

            "predictive_improvement_evaluated":
                False,
        },
    }

    units_file = (
        CONSTRUCTION_DIRECTORY
        / UNIT_ASSIGNMENTS_NAME
    )

    episodes_file = (
        CONSTRUCTION_DIRECTORY
        / EPISODES_NAME
    )

    motifs_file = (
        CONSTRUCTION_DIRECTORY
        / MOTIFS_NAME
    )

    activations_file = (
        CONSTRUCTION_DIRECTORY
        / ACTIVATIONS_NAME
    )

    summary_by_ticker_file = (
        CONSTRUCTION_DIRECTORY
        / SUMMARY_BY_TICKER_NAME
    )

    summary_file = (
        CONSTRUCTION_DIRECTORY
        / SUMMARY_NAME
    )

    report_file = (
        REPORT_DIRECTORY
        / REPORT_NAME
    )

    manifest_file = (
        MANIFEST_DIRECTORY
        / MANIFEST_NAME
    )

    atomic_csv_write(
        units_file,
        units,
    )

    atomic_csv_write(
        episodes_file,
        episodes,
    )

    atomic_csv_write(
        motifs_file,
        motifs,
    )

    atomic_csv_write(
        activations_file,
        activations,
    )

    atomic_csv_write(
        summary_by_ticker_file,
        summary_by_ticker,
    )

    atomic_json_write(
        summary_file,
        summary,
    )

    report_lines = [
        "CONSTRUCCIÓN SEMÁNTICA COMPLETA T+1",
        "",
        f"Run: {RUN_ID}",
        (
            f"Cobertura: {EXPECTED_START_DATE} "
            f"→ {EXPECTED_END_DATE}"
        ),
        "",
        "PARÁMETROS",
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
        "RESULTADOS",
        (
            f"Unidades: "
            f"{global_summary['units']:,}"
        ),
        (
            f"Episodios: "
            f"{global_summary['episodes']:,}"
        ),
        (
            f"Motivos: "
            f"{global_summary['motifs']:,}"
        ),
        (
            "Unidades en episodios multiunidad: "
            f"{global_summary['units_in_multiunit_episodes']}"
        ),
        (
            "Tasa de consolidación: "
            f"{global_summary['episode_consolidation_rate']}"
        ),
        (
            "Motivos con al menos 2 episodios: "
            f"{global_summary['recurring_motifs_two_or_more_episodes']}"
        ),
        (
            "Motivos con al menos 2 sesiones: "
            f"{global_summary['recurring_motifs_two_or_more_sessions']}"
        ),
        (
            "Motivos con al menos 3 episodios: "
            f"{global_summary['motifs_with_at_least_3_episodes']}"
        ),
        (
            "Motivos con al menos 5 episodios: "
            f"{global_summary['motifs_with_at_least_5_episodes']}"
        ),
        (
            "Motivos con al menos 8 episodios: "
            f"{global_summary['motifs_with_at_least_8_episodes']}"
        ),
        (
            "Activaciones recurrentes: "
            f"{global_summary['cross_session_recurring_activations']}"
        ),
        (
            "Tasa de recurrencia: "
            f"{global_summary['cross_session_recurrence_rate']}"
        ),
        "",
        "CONTROLES",
        "Unidades conservadas: True",
        "Unidades sin episodio: 0",
        "Unidades sin motivo: 0",
        "Asignaciones bajo umbral: 0",
        "Encadenamiento indirecto: False",
        "Procesamiento cronológico: True",
        "Datos financieros utilizados: False",
        "Baseline utilizado: False",
        "Información futura utilizada: False",
        "",
        "IMPORTANTE PARA FEATURES",
        (
            "Usar semantic_motif_activations_t1.csv.gz "
            "y sus conteos históricos."
        ),
        (
            "No usar episode_count final del archivo "
            "de motivos como feature histórica."
        ),
        "",
        "Estado: COMPLETADO Y VALIDADO",
    ]

    report_file.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    final_manifest = (
        RUN_DIRECTORY
        / "00_manifest"
        / MANIFEST_NAME
    )

    final_units = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / UNIT_ASSIGNMENTS_NAME
    )

    final_episodes = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / EPISODES_NAME
    )

    final_motifs = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / MOTIFS_NAME
    )

    final_activations = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / ACTIVATIONS_NAME
    )

    final_summary_by_ticker = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / SUMMARY_BY_TICKER_NAME
    )

    final_summary = (
        RUN_DIRECTORY
        / "03_semantic_construction"
        / SUMMARY_NAME
    )

    final_report = (
        RUN_DIRECTORY
        / "08_reports"
        / REPORT_NAME
    )

    manifest = {
        "artifact":
            "semantic_construction_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "run_id":
            RUN_ID,

        "status":
            "completed_and_validated",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            utc_iso(),

        "sources": {
            "semantic_units": {
                "path":
                    config[
                        "sources"
                    ][
                        "semantic_units"
                    ],

                "rows":
                    EXPECTED_SOURCE_ROWS,
            },

            "embedding_manifest": {
                "path":
                    relative(
                        EMBEDDING_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        EMBEDDING_MANIFEST_FILE
                    ),
            },

            "embeddings": {
                "path":
                    relative(
                        EMBEDDINGS_FILE
                    ),

                "sha256":
                    sha256_file(
                        EMBEDDINGS_FILE
                    ),
            },

            "embedding_index": {
                "path":
                    relative(
                        EMBEDDING_INDEX_FILE
                    ),

                "sha256":
                    sha256_file(
                        EMBEDDING_INDEX_FILE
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

            "validated_pilot_manifest": {
                "path":
                    relative(
                        PILOT_MANIFEST_FILE
                    ),

                "sha256":
                    sha256_file(
                        PILOT_MANIFEST_FILE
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

            "workers":
                WORKERS,

            "parallel_scope":
                "ticker",

            "chronological":
                True,

            "episode_representative_frozen":
                True,

            "motif_representative_frozen":
                True,

            "indirect_chaining_allowed":
                False,

            "retroactive_merges":
                False,
        },

        "summary":
            summary,

        "outputs": {
            "unit_assignments": {
                "path":
                    relative(
                        final_units
                    ),

                "sha256":
                    sha256_file(
                        units_file
                    ),
            },

            "episodes": {
                "path":
                    relative(
                        final_episodes
                    ),

                "sha256":
                    sha256_file(
                        episodes_file
                    ),
            },

            "motifs": {
                "path":
                    relative(
                        final_motifs
                    ),

                "sha256":
                    sha256_file(
                        motifs_file
                    ),
            },

            "activations": {
                "path":
                    relative(
                        final_activations
                    ),

                "sha256":
                    sha256_file(
                        activations_file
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
                "methodological_controls"
            ],
    }

    atomic_json_write(
        manifest_file,
        manifest,
    )

    STAGING_DIRECTORY.rename(
        RUN_DIRECTORY
    )

    backup = update_configuration(
        config=config,
        manifest_path=
            final_manifest,
        manifest=manifest,
    )

    print("")
    print(
        "=== CONSTRUCCIÓN SEMÁNTICA "
        "COMPLETA VALIDADA ==="
    )

    print(
        "Run:",
        RUN_ID,
    )

    print(
        "Unidades:",
        f"{len(units):,}",
    )

    print(
        "Episodios:",
        f"{len(episodes):,}",
    )

    print(
        "Motivos:",
        f"{len(motifs):,}",
    )

    print(
        "Episodios multiunidad:",
        global_summary[
            "multiunit_episodes"
        ],
    )

    print(
        "Unidades en episodios multiunidad:",
        global_summary[
            "units_in_multiunit_episodes"
        ],
    )

    print(
        "Tasa de consolidación:",
        global_summary[
            "episode_consolidation_rate"
        ],
    )

    print(
        "Motivos con al menos 2 episodios:",
        global_summary[
            "recurring_motifs_two_or_more_episodes"
        ],
    )

    print(
        "Motivos con al menos 2 sesiones:",
        global_summary[
            "recurring_motifs_two_or_more_sessions"
        ],
    )

    print(
        "Motivos con al menos 3 episodios:",
        global_summary[
            "motifs_with_at_least_3_episodes"
        ],
    )

    print(
        "Motivos con al menos 5 episodios:",
        global_summary[
            "motifs_with_at_least_5_episodes"
        ],
    )

    print(
        "Motivos con al menos 8 episodios:",
        global_summary[
            "motifs_with_at_least_8_episodes"
        ],
    )

    print(
        "Activaciones recurrentes:",
        global_summary[
            "cross_session_recurring_activations"
        ],
    )

    print(
        "Tasa de recurrencia:",
        global_summary[
            "cross_session_recurrence_rate"
        ],
    )

    print(
        "Unidades sin episodio:",
        int(
            units[
                "episode_id"
            ]
            .isna()
            .sum()
        ),
    )

    print(
        "Unidades sin motivo:",
        int(
            units[
                "motif_id"
            ]
            .isna()
            .sum()
        ),
    )

    print(
        "Asignaciones de episodio bajo umbral:",
        len(
            invalid_episode_assignments
        ),
    )

    print(
        "Asignaciones de motivo bajo umbral:",
        len(
            invalid_motif_assignments
        ),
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
        "Información futura utilizada:",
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
        "Backup de configuración:",
        relative(
            backup
        ),
    )

    print("")
    print(
        "OK: construcción semántica completa "
        "lista para generar señales L1, L2-L3 y L4-L5."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO EN LA "
            "CONSTRUCCIÓN SEMÁNTICA COMPLETA"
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
            "No se utilizaron datos financieros."
        )

        print(
            "No se sobrescribieron resultados "
            "validados anteriores."
        )

        sys.exit(1)
