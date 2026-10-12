#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# ROOT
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

CANDIDATE_DIR = (
    ROOT
    / "data/runtime/candidates"
)

BACKUP_DIR = (
    ROOT
    / "data/runtime/backups"
)

PROMOTION_MANIFEST_DIR = (
    MANIFEST_DIR
    / "semantic_promotions"
)


# =============================================================================
# SCRIPTS
# =============================================================================

RESOLVER_SCRIPT = (
    ROOT
    / "src/pipeline/modules"
    / "p05_semantic_identity_resolver.py"
)

REPLAY_SCRIPT = (
    ROOT
    / "src/pipeline/modules"
    / "p05_semantic_state_replay.py"
)

VALIDATOR_SCRIPT = (
    ROOT
    / "src/pipeline/modules"
    / "p05_semantic_state_validator.py"
)


# =============================================================================
# ESTADO OFICIAL
# =============================================================================

SEMANTIC_STATE_MANIFEST = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)

REGISTRY_FILE = (
    STATE_DIR
    / "semantic_identity_registry_t1.csv.gz"
)

REGISTRY_MANIFEST = (
    MANIFEST_DIR
    / "semantic_identity_registry_manifest_t1.json"
)

GDELT_CONTROL_FILE = (
    STATE_DIR
    / "gdelt_acquisition_control_t1.csv"
)


STATE_FILES = {
    "units":
        STATE_DIR
        / "semantic_units_t1.csv.gz",

    "embedding_index":
        STATE_DIR
        / "semantic_embedding_index_t1.csv.gz",

    "embeddings":
        STATE_DIR
        / "semantic_title_embeddings_t1.npy",

    "assignments":
        STATE_DIR
        / "semantic_unit_episode_motif_assignments_t1.csv.gz",

    "episodes":
        STATE_DIR
        / "semantic_episodes_t1.csv.gz",

    "motifs":
        STATE_DIR
        / "semantic_motifs_t1.csv.gz",

    "activations":
        STATE_DIR
        / "semantic_motif_activations_t1.csv.gz",
}


# =============================================================================
# IDENTITY RESOLUTION CANDIDATE
# =============================================================================

IDENTITY_OUTPUT_DIR = (
    CANDIDATE_DIR
    / "semantic_identity_resolution_candidate"
)

RESOLVED_ARTICLES_FILE = (
    IDENTITY_OUTPUT_DIR
    / "semantic_articles_identity_resolved_candidate_t1.csv.gz"
)

NEW_UNITS_FILE = (
    IDENTITY_OUTPUT_DIR
    / "semantic_new_units_candidate_t1.csv.gz"
)

REGISTRY_DELTA_FILE = (
    IDENTITY_OUTPUT_DIR
    / "semantic_identity_registry_delta_t1.csv.gz"
)

IDENTITY_MANIFEST_FILE = (
    IDENTITY_OUTPUT_DIR
    / "semantic_identity_resolution_manifest_t1.json"
)


# =============================================================================
# INPUT ADAPTER PARA EL REPLAY
# =============================================================================

REPLAY_INPUT_DIR = (
    CANDIDATE_DIR
    / "semantic_replay_incremental_input"
)

REPLAY_INPUT_UNITS = (
    REPLAY_INPUT_DIR
    / "semantic_units_candidate_t1.csv.gz"
)

REPLAY_INPUT_ARTICLES = (
    REPLAY_INPUT_DIR
    / "semantic_articles_candidate_t1.csv.gz"
)

REPLAY_INPUT_MANIFEST = (
    REPLAY_INPUT_DIR
    / "semantic_preflight_manifest_t1.json"
)


# =============================================================================
# OUTPUT DEL REPLAY
# =============================================================================

REPLAY_OUTPUT_DIR = (
    CANDIDATE_DIR
    / "semantic_replay_candidate"
)

REPLAY_MANIFEST_FILE = (
    REPLAY_OUTPUT_DIR
    / "semantic_replay_candidate_manifest_t1.json"
)

REPLAY_FILES = {
    "units":
        REPLAY_OUTPUT_DIR
        / "semantic_units_candidate_t1.csv.gz",

    "embedding_index":
        REPLAY_OUTPUT_DIR
        / "semantic_embedding_index_candidate_t1.csv.gz",

    "embeddings":
        REPLAY_OUTPUT_DIR
        / "semantic_title_embeddings_candidate_t1.npy",

    "assignments":
        REPLAY_OUTPUT_DIR
        / "semantic_unit_episode_motif_assignments_candidate_t1.csv.gz",

    "episodes":
        REPLAY_OUTPUT_DIR
        / "semantic_episodes_candidate_t1.csv.gz",

    "motifs":
        REPLAY_OUTPUT_DIR
        / "semantic_motifs_candidate_t1.csv.gz",

    "activations":
        REPLAY_OUTPUT_DIR
        / "semantic_motif_activations_candidate_t1.csv.gz",
}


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

OPERATIONAL_GDELT_START = pd.Timestamp(
    "2026-07-10"
)

SCIENTIFIC_CUTOFF = pd.Timestamp(
    "2026-07-09"
)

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


def atomic_copy(
    source: Path,
    destination: Path,
) -> None:

    if not source.exists():

        raise FileNotFoundError(
            source
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_name(
        destination.name
        + ".tmp"
    )

    if temporary.exists():
        temporary.unlink()

    shutil.copy2(
        source,
        temporary,
    )

    os.replace(
        temporary,
        destination,
    )


# =============================================================================
# RESOLVER COMO FUENTE ÚNICA DEL TARGET
# =============================================================================

def load_resolver_module():

    if not RESOLVER_SCRIPT.exists():

        raise FileNotFoundError(
            RESOLVER_SCRIPT
        )

    spec = importlib.util.spec_from_file_location(
        "semantic_identity_resolver_runtime",
        RESOLVER_SCRIPT,
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            "No se pudo importar "
            "el resolver semántico."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    for name in [
        "load_state_and_registry",
        "load_financial_dates",
    ]:

        if not hasattr(
            module,
            name,
        ):

            raise RuntimeError(
                "Resolver no contiene "
                f"{name}."
            )

    return module


# =============================================================================
# GDELT COVERAGE GATE
# =============================================================================


def validate_gdelt_coverage(
    target: pd.Timestamp,
) -> dict:

    if not GDELT_CONTROL_FILE.exists():

        raise FileNotFoundError(
            GDELT_CONTROL_FILE
        )

    control = pd.read_csv(
        GDELT_CONTROL_FILE,
        low_memory=False,
    )

    required = {
        "date",
        "status",
    }

    missing = (
        required
        - set(
            control.columns
        )
    )

    if missing:

        raise RuntimeError(
            "GDELT control sin columnas requeridas: "
            f"{sorted(missing)}"
        )

    control["date"] = (
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        .dt.normalize()
    )

    control["status"] = (
        control["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    target = pd.Timestamp(
        target
    ).normalize()

    operational_start = pd.Timestamp(
        "2026-07-10"
    )

    expected_dates = pd.date_range(
        operational_start,
        target,
        freq="D",
    )

    actual = control.loc[
        control["date"].ge(
            operational_start
        )
        & control["date"].le(
            target
        )
    ].copy()

    actual_dates = set(
        actual["date"]
    )

    missing_dates = sorted(
        set(expected_dates)
        - actual_dates
    )

    if missing_dates:

        raise RuntimeError(
            "GDELT carece de fechas requeridas "
            "para la promoción semántica: "
            + ", ".join(
                value.strftime("%Y-%m-%d")
                for value in missing_dates
            )
        )

    accepted = (
        actual["status"].eq(
            "completed"
        )
        |
        (
            actual["date"].eq(
                target
            )
            & actual["status"].eq(
                "asof_market_close"
            )
        )
    )

    invalid = actual.loc[
        ~accepted,
        [
            "date",
            "status",
        ],
    ].copy()

    if not invalid.empty:

        invalid["date"] = (
            invalid["date"]
            .dt.strftime(
                "%Y-%m-%d"
            )
        )

        raise RuntimeError(
            "GDELT no tiene cobertura operacional "
            "suficiente para promover la sesión:\n"
            + invalid.to_string(
                index=False
            )
        )

    fully_completed = actual.loc[
        actual["status"].eq(
            "completed"
        ),
        "date",
    ]

    completed_through = (
        None
        if fully_completed.empty
        else fully_completed.max().strftime(
            "%Y-%m-%d"
        )
    )

    target_rows = actual.loc[
        actual["date"].eq(
            target
        ),
        "status",
    ]

    target_status = (
        None
        if target_rows.empty
        else str(
            target_rows.iloc[0]
        )
    )

    return {
        "status":
            "VALIDATED_GDELT_OPERATIONAL_COVERAGE",

        "coverage_through":
            target.strftime(
                "%Y-%m-%d"
            ),

        "completed_through":
            completed_through,

        "target_status":
            target_status,

        "calendar_dates_checked":
            int(
                len(
                    expected_dates
                )
            ),

        "pending_dates":
            [],
    }



# =============================================================================
# SUBPROCESOS
# =============================================================================

def run_captured(
    command: list[str],
    *,
    environment: dict | None = None,
    label: str,
) -> str:

    print("")
    print("=" * 100)
    print(label)
    print("=" * 100)

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
    )

    if result.stdout:
        print(
            result.stdout,
            end=(
                ""
                if result.stdout.endswith("\n")
                else "\n"
            ),
        )

    if result.stderr:
        print(
            result.stderr,
            file=sys.stderr,
            end=(
                ""
                if result.stderr.endswith("\n")
                else "\n"
            ),
        )

    if result.returncode != 0:

        raise RuntimeError(
            f"{label} terminó con "
            f"returncode={result.returncode}"
        )

    return (
        result.stdout
        + "\n"
        + result.stderr
    )


def run_streaming(
    command: list[str],
    *,
    environment: dict | None = None,
    label: str,
) -> None:

    print("")
    print("=" * 100)
    print(label)
    print("=" * 100)

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"{label} terminó con "
            f"returncode={result.returncode}"
        )


# =============================================================================
# SEMANTIC ENVIRONMENT
# =============================================================================

def validate_semantic_python(
    semantic_python: Path,
) -> None:

    if not semantic_python.exists():

        raise FileNotFoundError(
            "No existe el intérprete semántico: "
            f"{semantic_python}"
        )

    result = subprocess.run(
        [
            str(
                semantic_python
            ),
            "-c",
            (
                "import torch, sentence_transformers, "
                "numpy, pandas, joblib; "
                "print('SEMANTIC_ENV_OK')"
            ),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )

    if result.returncode != 0:

        print(
            result.stdout
        )

        print(
            result.stderr,
            file=sys.stderr,
        )

        raise RuntimeError(
            "El entorno semántico no pasa "
            "el preflight de dependencias."
        )

    if "SEMANTIC_ENV_OK" not in result.stdout:

        raise RuntimeError(
            "No se recibió SEMANTIC_ENV_OK."
        )

    print(
        "Semantic environment:",
        "OK",
    )


# =============================================================================
# IDENTITY RESOLUTION
# =============================================================================

def run_identity_resolution() -> str:

    output = run_captured(
        [
            sys.executable,
            str(
                RESOLVER_SCRIPT
            ),
        ],
        label=(
            "RESOLUCIÓN DE IDENTIDAD "
            "SEMÁNTICA"
        ),
    )

    statuses = [
        "RUN_STATUS: "
        "VALIDATED_SEMANTIC_IDENTITY_RESOLUTION",

        "RUN_STATUS: "
        "NO_NEW_IDENTITY_ROWS",

        "RUN_STATUS: "
        "COVERAGE_CHECK_REQUIRED",

        "RUN_STATUS: "
        "NO_UPDATE_NEEDED",
    ]

    matched = [
        status
        for status in statuses
        if status in output
    ]

    if len(
        matched
    ) != 1:

        raise RuntimeError(
            "No se pudo determinar un único "
            "RUN_STATUS del identity resolver."
        )

    return matched[
        0
    ].replace(
        "RUN_STATUS: ",
        "",
    )


# =============================================================================
# PREPARAR INPUT DEL REPLAY
# =============================================================================

def prepare_replay_input(
    *,
    target: pd.Timestamp,
    state_end: pd.Timestamp,
) -> tuple[
    int,
    int,
]:

    for path in [
        RESOLVED_ARTICLES_FILE,
        NEW_UNITS_FILE,
        REGISTRY_DELTA_FILE,
        IDENTITY_MANIFEST_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    identity_manifest = load_json(
        IDENTITY_MANIFEST_FILE
    )

    if (
        identity_manifest.get(
            "artifact"
        )
        !=
        "semantic_identity_resolution_candidate_t1"
    ):

        raise RuntimeError(
            "Artifact inesperado en "
            "identity resolution manifest."
        )

    if (
        identity_manifest.get(
            "status"
        )
        !=
        "validated_candidate_no_promotion"
    ):

        raise RuntimeError(
            "Identity candidate no está "
            "validado."
        )

    if (
        identity_manifest.get(
            "state_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Identity manifest declara "
            "state_modified != False."
        )

    if (
        identity_manifest.get(
            "registry_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Identity manifest declara "
            "registry_modified != False."
        )

    if (
        identity_manifest.get(
            "research_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Identity manifest declara "
            "research_modified != False."
        )

    range_info = identity_manifest.get(
        "range",
        {},
    )

    previous_end = pd.Timestamp(
        range_info[
            "previous_semantic_end"
        ]
    ).normalize()

    target_end = pd.Timestamp(
        range_info[
            "target_operational_end"
        ]
    ).normalize()

    if previous_end != state_end:

        raise RuntimeError(
            "Identity candidate fue construido "
            "contra otro estado previo."
        )

    if target_end != target:

        raise RuntimeError(
            "Identity candidate fue construido "
            "para otro target."
        )

    new_units = pd.read_csv(
        NEW_UNITS_FILE,
        low_memory=False,
    )

    resolved = pd.read_csv(
        RESOLVED_ARTICLES_FILE,
        low_memory=False,
    )

    if new_units.empty:

        raise RuntimeError(
            "Se solicitó replay pero "
            "new_units está vacío."
        )

    if new_units[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "new_units contiene IDs duplicados."
        )

    new_unit_ids = set(
        new_units[
            "news_unit_id_t1"
        ].astype(str)
    )

    replay_articles = resolved.loc[
        resolved[
            "news_unit_id_t1"
        ]
        .astype(str)
        .isin(
            new_unit_ids
        )
    ].copy()

    if replay_articles.empty:

        raise RuntimeError(
            "No existen artículos para las "
            "unidades realmente nuevas."
        )

    required_article_columns = [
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
    ]

    missing = [
        column
        for column in required_article_columns
        if column not in replay_articles.columns
    ]

    if missing:

        raise RuntimeError(
            "Resolved articles no contiene "
            f"columnas requeridas: {missing}"
        )

    replay_articles = replay_articles[
        required_article_columns
    ].copy()

    if set(
        replay_articles[
            "news_unit_id_t1"
        ].astype(str)
    ) != new_unit_ids:

        raise RuntimeError(
            "No todas las nuevas unidades "
            "tienen artículos en el replay."
        )

    if REPLAY_INPUT_DIR.exists():

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        backup = REPLAY_INPUT_DIR.with_name(
            REPLAY_INPUT_DIR.name
            + "_backup_"
            + stamp
        )

        REPLAY_INPUT_DIR.rename(
            backup
        )

        print(
            "Replay input anterior respaldado:",
            relative(
                backup
            ),
        )

    REPLAY_INPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    atomic_csv(
        new_units,
        REPLAY_INPUT_UNITS,
    )

    atomic_csv(
        replay_articles,
        REPLAY_INPUT_ARTICLES,
    )

    preflight = {
        "artifact":
            "semantic_operational_preflight_t1",

        "created_at_utc":
            utc_now(),

        "mode":
            "incremental_identity_resolved_candidate",

        "frozen_semantic_max_date":
            state_end.strftime(
                "%Y-%m-%d"
            ),

        "target_reference_date":
            target.strftime(
                "%Y-%m-%d"
            ),

        "candidate_units":
            int(
                len(
                    new_units
                )
            ),

        "pending_article_rows":
            int(
                len(
                    replay_articles
                )
            ),

        "candidate_status_counts": {
            "identity_valid_candidate":
                int(
                    len(
                        new_units
                    )
                )
        },

        "description_used":
            False,

        "financial_targets_used":
            False,

        "legacy_semantic_labels_used":
            False,

        "state_modified":
            False,

        "promotion_allowed":
            False,

        "research_modified":
            False,

        "source_identity_manifest":
            relative(
                IDENTITY_MANIFEST_FILE
            ),

        "source_identity_manifest_sha256":
            sha256_file(
                IDENTITY_MANIFEST_FILE
            ),
    }

    atomic_json(
        preflight,
        REPLAY_INPUT_MANIFEST,
    )

    return (
        int(
            len(
                new_units
            )
        ),
        int(
            len(
                replay_articles
            )
        ),
    )


# =============================================================================
# REPLAY
# =============================================================================

def run_replay(
    *,
    semantic_python: Path,
    workers: int,
) -> dict:

    validate_semantic_python(
        semantic_python
    )

    environment = os.environ.copy()

    environment[
        "THESIS_WORKERS"
    ] = str(
        workers
    )

    environment[
        "THESIS_SEMANTIC_SOURCE_CANDIDATE_DIR"
    ] = str(
        REPLAY_INPUT_DIR
    )

    run_streaming(
        [
            str(
                semantic_python
            ),
            str(
                REPLAY_SCRIPT
            ),
        ],
        environment=environment,
        label="REPLAY SEMÁNTICO",
    )

    manifest = load_json(
        REPLAY_MANIFEST_FILE
    )

    if (
        manifest.get(
            "artifact"
        )
        !=
        "semantic_operational_replay_candidate_t1"
    ):

        raise RuntimeError(
            "Artifact inesperado "
            "en replay manifest."
        )

    if (
        manifest.get(
            "status"
        )
        != "candidate_validated"
    ):

        raise RuntimeError(
            "Replay candidate no terminó "
            "validado."
        )

    if (
        manifest.get(
            "state_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Replay declaró state_modified "
            "distinto de False."
        )

    if (
        manifest.get(
            "research_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Replay declaró research_modified "
            "distinto de False."
        )

    if (
        manifest.get(
            "promotion_performed"
        )
        is not False
    ):

        raise RuntimeError(
            "Replay declaró promoción previa."
        )

    historical = manifest.get(
        "historical",
        {},
    )

    if (
        historical.get(
            "assignments_reproduced_exactly"
        )
        is not True
    ):

        raise RuntimeError(
            "Replay no certifica reproducción "
            "exacta del estado previo."
        )

    for path in REPLAY_FILES.values():

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    return manifest


# =============================================================================
# BACKUP / ROLLBACK
# =============================================================================

def create_state_backup(
    promotion_id: str,
) -> Path:

    destination = (
        BACKUP_DIR
        / (
            "before_semantic_promotion_"
            + promotion_id
        )
    )

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    state_backup = (
        destination
        / "state"
    )

    manifest_backup = (
        destination
        / "manifests"
    )

    state_backup.mkdir()

    manifest_backup.mkdir()

    for path in [
        *STATE_FILES.values(),
        REGISTRY_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        shutil.copy2(
            path,
            state_backup
            / path.name,
        )

    for path in [
        SEMANTIC_STATE_MANIFEST,
        REGISTRY_MANIFEST,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        shutil.copy2(
            path,
            manifest_backup
            / path.name,
        )

    return destination


def restore_state_backup(
    backup: Path,
) -> None:

    print("")
    print(
        "ROLLBACK:",
        backup,
    )

    state_backup = (
        backup
        / "state"
    )

    manifest_backup = (
        backup
        / "manifests"
    )

    for path in [
        *STATE_FILES.values(),
        REGISTRY_FILE,
    ]:

        source = (
            state_backup
            / path.name
        )

        if source.exists():

            atomic_copy(
                source,
                path,
            )

    for path in [
        SEMANTIC_STATE_MANIFEST,
        REGISTRY_MANIFEST,
    ]:

        source = (
            manifest_backup
            / path.name
        )

        if source.exists():

            atomic_copy(
                source,
                path,
            )

    print(
        "ROLLBACK COMPLETADO"
    )


# =============================================================================
# REGISTRY PROMOTION
# =============================================================================

def build_promoted_registry(
    *,
    registry_delta_available: bool,
    target: pd.Timestamp,
) -> pd.DataFrame:

    registry = pd.read_csv(
        REGISTRY_FILE,
        low_memory=False,
    )

    missing = [
        column
        for column in REGISTRY_COLUMNS
        if column not in registry.columns
    ]

    if missing:

        raise RuntimeError(
            "Registry oficial sin columnas: "
            f"{missing}"
        )

    if registry_delta_available:

        delta = pd.read_csv(
            REGISTRY_DELTA_FILE,
            low_memory=False,
        )

        missing_delta = [
            column
            for column in REGISTRY_COLUMNS
            if column not in delta.columns
        ]

        if missing_delta:

            raise RuntimeError(
                "Registry delta sin columnas: "
                f"{missing_delta}"
            )

        overlap = (
            set(
                registry[
                    "news_id"
                ].astype(str)
            )
            &
            set(
                delta[
                    "news_id"
                ].astype(str)
            )
        )

        if overlap:

            raise RuntimeError(
                "Registry delta intenta "
                "reescribir news_id previos."
            )

        registry = pd.concat(
            [
                registry,
                delta[
                    REGISTRY_COLUMNS
                ],
            ],
            ignore_index=True,
        )

    if registry[
        "news_id"
    ].duplicated().any():

        raise RuntimeError(
            "Registry promovida contiene "
            "news_id duplicados."
        )

    registry[
        "ticker"
    ] = (
        normalize_text(
            registry[
                "ticker"
            ]
        )
        .str.upper()
    )

    if set(
        registry[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKER_SET:

        raise RuntimeError(
            "Universo inesperado "
            "en registry promovida."
        )

    registry[
        "news_available_market_date"
    ] = parse_date(
        registry[
            "news_available_market_date"
        ]
    )

    if registry[
        "news_available_market_date"
    ].gt(
        target
    ).any():

        raise RuntimeError(
            "Registry promovida contiene "
            "información posterior al target."
        )

    registry.sort_values(
        [
            "ticker",
            "news_available_session_index",
            "news_id",
        ],
        inplace=True,
    )

    registry.reset_index(
        drop=True,
        inplace=True,
    )

    registry[
        "news_available_market_date"
    ] = registry[
        "news_available_market_date"
    ].dt.strftime(
        "%Y-%m-%d"
    )

    return registry


# =============================================================================
# CONTEOS DEL ESTADO
# =============================================================================

def state_counts() -> dict:

    units = pd.read_csv(
        STATE_FILES[
            "units"
        ],
        usecols=[
            "news_unit_id_t1",
        ],
        low_memory=False,
    )

    embedding_index = pd.read_csv(
        STATE_FILES[
            "embedding_index"
        ],
        usecols=[
            "news_unit_id_t1",
            "embedding_row",
        ],
        low_memory=False,
    )

    assignments = pd.read_csv(
        STATE_FILES[
            "assignments"
        ],
        usecols=[
            "news_unit_id_t1",
        ],
        low_memory=False,
    )

    episodes = pd.read_csv(
        STATE_FILES[
            "episodes"
        ],
        usecols=[
            "episode_id",
        ],
        low_memory=False,
    )

    motifs = pd.read_csv(
        STATE_FILES[
            "motifs"
        ],
        usecols=[
            "motif_id",
        ],
        low_memory=False,
    )

    activations = pd.read_csv(
        STATE_FILES[
            "activations"
        ],
        low_memory=False,
    )

    embeddings = np.load(
        STATE_FILES[
            "embeddings"
        ],
        mmap_mode="r",
    )

    if units[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Units promovidas contienen "
            "IDs duplicados."
        )

    if embedding_index[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Embedding index promovido "
            "contiene IDs duplicados."
        )

    if assignments[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Assignments promovidos "
            "contienen IDs duplicados."
        )

    unit_ids = set(
        units[
            "news_unit_id_t1"
        ].astype(str)
    )

    index_ids = set(
        embedding_index[
            "news_unit_id_t1"
        ].astype(str)
    )

    assignment_ids = set(
        assignments[
            "news_unit_id_t1"
        ].astype(str)
    )

    if (
        unit_ids
        != index_ids
        or unit_ids
        != assignment_ids
    ):

        raise RuntimeError(
            "Units/index/assignments "
            "no contienen los mismos IDs."
        )

    if embeddings.ndim != 2:

        raise RuntimeError(
            "Embeddings promovidos no son 2D."
        )

    if embeddings.shape[
        1
    ] != 384:

        raise RuntimeError(
            "Dimensión de embeddings inesperada."
        )

    return {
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


# =============================================================================
# ACTUALIZAR MANIFESTS
# =============================================================================

def update_semantic_manifest(
    *,
    target: pd.Timestamp,
    promotion_id: str,
    workers: int,
    replay_used: bool,
    replay_manifest: dict | None,
    identity_status: str,
) -> dict:

    manifest = load_json(
        SEMANTIC_STATE_MANIFEST
    )

    counts = state_counts()

    manifest[
        "artifact"
    ] = (
        "semantic_operational_state_t1"
    )

    manifest[
        "status"
    ] = (
        "validated_operational_state"
    )

    manifest[
        "counts"
    ] = counts

    manifest[
        "operational_extension_end"
    ] = target.strftime(
        "%Y-%m-%d"
    )

    manifest[
        "historical_assignments_reproduced_exactly"
    ] = True

    manifest[
        "research_modified"
    ] = False

    manifest[
        "scientific_history_rewritten"
    ] = False

    manifest[
        "promoted_at_utc"
    ] = utc_now()

    manifest[
        "promotion_id"
    ] = promotion_id

    manifest[
        "runtime_provenance"
    ] = {
        "workers":
            workers,

        "workers_are_methodological_parameter":
            False,

        "replay_used":
            replay_used,

        "identity_resolution_status":
            identity_status,
    }

    if replay_used:

        manifest[
            "source_candidate_manifest"
        ] = relative(
            REPLAY_MANIFEST_FILE
        )

        manifest[
            "source_candidate_manifest_sha256"
        ] = sha256_file(
            REPLAY_MANIFEST_FILE
        )

        if replay_manifest is not None:

            manifest[
                "embedding_model"
            ] = replay_manifest.get(
                "embedding_model"
            )

    else:

        manifest[
            "source_candidate_manifest"
        ] = (
            relative(
                IDENTITY_MANIFEST_FILE
            )
            if IDENTITY_MANIFEST_FILE.exists()
            else None
        )

    manifest[
        "outputs_sha256"
    ] = {
        path.name:
            sha256_file(
                path
            )
        for path in (
            STATE_FILES.values()
        )
    }

    return manifest


def update_registry_manifest(
    *,
    promoted_registry: pd.DataFrame,
    target: pd.Timestamp,
    promotion_id: str,
    state_unit_count: int,
) -> dict:

    manifest = load_json(
        REGISTRY_MANIFEST
    )

    registry_units = int(
        promoted_registry[
            "news_unit_id_t1"
        ].nunique()
    )

    if registry_units != state_unit_count:

        raise RuntimeError(
            "Registry promovida no cubre "
            "exactamente semantic units. "
            f"registry={registry_units:,}, "
            f"state={state_unit_count:,}"
        )

    dates = parse_date(
        promoted_registry[
            "news_available_market_date"
        ]
    )

    session_index = pd.to_numeric(
        promoted_registry[
            "news_available_session_index"
        ],
        errors="raise",
    )

    manifest[
        "artifact"
    ] = (
        "semantic_identity_registry_t1"
    )

    manifest[
        "status"
    ] = (
        "validated_operational_identity_registry"
    )

    manifest[
        "updated_at_utc"
    ] = utc_now()

    manifest[
        "operational_end"
    ] = target.strftime(
        "%Y-%m-%d"
    )

    manifest[
        "counts"
    ][
        "registry_rows"
    ] = int(
        len(
            promoted_registry
        )
    )

    manifest[
        "counts"
    ][
        "registry_units"
    ] = registry_units

    manifest[
        "counts"
    ][
        "state_units"
    ] = state_unit_count

    manifest[
        "range"
    ][
        "minimum_date"
    ] = dates.min().strftime(
        "%Y-%m-%d"
    )

    manifest[
        "range"
    ][
        "maximum_date"
    ] = dates.max().strftime(
        "%Y-%m-%d"
    )

    manifest[
        "range"
    ][
        "minimum_session_index"
    ] = int(
        session_index.min()
    )

    manifest[
        "range"
    ][
        "maximum_session_index"
    ] = int(
        session_index.max()
    )

    manifest[
        "output"
    ] = relative(
        REGISTRY_FILE
    )

    manifest[
        "last_promotion_id"
    ] = promotion_id

    manifest[
        "research_modified"
    ] = False

    return manifest


# =============================================================================
# POSTCHECK
# =============================================================================

def run_postcheck(
    expected_end: pd.Timestamp,
) -> None:

    output = run_captured(
        [
            sys.executable,
            str(
                VALIDATOR_SCRIPT
            ),
            "--validate-only",
        ],
        label="POSTCHECK SEMÁNTICO",
    )

    # El validador puede indicar:
    #
    # ALIGNED_NO_UPDATE
    #
    # o que aún quedan fechas por actualizar.
    #
    # Ambas situaciones son válidas durante un catch-up
    # sesión por sesión. Lo que NO puede fallar es la
    # validación interna de hashes/contratos.
    manifest = load_json(
        SEMANTIC_STATE_MANIFEST
    )

    actual_end = pd.Timestamp(
        manifest[
            "operational_extension_end"
        ]
    ).normalize()

    if actual_end != expected_end:

        raise RuntimeError(
            "Postcheck terminó con un semantic end "
            "distinto al target incremental. "
            f"expected={expected_end.date()}, "
            f"actual={actual_end.date()}"
        )

    if (
        "HASHES DEL ESTADO OFICIAL"
        not in output
    ):

        raise RuntimeError(
            "El validador semántico no ejecutó "
            "la auditoría de hashes esperada."
        )

    print(
        "Postcheck semantic end:",
        actual_end.date(),
    )

    print(
        "Postcheck hashes:",
        "VALIDADOS",
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=int(
            os.environ.get(
                "THESIS_WORKERS",
                "4",
            )
        ),
        help=(
            "Workers de runtime. "
            "Default actual: 4."
        ),
    )

    parser.add_argument(
        "--semantic-python",
        default=os.environ.get(
            "THESIS_SEMANTIC_PYTHON",
            str(
                ROOT
                / ".venv_semantic"
                / "bin/python"
            ),
        ),
        help=(
            "Python del entorno semántico."
        ),
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Construye y valida candidates "
            "pero no promociona estado."
        ),
    )

    args = parser.parse_args()

    if args.workers < 1:

        raise RuntimeError(
            "--workers debe ser >= 1."
        )

    # =================================================================
    # SEMANTIC PYTHON
    #
    # IMPORTANTE:
    # NO usar Path.resolve() aquí.
    #
    # En macOS, <venv>/bin/python suele ser un symlink al intérprete
    # base. Resolver el symlink convierte, por ejemplo:
    #
    #   .venv_semantic/bin/python
    #
    # en:
    #
    #   /Library/Frameworks/.../python3.11
    #
    # y al ejecutarlo se pierde el contexto del virtualenv y sus
    # paquetes (torch, sentence-transformers, etc.).
    #
    # Convertimos a ruta absoluta SIN resolver symlinks.
    # =================================================================

    semantic_python_input = Path(
        args.semantic_python
    ).expanduser()

    if semantic_python_input.is_absolute():

        semantic_python = (
            semantic_python_input
        )

    else:

        semantic_python = (
            ROOT
            / semantic_python_input
        )

    semantic_python = Path(
        os.path.abspath(
            str(
                semantic_python
            )
        )
    )

    print("=" * 100)
    print(
        "PROMOCIÓN SEMÁNTICA OPERACIONAL T+1"
    )
    print("=" * 100)

    print(
        "Workers runtime:",
        args.workers,
    )

    print(
        "Workers metodológicos:",
        "NO",
    )

    print(
        "Prepare only:",
        args.prepare_only,
    )

    print(
        "description:",
        "PROHIBIDO / NO USADO",
    )

    print(
        "Research:",
        "NO MODIFICADO",
    )

    resolver = load_resolver_module()

    (
        state_manifest,
        registry_manifest,
        state_end,
        registry,
        state_unit_ids,
    ) = resolver.load_state_and_registry()

    (
        financial_max,
        safe_target,
    ) = resolver.load_financial_dates()

    if state_end > safe_target:

        raise RuntimeError(
            "Semantic state está por delante "
            "del safe target."
        )

    if state_end == safe_target:

        target = safe_target

    else:

        target = (
            resolver.next_market_session_after(
                state_end,
                safe_target,
            )
        )

    registry_end = pd.Timestamp(
        registry_manifest[
            "operational_end"
        ]
    ).normalize()

    print("")
    print(
        "Semantic state hasta:",
        state_end.date(),
    )

    print(
        "Identity registry hasta:",
        registry_end.date(),
    )

    print(
        "Financial state hasta:",
        financial_max.date(),
    )

    print(
        "Target operacional seguro:",
        safe_target.date(),
    )

    if state_end < safe_target:

        print(
            "Target incremental:",
            target.date(),
        )

    if registry_end != state_end:

        raise RuntimeError(
            "Registry y semantic state "
            "no están alineados."
        )

    if state_end > safe_target:

        raise RuntimeError(
            "Semantic state está por delante "
            "del target seguro."
        )

    # =========================================================================
    # NO-OP
    # =========================================================================

    if state_end == safe_target:

        print("")
        print(
            "Actualización semántica requerida:",
            "NO",
        )

        print(
            "Replay requerido:",
            "NO",
        )

        print(
            "Promoción requerida:",
            "NO",
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print(
            "Registry modificada:",
            "NO",
        )

        print(
            "Research modificado:",
            "NO",
        )

        print("")
        print(
            "SEMANTIC_PROMOTION_STATUS: "
            "ALIGNED_NO_UPDATE"
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    # =========================================================================
    # GDELT COMPLETO ANTES DE PROCESAR SEMÁNTICA
    # =========================================================================

    gdelt_coverage = validate_gdelt_coverage(
        target
    )

    print("")
    print(
        "GDELT coverage:",
        "VALIDATED",
    )

    print(
        "GDELT operational coverage through:",
        gdelt_coverage[
            "coverage_through"
        ],
    )

    print(
        "GDELT fully completed through:",
        gdelt_coverage[
            "completed_through"
        ],
    )

    print(
        "GDELT target status:",
        gdelt_coverage[
            "target_status"
        ],
    )

    # =========================================================================
    # RESOLVER IDENTIDAD
    # =========================================================================

    identity_status = (
        run_identity_resolution()
    )

    print(
        "Identity status:",
        identity_status,
    )

    registry_delta_available = False
    replay_required = False
    new_units_count = 0
    replay_articles_count = 0
    replay_manifest = None

    if (
        identity_status
        ==
        "VALIDATED_SEMANTIC_IDENTITY_RESOLUTION"
    ):

        identity_manifest = load_json(
            IDENTITY_MANIFEST_FILE
        )

        counts = identity_manifest.get(
            "counts",
            {},
        )

        new_units_count = int(
            counts.get(
                "new_units",
                0,
            )
        )

        registry_delta_rows = int(
            counts.get(
                "registry_delta_rows",
                0,
            )
        )

        registry_delta_available = (
            registry_delta_rows
            > 0
        )

        replay_required = (
            new_units_count
            > 0
        )

    elif identity_status in {
        "NO_NEW_IDENTITY_ROWS",
        "COVERAGE_CHECK_REQUIRED",
    }:

        # GDELT coverage ya fue validada arriba.
        # Por tanto, ausencia de filas semánticas nuevas
        # no es por sí misma un gap.
        registry_delta_available = False
        replay_required = False

    else:

        raise RuntimeError(
            "Identity status inesperado: "
            f"{identity_status}"
        )

    # =========================================================================
    # REPLAY SOLO SI EXISTEN UNIDADES REALMENTE NUEVAS
    # =========================================================================

    if replay_required:

        (
            new_units_count,
            replay_articles_count,
        ) = prepare_replay_input(
            target=target,
            state_end=state_end,
        )

        print("")
        print(
            "Unidades nuevas para replay:",
            f"{new_units_count:,}",
        )

        print(
            "Artículos para replay:",
            f"{replay_articles_count:,}",
        )

        replay_manifest = run_replay(
            semantic_python=
                semantic_python,

            workers=
                args.workers,
        )

        combined_units = int(
            replay_manifest[
                "combined"
            ][
                "units"
            ]
        )

        expected_units = (
            len(
                state_unit_ids
            )
            + new_units_count
        )

        if combined_units != expected_units:

            raise RuntimeError(
                "Replay combined units inesperado. "
                f"expected={expected_units:,}, "
                f"actual={combined_units:,}"
            )

    else:

        print("")
        print(
            "Unidades realmente nuevas:",
            0,
        )

        print(
            "Replay requerido:",
            "NO",
        )

    # =========================================================================
    # PREPARE ONLY
    # =========================================================================

    if args.prepare_only:

        print("")
        print(
            "Prepare-only solicitado."
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print(
            "Registry modificada:",
            "NO",
        )

        print(
            "Research modificado:",
            "NO",
        )

        print("")
        print(
            "SEMANTIC_PROMOTION_STATUS: "
            "CANDIDATE_READY_NO_PROMOTION"
        )

        print(
            "RUN_STATUS: "
            "VALIDATED_SEMANTIC_PROMOTION_CANDIDATE"
        )

        return

    # =========================================================================
    # CONSTRUIR REGISTRY PROMOVIDA ANTES DE TOCAR ESTADO
    # =========================================================================

    promoted_registry = build_promoted_registry(
        registry_delta_available=
            registry_delta_available,

        target=
            target,
    )

    # =========================================================================
    # BACKUP
    # =========================================================================

    promotion_id = (
        "semantic_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    backup = create_state_backup(
        promotion_id
    )

    print("")
    print(
        "Backup oficial:",
        relative(
            backup
        ),
    )

    promotion_started = utc_now()

    # =========================================================================
    # TRANSACCIÓN LÓGICA
    # =========================================================================

    try:

        # ---------------------------------------------------------------------
        # 1. PROMOVER LOS 7 ARTEFACTOS SI HUBO REPLAY
        # ---------------------------------------------------------------------

        if replay_required:

            for key, source in (
                REPLAY_FILES.items()
            ):

                destination = STATE_FILES[
                    key
                ]

                atomic_copy(
                    source,
                    destination,
                )

        # ---------------------------------------------------------------------
        # 2. PROMOVER REGISTRY
        # ---------------------------------------------------------------------

        atomic_csv(
            promoted_registry,
            REGISTRY_FILE,
        )

        # ---------------------------------------------------------------------
        # 3. VALIDAR CONTEOS YA PROMOVIDOS
        # ---------------------------------------------------------------------

        counts = state_counts()

        state_units_after = int(
            counts[
                "units"
            ]
        )

        registry_unit_ids = set(
            promoted_registry[
                "news_unit_id_t1"
            ].astype(str)
        )

        state_units_frame = pd.read_csv(
            STATE_FILES[
                "units"
            ],
            usecols=[
                "news_unit_id_t1",
            ],
            low_memory=False,
        )

        state_unit_ids_after = set(
            state_units_frame[
                "news_unit_id_t1"
            ].astype(str)
        )

        if (
            registry_unit_ids
            != state_unit_ids_after
        ):

            raise RuntimeError(
                "Registry y semantic units "
                "no contienen los mismos IDs "
                "después de promoción."
            )

        # ---------------------------------------------------------------------
        # 4. MANIFEST SEMÁNTICO
        # ---------------------------------------------------------------------

        semantic_manifest = (
            update_semantic_manifest(
                target=
                    target,

                promotion_id=
                    promotion_id,

                workers=
                    args.workers,

                replay_used=
                    replay_required,

                replay_manifest=
                    replay_manifest,

                identity_status=
                    identity_status,
            )
        )

        atomic_json(
            semantic_manifest,
            SEMANTIC_STATE_MANIFEST,
        )

        # ---------------------------------------------------------------------
        # 5. MANIFEST REGISTRY
        # ---------------------------------------------------------------------

        registry_manifest_new = (
            update_registry_manifest(
                promoted_registry=
                    promoted_registry,

                target=
                    target,

                promotion_id=
                    promotion_id,

                state_unit_count=
                    state_units_after,
            )
        )

        # El hash debe calcularse después
        # de escribir la registry oficial.
        registry_manifest_new[
            "output_sha256"
        ] = sha256_file(
            REGISTRY_FILE
        )

        atomic_json(
            registry_manifest_new,
            REGISTRY_MANIFEST,
        )

        # ---------------------------------------------------------------------
        # 6. POSTCHECK OFICIAL
        # ---------------------------------------------------------------------

        run_postcheck(
            expected_end=target
        )

        # ---------------------------------------------------------------------
        # 7. MANIFEST DE PROMOCIÓN
        # ---------------------------------------------------------------------

        promotion_manifest = {
            "artifact":
                "semantic_operational_promotion_t1",

            "status":
                "validated_operational_promotion",

            "promotion_id":
                promotion_id,

            "started_at_utc":
                promotion_started,

            "completed_at_utc":
                utc_now(),

            "previous_semantic_end":
                state_end.strftime(
                    "%Y-%m-%d"
                ),

            "target_operational_end":
                target.strftime(
                    "%Y-%m-%d"
                ),

            "safe_operational_target":
                safe_target.strftime(
                    "%Y-%m-%d"
                ),

            "single_session_increment":
                True,

            "financial_state_end":
                financial_max.strftime(
                    "%Y-%m-%d"
                ),

            "gdelt_coverage":
                gdelt_coverage,

            "identity_status":
                identity_status,

            "replay_used":
                replay_required,

            "workers":
                args.workers,

            "workers_are_methodological_parameter":
                False,

            "new_units":
                new_units_count,

            "replay_articles":
                replay_articles_count,

            "registry_rows_after":
                int(
                    len(
                        promoted_registry
                    )
                ),

            "registry_units_after":
                int(
                    len(
                        registry_unit_ids
                    )
                ),

            "semantic_counts_after":
                counts,

            "semantic_outputs_sha256": {
                path.name:
                    sha256_file(
                        path
                    )
                for path in (
                    STATE_FILES.values()
                )
            },

            "registry_sha256":
                sha256_file(
                    REGISTRY_FILE
                ),

            "semantic_state_manifest_sha256":
                sha256_file(
                    SEMANTIC_STATE_MANIFEST
                ),

            "registry_manifest_sha256":
                sha256_file(
                    REGISTRY_MANIFEST
                ),

            "backup":
                relative(
                    backup
                ),

            "description_used":
                False,

            "research_modified":
                False,

            "scientific_history_rewritten":
                False,

            "rollback_performed":
                False,
        }

        PROMOTION_MANIFEST_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        promotion_manifest_file = (
            PROMOTION_MANIFEST_DIR
            / (
                promotion_id
                + ".json"
            )
        )

        atomic_json(
            promotion_manifest,
            promotion_manifest_file,
        )

    except Exception:

        restore_state_backup(
            backup
        )

        raise

    # =========================================================================
    # RESULTADO
    # =========================================================================

    print("")
    print("=" * 100)
    print("RESULTADO")
    print("=" * 100)

    print(
        "Previous semantic end:",
        state_end.date(),
    )

    print(
        "Target incremental promovido:",
        target.date(),
    )

    print(
        "Safe operational target:",
        safe_target.date(),
    )

    print(
        "Replay utilizado:",
        replay_required,
    )

    print(
        "Workers runtime:",
        args.workers,
    )

    print(
        "Unidades nuevas:",
        f"{new_units_count:,}",
    )

    print(
        "Semantic units totales:",
        f"{counts['units']:,}",
    )

    print(
        "Embedding rows:",
        f"{counts['embedding_rows']:,}",
    )

    print(
        "Episodes:",
        f"{counts['episodes']:,}",
    )

    print(
        "Motifs:",
        f"{counts['motifs']:,}",
    )

    print(
        "Activations:",
        f"{counts['activations']:,}",
    )

    print(
        "Registry rows:",
        f"{len(promoted_registry):,}",
    )

    print(
        "Registry units:",
        f"{len(registry_unit_ids):,}",
    )

    print(
        "Research modificado:",
        "NO",
    )

    print(
        "Historia científica reescrita:",
        "NO",
    )

    print(
        "Postcheck:",
        "VALIDADO",
    )

    print("")
    print(
        "SEMANTIC_PROMOTION_STATUS: "
        "VALIDATED_OPERATIONAL_PROMOTION"
    )

    print(
        "RUN_STATUS: "
        "VALIDATED_SEMANTIC_OPERATIONAL_PROMOTION"
    )


if __name__ == "__main__":
    main()
