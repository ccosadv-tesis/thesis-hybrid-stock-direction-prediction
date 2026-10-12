from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from joblib import Parallel, delayed
from sentence_transformers import SentenceTransformer
from threadpoolctl import threadpool_limits


# =============================================================================
# BOOTSTRAP DEL PROYECTO
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


from src.pipeline.modules.p05_semantic_episode_motif import (
    build_activations,
    process_ticker,
)


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

STATE_DIR = (
    ROOT
    / "data/runtime"
)

DEFAULT_SOURCE_CANDIDATE_DIR = (
    ROOT
    / "data/runtime/candidates"
    / "semantic_incremental_candidate"
)

SOURCE_CANDIDATE_DIR = Path(
    os.environ.get(
        "THESIS_SEMANTIC_SOURCE_CANDIDATE_DIR",
        str(
            DEFAULT_SOURCE_CANDIDATE_DIR
        ),
    )
).expanduser().resolve()

OUTPUT_DIR = (
    ROOT
    / "data/runtime/candidates"
    / "semantic_replay_candidate"
)

CONFIG_FILE = (
    ROOT
    / "config/pipeline_config_t1.json"
)

MODEL_MANIFEST_FILE = (
    ROOT
    / "manifests/scientific/environment"
    / "embedding_model_manifest_t1.json"
)


HISTORICAL_UNITS_FILE = (
    STATE_DIR
    / "semantic_units_t1.csv.gz"
)

HISTORICAL_EMBEDDING_INDEX_FILE = (
    STATE_DIR
    / "semantic_embedding_index_t1.csv.gz"
)

HISTORICAL_EMBEDDINGS_FILE = (
    STATE_DIR
    / "semantic_title_embeddings_t1.npy"
)

HISTORICAL_ASSIGNMENTS_FILE = (
    STATE_DIR
    / "semantic_unit_episode_motif_assignments_t1.csv.gz"
)

HISTORICAL_EPISODES_FILE = (
    STATE_DIR
    / "semantic_episodes_t1.csv.gz"
)

HISTORICAL_MOTIFS_FILE = (
    STATE_DIR
    / "semantic_motifs_t1.csv.gz"
)


NEW_UNITS_FILE = (
    SOURCE_CANDIDATE_DIR
    / "semantic_units_candidate_t1.csv.gz"
)

NEW_ARTICLES_FILE = (
    SOURCE_CANDIDATE_DIR
    / "semantic_articles_candidate_t1.csv.gz"
)

SOURCE_PREFLIGHT_MANIFEST_FILE = (
    SOURCE_CANDIDATE_DIR
    / "semantic_preflight_manifest_t1.json"
)


COMBINED_UNITS_FILE = (
    OUTPUT_DIR
    / "semantic_units_candidate_t1.csv.gz"
)

COMBINED_EMBEDDING_INDEX_FILE = (
    OUTPUT_DIR
    / "semantic_embedding_index_candidate_t1.csv.gz"
)

COMBINED_EMBEDDINGS_FILE = (
    OUTPUT_DIR
    / "semantic_title_embeddings_candidate_t1.npy"
)

ASSIGNMENTS_FILE = (
    OUTPUT_DIR
    / "semantic_unit_episode_motif_assignments_candidate_t1.csv.gz"
)

EPISODES_FILE = (
    OUTPUT_DIR
    / "semantic_episodes_candidate_t1.csv.gz"
)

MOTIFS_FILE = (
    OUTPUT_DIR
    / "semantic_motifs_candidate_t1.csv.gz"
)

ACTIVATIONS_FILE = (
    OUTPUT_DIR
    / "semantic_motif_activations_candidate_t1.csv.gz"
)

MANIFEST_FILE = (
    OUTPUT_DIR
    / "semantic_replay_candidate_manifest_t1.json"
)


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

# Los tamaños del estado histórico no se fijan aquí.
# Se derivan siempre del estado operacional validado vigente.
EXPECTED_DIMENSIONS = 384


# =============================================================================
# UTILIDADES
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def relative(path: Path) -> str:

    candidate = Path(path)

    if not candidate.is_absolute():
        candidate = ROOT / candidate

    try:
        return str(
            candidate.relative_to(ROOT)
        )

    except ValueError:
        pass

    resolved_candidate = candidate.resolve()

    runtime_aliases = (
        ROOT / "models/scientific",
        ROOT / "data",
        ROOT / "manifests",
        ROOT / "reports",
        ROOT / "artifacts",
        ROOT / ".venv_semantic",
    )

    for logical_root in runtime_aliases:

        if not (
            logical_root.exists()
            or logical_root.is_symlink()
        ):
            continue

        physical_root = (
            logical_root.resolve()
        )

        try:
            suffix = (
                resolved_candidate.relative_to(
                    physical_root
                )
            )

        except ValueError:
            continue

        logical_prefix = (
            logical_root.relative_to(
                ROOT
            )
        )

        return str(
            logical_prefix / suffix
        )

    raise ValueError(
        "Ruta fuera del runtime lógico del proyecto: "
        f"{candidate}"
    )


def sha256_file(path: Path) -> str:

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


def sha256_texts(
    values: list[str],
) -> str:

    digest = hashlib.sha256()

    for value in values:
        digest.update(
            value.encode(
                "utf-8"
            )
        )

        digest.update(
            b"\n"
        )

    return digest.hexdigest()


def atomic_csv(
    frame: pd.DataFrame,
    path: Path,
) -> None:

    temporary = path.with_name(
        path.name + ".tmp"
    )

    compression = None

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

    temporary.replace(
        path
    )


def atomic_json(
    payload: dict,
    path: Path,
) -> None:

    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(
        path
    )


def atomic_npy(
    array: np.ndarray,
    path: Path,
) -> None:

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "wb"
    ) as handle:
        np.save(
            handle,
            array,
            allow_pickle=False,
        )

    temporary.replace(
        path
    )


def prepare_output_directory() -> None:

    if OUTPUT_DIR.exists():

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        backup = OUTPUT_DIR.with_name(
            OUTPUT_DIR.name
            + "_backup_"
            + stamp
        )

        OUTPUT_DIR.rename(
            backup
        )

        print(
            "Candidate anterior respaldado:",
            relative(
                backup
            ),
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )


# =============================================================================
# CONFIGURACIÓN CONGELADA
# =============================================================================

def load_frozen_contract():

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    semantic = config[
        "semantic_calibration"
    ]

    episode_threshold = float(
        semantic[
            "episode_similarity_threshold"
        ]
    )

    episode_gap = int(
        semantic[
            "episode_maximum_session_gap"
        ]
    )

    motif_threshold = float(
        semantic[
            "motif_similarity_threshold"
        ]
    )

    if not np.isclose(
        episode_threshold,
        0.51,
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

    if not np.isclose(
        motif_threshold,
        0.72,
    ):
        raise RuntimeError(
            "Umbral de motif inesperado: "
            f"{motif_threshold}"
        )

    model_manifest = json.loads(
        MODEL_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    # -----------------------------------------------------------------
    # CONTRATO REAL DEL MODELO CONGELADO
    # -----------------------------------------------------------------

    if (
        model_manifest.get(
            "artifact"
        )
        != "embedding_model_manifest_t1"
    ):
        raise RuntimeError(
            "Artifact inesperado en el manifiesto del modelo: "
            f"{model_manifest.get('artifact')}"
        )

    if (
        model_manifest.get(
            "project_id"
        )
        != "thesis_final_t1"
    ):
        raise RuntimeError(
            "project_id inesperado en el manifiesto del modelo: "
            f"{model_manifest.get('project_id')}"
        )

    if (
        model_manifest.get(
            "status"
        )
        != "frozen_and_smoke_tested"
    ):
        raise RuntimeError(
            "Estado inesperado del modelo de embeddings: "
            f"{model_manifest.get('status')}"
        )

    model_info = model_manifest.get(
        "model",
        {},
    )

    if (
        model_info.get(
            "revision_status"
        )
        != "frozen_repository_commit"
    ):
        raise RuntimeError(
            "La revisión del modelo no está congelada: "
            f"{model_info.get('revision_status')}"
        )

    dimensions = int(
        model_info[
            "embedding_dimensions"
        ]
    )

    if dimensions != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            "Dimensión inesperada del modelo: "
            f"{dimensions}"
        )

    if (
        str(
            model_info.get(
                "embedding_normalization"
            )
        ).lower()
        != "l2"
    ):
        raise RuntimeError(
            "Normalización inesperada del embedding: "
            f"{model_info.get('embedding_normalization')}"
        )

    runtime = model_manifest.get(
        "runtime",
        {},
    )

    configured_workers = int(
        runtime.get(
            "configured_pipeline_workers",
            -1,
        )
    )

    # configured_workers pertenece a la provenance
    # del entorno utilizado al congelar/probar el modelo.
    # No es un parámetro metodológico.
    #
    # El número de workers de la ejecución actual puede
    # variar según la máquina sin alterar el modelo,
    # embeddings, thresholds ni reglas científicas.

    controls = model_manifest.get(
        "methodological_controls",
        {},
    )

    forbidden_true = [
        "model_trained_with_thesis_data",
        "financial_data_read",
        "financial_targets_used",
        "baseline_predictions_used",
        "baseline_errors_used",
        "legacy_outputs_used",
        "description_used",
        "blind_sample_used",
        "similarity_threshold_selected",
        "financial_performance_used_for_selection",
    ]

    invalid_controls = [
        key
        for key in forbidden_true
        if controls.get(key) is not False
    ]

    if invalid_controls:
        raise RuntimeError(
            "Controles metodológicos inesperados "
            "en el modelo congelado: "
            + ", ".join(
                invalid_controls
            )
        )

    # -----------------------------------------------------------------
    # RESOLUCIÓN DE RUTA DEL MODELO
    #
    # El manifiesto científico conserva la ruta histórica utilizada
    # cuando el modelo fue congelado. Tras la normalización del
    # repositorio, el mismo modelo reside físicamente bajo
    # models/scientific.
    #
    # No se modifica el manifiesto de provenance. El remapeo runtime
    # solo se permite para la ruta legacy conocida y únicamente si
    # model_id y revisión coinciden con la configuración operacional.
    # -----------------------------------------------------------------

    historical_model_relative = Path(
        model_info[
            "local_path"
        ]
    )

    model_path = (
        ROOT
        / historical_model_relative
    )

    if not model_path.exists():

        legacy_prefix = (
            "models",
            "thesis_final_t1",
        )

        if (
            historical_model_relative.parts[:2]
            != legacy_prefix
        ):
            raise FileNotFoundError(
                model_path
            )

        runtime_semantic = config.get(
            "semantic_method",
            {},
        )

        runtime_model_relative_raw = (
            runtime_semantic.get(
                "embedding_local_path"
            )
        )

        if not runtime_model_relative_raw:
            raise RuntimeError(
                "La ruta histórica del modelo no existe "
                "y semantic_method.embedding_local_path "
                "no está configurado."
            )

        manifest_model_id = str(
            model_info.get(
                "model_id",
                ""
            )
        ).strip()

        runtime_model_id = str(
            runtime_semantic.get(
                "embedding_model_id",
                ""
            )
        ).strip()

        if (
            runtime_model_id
            != manifest_model_id
        ):
            raise RuntimeError(
                "Model ID runtime distinto del contrato "
                "científico congelado: "
                f"{runtime_model_id!r} != "
                f"{manifest_model_id!r}"
            )

        manifest_revision = str(
            model_info.get(
                "resolved_revision",
                ""
            )
        ).strip()

        runtime_revision = str(
            runtime_semantic.get(
                "embedding_model_revision",
                ""
            )
        ).strip()

        if (
            runtime_revision
            != manifest_revision
        ):
            raise RuntimeError(
                "Revisión runtime distinta del contrato "
                "científico congelado: "
                f"{runtime_revision!r} != "
                f"{manifest_revision!r}"
            )

        runtime_model_relative = Path(
            runtime_model_relative_raw
        )

        if (
            runtime_model_relative.parts[:2]
            != (
                "models",
                "scientific",
            )
        ):
            raise RuntimeError(
                "Ruta runtime inesperada para el modelo "
                "científico: "
                f"{runtime_model_relative}"
            )

        if (
            runtime_model_relative.name
            != manifest_revision
        ):
            raise RuntimeError(
                "La ruta runtime no termina en la revisión "
                "congelada del modelo: "
                f"{runtime_model_relative}"
            )

        runtime_model_path = (
            ROOT
            / runtime_model_relative
        )

        if not runtime_model_path.exists():
            raise FileNotFoundError(
                runtime_model_path
            )

        model_path = runtime_model_path

        print("")
        print(
            "Ruta histórica del modelo:",
            relative(
                ROOT
                / historical_model_relative
            ),
        )
        print(
            "Ruta runtime del modelo:",
            relative(
                model_path
            ),
        )
        print(
            "Remapeo de layout:",
            "VALIDADO",
        )

    print("")
    print(
        "Contrato embedding:",
        "VALIDADO",
    )

    print(
        "Model status:",
        model_manifest[
            "status"
        ],
    )

    print(
        "Revision status:",
        model_info[
            "revision_status"
        ],
    )

    print(
        "Embedding dimensions:",
        dimensions,
    )

    print(
        "Normalization:",
        model_info[
            "embedding_normalization"
        ],
    )

    print(
        "Manifest provenance workers:",
        configured_workers,
    )

    print(
        "Runtime workers:",
        WORKERS,
    )

    return (
        episode_threshold,
        episode_gap,
        motif_threshold,
        model_path,
        model_manifest,
    )


# =============================================================================
# CARGA Y VALIDACIÓN DEL ESTADO
# =============================================================================

def load_historical_state():

    required = [
        HISTORICAL_UNITS_FILE,
        HISTORICAL_EMBEDDING_INDEX_FILE,
        HISTORICAL_EMBEDDINGS_FILE,
        HISTORICAL_ASSIGNMENTS_FILE,
        HISTORICAL_EPISODES_FILE,
        HISTORICAL_MOTIFS_FILE,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Faltan inputs del estado semántico "
            "operacional:\n"
            + "\n".join(
                missing
            )
        )

    historical_units = pd.read_csv(
        HISTORICAL_UNITS_FILE,
        low_memory=False,
    )

    historical_index = pd.read_csv(
        HISTORICAL_EMBEDDING_INDEX_FILE,
        low_memory=False,
    )

    historical_assignments = pd.read_csv(
        HISTORICAL_ASSIGNMENTS_FILE,
        low_memory=False,
    )

    historical_episodes = pd.read_csv(
        HISTORICAL_EPISODES_FILE,
        low_memory=False,
    )

    historical_motifs = pd.read_csv(
        HISTORICAL_MOTIFS_FILE,
        low_memory=False,
    )

    embeddings = np.load(
        HISTORICAL_EMBEDDINGS_FILE,
        mmap_mode="r",
    )

    required_unit_columns = {
        "news_unit_id_t1",
        "ticker",
        "first_available_market_date",
        "first_session_index",
        "representative_canonical_title",
    }

    missing_unit_columns = sorted(
        required_unit_columns
        - set(
            historical_units.columns
        )
    )

    if missing_unit_columns:

        raise RuntimeError(
            "Faltan columnas en semantic_units: "
            f"{missing_unit_columns}"
        )

    required_index_columns = {
        "news_unit_id_t1",
        "embedding_row",
    }

    missing_index_columns = sorted(
        required_index_columns
        - set(
            historical_index.columns
        )
    )

    if missing_index_columns:

        raise RuntimeError(
            "Faltan columnas en embedding index: "
            f"{missing_index_columns}"
        )

    required_assignment_columns = {
        "news_unit_id_t1",
        "episode_id",
        "motif_id",
        "embedding_row",
    }

    missing_assignment_columns = sorted(
        required_assignment_columns
        - set(
            historical_assignments.columns
        )
    )

    if missing_assignment_columns:

        raise RuntimeError(
            "Faltan columnas en assignments: "
            f"{missing_assignment_columns}"
        )

    historical_units[
        "news_unit_id_t1"
    ] = (
        historical_units[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    historical_index[
        "news_unit_id_t1"
    ] = (
        historical_index[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    historical_assignments[
        "news_unit_id_t1"
    ] = (
        historical_assignments[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )

    if historical_units[
        "news_unit_id_t1"
    ].isna().any():

        raise RuntimeError(
            "Hay unit IDs históricos nulos."
        )

    if historical_units[
        "news_unit_id_t1"
    ].eq("").any():

        raise RuntimeError(
            "Hay unit IDs históricos vacíos."
        )

    if historical_units[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Unidades históricas duplicadas."
        )

    if historical_index[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Índice histórico duplicado."
        )

    if historical_assignments[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Assignments históricos duplicados."
        )

    historical_unit_count = int(
        len(
            historical_units
        )
    )

    if historical_unit_count <= 0:

        raise RuntimeError(
            "El estado semántico histórico "
            "está vacío."
        )

    if len(
        historical_index
    ) != historical_unit_count:

        raise RuntimeError(
            "El embedding index no conserva "
            "una fila por unidad. "
            f"units={historical_unit_count:,}; "
            f"index={len(historical_index):,}"
        )

    if len(
        historical_assignments
    ) != historical_unit_count:

        raise RuntimeError(
            "Assignments no conserva "
            "una fila por unidad. "
            f"units={historical_unit_count:,}; "
            f"assignments="
            f"{len(historical_assignments):,}"
        )

    if embeddings.ndim != 2:

        raise RuntimeError(
            "La matriz histórica de embeddings "
            "no es bidimensional."
        )

    if embeddings.shape[
        1
    ] != EXPECTED_DIMENSIONS:

        raise RuntimeError(
            "Dimensión histórica inesperada: "
            f"{embeddings.shape}"
        )

    if embeddings.shape[
        0
    ] <= 0:

        raise RuntimeError(
            "No existen embeddings históricos."
        )

    unit_ids = set(
        historical_units[
            "news_unit_id_t1"
        ]
    )

    index_ids = set(
        historical_index[
            "news_unit_id_t1"
        ]
    )

    assignment_ids = set(
        historical_assignments[
            "news_unit_id_t1"
        ]
    )

    if index_ids != unit_ids:

        raise RuntimeError(
            "semantic_units y embedding_index "
            "no contienen exactamente "
            "los mismos unit IDs."
        )

    if assignment_ids != unit_ids:

        raise RuntimeError(
            "semantic_units y assignments "
            "no contienen exactamente "
            "los mismos unit IDs."
        )

    historical_index[
        "embedding_row"
    ] = pd.to_numeric(
        historical_index[
            "embedding_row"
        ],
        errors="raise",
    ).astype(
        np.int64
    )

    if historical_index[
        "embedding_row"
    ].lt(
        0
    ).any():

        raise RuntimeError(
            "embedding_row histórico negativo."
        )

    if historical_index[
        "embedding_row"
    ].ge(
        embeddings.shape[
            0
        ]
    ).any():

        raise RuntimeError(
            "embedding_row histórico fuera "
            "de la matriz."
        )

    used_embedding_rows = set(
        historical_index[
            "embedding_row"
        ].astype(int)
    )

    expected_embedding_rows = set(
        range(
            embeddings.shape[
                0
            ]
        )
    )

    if (
        used_embedding_rows
        != expected_embedding_rows
    ):

        raise RuntimeError(
            "El embedding index no referencia "
            "exactamente todas las filas "
            "del array de embeddings."
        )

    historical_units[
        "first_available_market_date"
    ] = pd.to_datetime(
        historical_units[
            "first_available_market_date"
        ]
        .astype("string")
        .str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()

    return (
        historical_units,
        historical_index,
        embeddings,
        historical_assignments,
        historical_episodes,
        historical_motifs,
    )


# =============================================================================
# NUEVAS UNIDADES
# =============================================================================

def load_new_units(
    historical_units: pd.DataFrame,
):

    new_units = pd.read_csv(
        NEW_UNITS_FILE,
        low_memory=False,
    )

    new_articles = pd.read_csv(
        NEW_ARTICLES_FILE,
        low_memory=False,
    )

    preflight_manifest = json.loads(
        SOURCE_PREFLIGHT_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        preflight_manifest.get(
            "state_modified"
        )
        is not False
    ):
        raise RuntimeError(
            "El preflight origen no declara "
            "state_modified=False."
        )

    if (
        "candidate_status"
        not in new_units.columns
    ):
        raise RuntimeError(
            "El candidate de unidades no "
            "contiene candidate_status."
        )

    new_units = new_units.loc[
        new_units[
            "candidate_status"
        ].eq(
            "identity_valid_candidate"
        )
    ].copy()

    if new_units.empty:
        raise RuntimeError(
            "No hay unidades nuevas válidas."
        )

    new_units[
        "ticker"
    ] = (
        new_units[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    new_units[
        "first_available_market_date"
    ] = pd.to_datetime(
        new_units[
            "first_available_market_date"
        ]
        .astype("string")
        .str.strip(),
        format="mixed",
        errors="raise",
    ).dt.normalize()

    historical_max_date = pd.to_datetime(
        historical_units[
            "first_available_market_date"
        ]
        .astype("string")
        .str.strip(),
        format="mixed",
        errors="raise",
    ).max().normalize()

    if (
        new_units[
            "first_available_market_date"
        ].min()
        <= historical_max_date
    ):
        raise RuntimeError(
            "El candidate contiene unidades "
            "anteriores o iguales al corte histórico."
        )

    historical_ids = set(
        historical_units[
            "news_unit_id_t1"
        ].astype(str)
    )

    overlap = (
        set(
            new_units[
                "news_unit_id_t1"
            ].astype(str)
        )
        & historical_ids
    )

    if overlap:
        raise RuntimeError(
            "Existen unit IDs que colisionan "
            "con el histórico: "
            f"{len(overlap)}"
        )

    if new_units[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "El candidate contiene unit IDs duplicados."
        )

    if (
        new_units[
            "representative_canonical_title"
        ]
        .astype("string")
        .fillna("")
        .str.strip()
        .eq("")
        .any()
    ):
        raise RuntimeError(
            "Hay candidate units sin título canónico."
        )

    if (
        "description_used"
        in new_units.columns
        and new_units[
            "description_used"
        ].astype(bool).any()
    ):
        raise RuntimeError(
            "description_used=True detectado."
        )

    providers = (
        new_articles[
            "provider_family"
        ]
        .astype(str)
        .str.lower()
        .str.strip()
        .value_counts()
        .to_dict()
    )

    return (
        new_units,
        new_articles,
        preflight_manifest,
        historical_max_date,
        providers,
    )


# =============================================================================
# EMBEDDINGS INCREMENTALES
# =============================================================================

def build_combined_embeddings(
    *,
    historical_units: pd.DataFrame,
    historical_index: pd.DataFrame,
    historical_embeddings: np.ndarray,
    new_units: pd.DataFrame,
    model_path: Path,
):

    historical = historical_units[
        [
            "news_unit_id_t1",
            "representative_canonical_title",
        ]
    ].merge(
        historical_index[
            [
                "news_unit_id_t1",
                "embedding_row",
            ]
        ],
        on="news_unit_id_t1",
        how="inner",
        validate="one_to_one",
    )

    if len(
        historical
    ) != len(
        historical_units
    ):

        raise RuntimeError(
            "La unión histórica unidad-embedding "
            "no conserva todas las filas. "
            f"units={len(historical_units):,}; "
            f"merged={len(historical):,}"
        )

    historical[
        "representative_canonical_title"
    ] = (
        historical[
            "representative_canonical_title"
        ]
        .astype(str)
        .str.strip()
    )

    title_row_counts = (
        historical.groupby(
            "representative_canonical_title"
        )[
            "embedding_row"
        ]
        .nunique()
    )

    if (
        title_row_counts
        > 1
    ).any():

        raise RuntimeError(
            "Un título histórico apunta a "
            "más de un embedding_row."
        )

    historical_title_to_row = (
        historical.drop_duplicates(
            "representative_canonical_title"
        )
        .set_index(
            "representative_canonical_title"
        )[
            "embedding_row"
        ]
        .astype(int)
        .to_dict()
    )

    new_units = new_units.copy()

    new_units[
        "representative_canonical_title"
    ] = (
        new_units[
            "representative_canonical_title"
        ]
        .astype(str)
        .str.strip()
    )

    new_titles = sorted(
        set(
            new_units[
                "representative_canonical_title"
            ]
        )
        - set(
            historical_title_to_row
        )
    )

    reused_historical_titles = int(
        new_units[
            "representative_canonical_title"
        ]
        .isin(
            historical_title_to_row
        )
        .sum()
    )

    print("")
    print("=" * 100)
    print("EMBEDDINGS INCREMENTALES")
    print("=" * 100)

    print(
        "Embeddings históricos:",
        historical_embeddings.shape,
    )

    print(
        "Unidades nuevas:",
        f"{len(new_units):,}",
    )

    print(
        "Unidades cuyo título reutiliza "
        "embedding histórico:",
        f"{reused_historical_titles:,}",
    )

    print(
        "Títulos únicos realmente nuevos:",
        f"{len(new_titles):,}",
    )

    torch.set_num_threads(
        WORKERS
    )

    torch.set_num_interop_threads(
        1
    )

    if new_titles:

        print(
            "Modelo:",
            relative(
                model_path
            ),
        )

        print(
            "Threads PyTorch:",
            WORKERS,
        )

        model = SentenceTransformer(
            str(
                model_path
            ),
            device="cpu",
        )

        new_vectors = model.encode(
            new_titles,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(
            np.float32
        )

        if new_vectors.shape != (
            len(new_titles),
            EXPECTED_DIMENSIONS,
        ):
            raise RuntimeError(
                "Shape inesperado de embeddings nuevos: "
                f"{new_vectors.shape}"
            )

    else:

        new_vectors = np.empty(
            (
                0,
                EXPECTED_DIMENSIONS,
            ),
            dtype=np.float32,
        )

    historical_array = np.asarray(
        historical_embeddings,
        dtype=np.float32,
    )

    combined_embeddings = np.vstack(
        [
            historical_array,
            new_vectors,
        ]
    )

    historical_embedding_count = int(
        historical_embeddings.shape[
            0
        ]
    )

    new_title_to_row = {
        title:
            historical_embedding_count
            + position
        for position, title
        in enumerate(
            new_titles
        )
    }

    title_to_row = {
        **historical_title_to_row,
        **new_title_to_row,
    }

    new_index = new_units[
        [
            "news_unit_id_t1",
            "ticker",
            "first_available_market_date",
            "representative_canonical_title",
        ]
    ].copy()

    new_index[
        "embedding_row"
    ] = (
        new_index[
            "representative_canonical_title"
        ]
        .map(
            title_to_row
        )
    )

    if new_index[
        "embedding_row"
    ].isna().any():

        raise RuntimeError(
            "No se pudo asignar embedding_row "
            "a todas las nuevas unidades."
        )

    new_index[
        "embedding_row"
    ] = (
        new_index[
            "embedding_row"
        ]
        .astype(int)
    )

    historical_index_out = (
        historical_index.copy()
    )

    combined_index = pd.concat(
        [
            historical_index_out,
            new_index[
                [
                    "news_unit_id_t1",
                    "ticker",
                    "first_available_market_date",
                    "embedding_row",
                ]
            ],
        ],
        ignore_index=True,
    )

    if combined_index[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Índice combinado contiene "
            "unit IDs duplicados."
        )

    return (
        new_units,
        new_index,
        combined_index,
        combined_embeddings,
        new_titles,
        reused_historical_titles,
    )


# =============================================================================
# PREPARAR INPUT PARA CONSTRUCTOR FINAL
# =============================================================================

def prepare_combined_units(
    historical_units: pd.DataFrame,
    historical_index: pd.DataFrame,
    new_units: pd.DataFrame,
    new_index: pd.DataFrame,
):

    required = [
        "news_unit_id_t1",
        "ticker",
        "first_available_market_date",
        "first_session_index",
        "representative_canonical_title",
        "representative_source",
        "articles",
        "sources",
        "maximum_source_quality",
    ]

    for label, frame in [
        (
            "histórico",
            historical_units,
        ),
        (
            "candidate",
            new_units,
        ),
    ]:

        missing = (
            set(
                required
            )
            - set(
                frame.columns
            )
        )

        if missing:
            raise RuntimeError(
                f"Faltan columnas en {label}: "
                f"{sorted(missing)}"
            )

    historical = (
        historical_units[
            required
        ]
        .merge(
            historical_index[
                [
                    "news_unit_id_t1",
                    "embedding_row",
                ]
            ],
            on="news_unit_id_t1",
            how="inner",
            validate="one_to_one",
        )
    )

    candidate = (
        new_units[
            required
        ]
        .merge(
            new_index[
                [
                    "news_unit_id_t1",
                    "embedding_row",
                ]
            ],
            on="news_unit_id_t1",
            how="inner",
            validate="one_to_one",
        )
    )

    combined = pd.concat(
        [
            historical,
            candidate,
        ],
        ignore_index=True,
    )

    combined[
        "ticker"
    ] = (
        combined[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    combined[
        "first_available_market_date"
    ] = pd.to_datetime(
        combined[
            "first_available_market_date"
        ]
        .astype("string")
        .str.strip(),
        format="mixed",
        errors="raise",
    ).dt.strftime(
        "%Y-%m-%d"
    )

    integer_columns = [
        "first_session_index",
        "embedding_row",
        "articles",
        "sources",
    ]

    for column in integer_columns:

        combined[
            column
        ] = pd.to_numeric(
            combined[
                column
            ],
            errors="raise",
        ).astype(
            np.int64
        )

    if sorted(
        combined[
            "ticker"
        ].unique()
    ) != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo combinado inesperado."
        )

    if combined[
        "news_unit_id_t1"
    ].duplicated().any():

        raise RuntimeError(
            "Unidades combinadas duplicadas."
        )

    return combined


# =============================================================================
# REPLAY EXACTO CON CONSTRUCTOR FINAL
# =============================================================================

def replay_semantic_construction(
    *,
    combined_units: pd.DataFrame,
    combined_embeddings: np.ndarray,
    episode_threshold: float,
    episode_gap: int,
    motif_threshold: float,
):

    print("")
    print("=" * 100)
    print("REPLAY DEL CONSTRUCTOR SEMÁNTICO FINAL")
    print("=" * 100)

    print(
        "Unidades combinadas:",
        f"{len(combined_units):,}",
    )

    print(
        "Embeddings combinados:",
        combined_embeddings.shape,
    )

    print(
        "Episode threshold:",
        episode_threshold,
    )

    print(
        "Episode max gap:",
        episode_gap,
    )

    print(
        "Motif threshold:",
        motif_threshold,
    )

    print(
        "Workers:",
        WORKERS,
    )

    print(
        "Implementación reutilizada:",
        (
            "src/pipeline/modules/"
            "semantic_episode_motif_"
            "construction.py"
        ),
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
                combined_units.loc[
                    combined_units[
                        "ticker"
                    ].eq(
                        ticker
                    )
                ].copy(),
                combined_embeddings,
                episode_threshold=
                    episode_threshold,
                episode_gap=
                    episode_gap,
                motif_threshold=
                    motif_threshold,
            )
            for ticker in EXPECTED_TICKERS
        )

    assignments = pd.concat(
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

    assignments.sort_values(
        [
            "ticker",
            "first_session_index",
            "news_unit_id_t1",
        ],
        inplace=True,
    )

    assignments.reset_index(
        drop=True,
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

    episodes.reset_index(
        drop=True,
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

    motifs.reset_index(
        drop=True,
        inplace=True,
    )

    activations = build_activations(
        episodes
    )

    return (
        assignments,
        episodes,
        motifs,
        activations,
    )


# =============================================================================
# AUDITORÍA DE INMUTABILIDAD HISTÓRICA
# =============================================================================

def audit_historical_replay(
    *,
    historical_assignments: pd.DataFrame,
    historical_episodes: pd.DataFrame,
    historical_motifs: pd.DataFrame,
    replay_assignments: pd.DataFrame,
    replay_episodes: pd.DataFrame,
    replay_motifs: pd.DataFrame,
):

    print("")
    print("=" * 100)
    print("AUDITORÍA DE REPRODUCCIÓN HISTÓRICA")
    print("=" * 100)

    historical_ids = set(
        historical_assignments[
            "news_unit_id_t1"
        ].astype(str)
    )

    replay_historical = (
        replay_assignments.loc[
            replay_assignments[
                "news_unit_id_t1"
            ]
            .astype(str)
            .isin(
                historical_ids
            )
        ]
        .copy()
    )

    if len(
        replay_historical
    ) != len(
        historical_assignments
    ):

        raise RuntimeError(
            "El replay no conserva todas las "
            "asignaciones históricas. "
            f"esperadas="
            f"{len(historical_assignments):,}; "
            f"replay="
            f"{len(replay_historical):,}"
        )

    columns_exact = [
        "episode_id",
        "motif_id",
        "new_episode_created",
        "new_motif_created",
        "embedding_row",
    ]

    left = historical_assignments[
        [
            "news_unit_id_t1",
            *columns_exact,
            "similarity_to_episode_representative",
            "motif_assignment_similarity_at_episode_creation",
        ]
    ].copy()

    right = replay_historical[
        [
            "news_unit_id_t1",
            *columns_exact,
            "similarity_to_episode_representative",
            "motif_assignment_similarity_at_episode_creation",
        ]
    ].copy()

    merged = left.merge(
        right,
        on="news_unit_id_t1",
        how="inner",
        suffixes=(
            "_old",
            "_new",
        ),
        validate="one_to_one",
    )

    if len(
        merged
    ) != len(
        historical_assignments
    ):

        raise RuntimeError(
            "La auditoría histórica no conserva "
            "todas las unidades previas. "
            f"esperadas="
            f"{len(historical_assignments):,}; "
            f"auditadas={len(merged):,}"
        )

    for column in columns_exact:

        mismatch = int(
            (
                merged[
                    f"{column}_old"
                ]
                .astype(str)
                !=
                merged[
                    f"{column}_new"
                ]
                .astype(str)
            ).sum()
        )

        print(
            f"{column:45s} mismatches={mismatch}"
        )

        if mismatch:
            raise RuntimeError(
                "El replay altera historia en "
                f"{column}: {mismatch}"
            )

    float_columns = [
        "similarity_to_episode_representative",
        "motif_assignment_similarity_at_episode_creation",
    ]

    for column in float_columns:

        old = pd.to_numeric(
            merged[
                f"{column}_old"
            ],
            errors="raise",
        )

        new = pd.to_numeric(
            merged[
                f"{column}_new"
            ],
            errors="raise",
        )

        maximum = float(
            (
                old
                - new
            )
            .abs()
            .max()
        )

        print(
            f"{column:45s} max_diff={maximum:.12g}"
        )

        if maximum > 1e-6:
            raise RuntimeError(
                "El replay cambia similitudes "
                f"históricas en {column}: "
                f"{maximum}"
            )

    # -----------------------------------------------------------------
    # REPRESENTANTES DE EPISODIOS HISTÓRICOS
    # -----------------------------------------------------------------

    episode_columns = [
        "episode_id",
        "motif_id",
        "start_date",
        "start_session_index",
        "representative_unit_id",
        "representative_embedding_row",
        "representative_title",
    ]

    episode_audit = (
        historical_episodes[
            episode_columns
        ]
        .merge(
            replay_episodes[
                episode_columns
            ],
            on="episode_id",
            how="left",
            suffixes=(
                "_old",
                "_new",
            ),
            validate="one_to_one",
        )
    )

    if episode_audit[
        "motif_id_new"
    ].isna().any():

        raise RuntimeError(
            "El replay perdió episodios históricos."
        )

    for column in (
        set(
            episode_columns
        )
        - {
            "episode_id"
        }
    ):

        mismatch = int(
            (
                episode_audit[
                    f"{column}_old"
                ]
                .astype(str)
                !=
                episode_audit[
                    f"{column}_new"
                ]
                .astype(str)
            ).sum()
        )

        if mismatch:

            raise RuntimeError(
                "Cambió un atributo congelado "
                "de episodios históricos: "
                f"{column}={mismatch}"
            )

    # -----------------------------------------------------------------
    # REPRESENTANTES DE MOTIFS HISTÓRICOS
    # -----------------------------------------------------------------

    motif_columns = [
        "motif_id",
        "representative_episode_id",
        "representative_unit_id",
        "representative_embedding_row",
        "representative_title",
        "first_date",
        "first_session_index",
    ]

    motif_audit = (
        historical_motifs[
            motif_columns
        ]
        .merge(
            replay_motifs[
                motif_columns
            ],
            on="motif_id",
            how="left",
            suffixes=(
                "_old",
                "_new",
            ),
            validate="one_to_one",
        )
    )

    if motif_audit[
        "representative_episode_id_new"
    ].isna().any():

        raise RuntimeError(
            "El replay perdió motifs históricos."
        )

    for column in (
        set(
            motif_columns
        )
        - {
            "motif_id"
        }
    ):

        mismatch = int(
            (
                motif_audit[
                    f"{column}_old"
                ]
                .astype(str)
                !=
                motif_audit[
                    f"{column}_new"
                ]
                .astype(str)
            ).sum()
        )

        if mismatch:

            raise RuntimeError(
                "Cambió un atributo congelado "
                "de motifs históricos: "
                f"{column}={mismatch}"
            )

    print("")
    print(
        "OK: historia semántica reproducida "
        "sin cambios de identidad ni representantes."
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    started_at = utc_now()

    print(
        "=" * 100
    )

    print(
        "SEMÁNTICA OPERACIONAL T1 "
        "— REPLAY CANDIDATO LIMPIO"
    )

    print(
        "=" * 100
    )

    print(
        "Estado modificado:",
        "NO",
    )

    print(
        "Research modificado:",
        "NO",
    )

    print(
        "Workers:",
        WORKERS,
    )

    print(
        "description:",
        "PROHIBIDO / NO USADO",
    )

    (
        episode_threshold,
        episode_gap,
        motif_threshold,
        model_path,
        model_manifest,
    ) = load_frozen_contract()

    (
        historical_units,
        historical_index,
        historical_embeddings,
        historical_assignments,
        historical_episodes,
        historical_motifs,
    ) = load_historical_state()

    (
        new_units,
        new_articles,
        preflight_manifest,
        historical_max_date,
        providers,
    ) = load_new_units(
        historical_units
    )

    print("")
    print(
        "Corte semántico congelado:",
        historical_max_date.date(),
    )

    print(
        "Unidades históricas:",
        f"{len(historical_units):,}",
    )

    print(
        "Unidades nuevas candidate:",
        f"{len(new_units):,}",
    )

    print(
        "Fuentes candidate:",
        providers,
    )

    print(
        "Rango candidate:",
        new_units[
            "first_available_market_date"
        ].min().date(),
        "->",
        new_units[
            "first_available_market_date"
        ].max().date(),
    )

    prepare_output_directory()

    (
        new_units,
        new_index,
        combined_index,
        combined_embeddings,
        new_titles,
        reused_historical_titles,
    ) = build_combined_embeddings(
        historical_units=
            historical_units,
        historical_index=
            historical_index,
        historical_embeddings=
            historical_embeddings,
        new_units=
            new_units,
        model_path=
            model_path,
    )

    combined_units = prepare_combined_units(
        historical_units=
            historical_units,
        historical_index=
            historical_index,
        new_units=
            new_units,
        new_index=
            new_index,
    )

    (
        replay_assignments,
        replay_episodes,
        replay_motifs,
        replay_activations,
    ) = replay_semantic_construction(
        combined_units=
            combined_units,
        combined_embeddings=
            combined_embeddings,
        episode_threshold=
            episode_threshold,
        episode_gap=
            episode_gap,
        motif_threshold=
            motif_threshold,
    )

    audit_historical_replay(
        historical_assignments=
            historical_assignments,
        historical_episodes=
            historical_episodes,
        historical_motifs=
            historical_motifs,
        replay_assignments=
            replay_assignments,
        replay_episodes=
            replay_episodes,
        replay_motifs=
            replay_motifs,
    )

    historical_episode_ids = set(
        historical_episodes[
            "episode_id"
        ].astype(str)
    )

    historical_motif_ids = set(
        historical_motifs[
            "motif_id"
        ].astype(str)
    )

    new_assignment_ids = set(
        new_units[
            "news_unit_id_t1"
        ].astype(str)
    )

    replay_new_assignments = (
        replay_assignments.loc[
            replay_assignments[
                "news_unit_id_t1"
            ]
            .astype(str)
            .isin(
                new_assignment_ids
            )
        ]
        .copy()
    )

    genuinely_new_episodes = (
        set(
            replay_episodes[
                "episode_id"
            ].astype(str)
        )
        - historical_episode_ids
    )

    genuinely_new_motifs = (
        set(
            replay_motifs[
                "motif_id"
            ].astype(str)
        )
        - historical_motif_ids
    )

    extended_historical_episodes = int(
        replay_new_assignments[
            "episode_id"
        ]
        .astype(str)
        .isin(
            historical_episode_ids
        )
        .sum()
    )

    assigned_to_historical_motifs = int(
        replay_new_assignments[
            "motif_id"
        ]
        .astype(str)
        .isin(
            historical_motif_ids
        )
        .sum()
    )

    # -----------------------------------------------------------------
    # PERSISTENCIA EXCLUSIVAMENTE CANDIDATE
    # -----------------------------------------------------------------

    combined_units_output = pd.concat(
        [
            historical_units,
            new_units[
                historical_units.columns.intersection(
                    new_units.columns
                ).tolist()
            ],
        ],
        ignore_index=True,
        sort=False,
    )

    atomic_csv(
        combined_units_output,
        COMBINED_UNITS_FILE,
    )

    atomic_csv(
        combined_index,
        COMBINED_EMBEDDING_INDEX_FILE,
    )

    atomic_npy(
        combined_embeddings,
        COMBINED_EMBEDDINGS_FILE,
    )

    atomic_csv(
        replay_assignments,
        ASSIGNMENTS_FILE,
    )

    atomic_csv(
        replay_episodes,
        EPISODES_FILE,
    )

    atomic_csv(
        replay_motifs,
        MOTIFS_FILE,
    )

    atomic_csv(
        replay_activations,
        ACTIVATIONS_FILE,
    )

    manifest = {
        "artifact":
            "semantic_operational_replay_candidate_t1",

        "created_at_utc":
            utc_now(),

        "started_at_utc":
            started_at,

        "status":
            "candidate_validated",

        "state_modified":
            False,

        "research_modified":
            False,

        "promotion_performed":
            False,

        "workers":
            WORKERS,

        "semantic_contract": {
            "constructor":
                (
                    "src/pipeline/modules/"
                    "semantic_episode_motif_"
                    "construction.py"
                ),

            "episode_similarity_threshold":
                episode_threshold,

            "episode_maximum_session_gap":
                episode_gap,

            "motif_similarity_threshold":
                motif_threshold,

            "representatives_frozen":
                True,

            "description_used":
                False,

            "financial_targets_used_for_semantic_construction":
                False,
        },

        "embedding_model": {
            "model_id":
                model_manifest[
                    "model"
                ][
                    "model_id"
                ],

            "resolved_revision":
                model_manifest[
                    "model"
                ][
                    "resolved_revision"
                ],

            "dimensions":
                EXPECTED_DIMENSIONS,

            "normalized_l2":
                True,
        },

        "historical": {
            "semantic_cutoff":
                str(
                    historical_max_date.date()
                ),

            "units":
                int(
                    len(
                        historical_units
                    )
                ),

            "embeddings":
                int(
                    historical_embeddings.shape[
                        0
                    ]
                ),

            "episodes":
                int(
                    len(
                        historical_episodes
                    )
                ),

            "motifs":
                int(
                    len(
                        historical_motifs
                    )
                ),

            "assignments_reproduced_exactly":
                True,
        },

        "incremental": {
            "units":
                int(
                    len(
                        new_units
                    )
                ),

            "new_unique_titles":
                int(
                    len(
                        new_titles
                    )
                ),

            "historical_title_reuses":
                int(
                    reused_historical_titles
                ),

            "new_episodes":
                int(
                    len(
                        genuinely_new_episodes
                    )
                ),

            "new_motifs":
                int(
                    len(
                        genuinely_new_motifs
                    )
                ),

            "new_units_attached_to_historical_episode":
                int(
                    extended_historical_episodes
                ),

            "new_units_assigned_to_historical_motif":
                int(
                    assigned_to_historical_motifs
                ),

            "providers":
                {
                    str(key):
                        int(value)
                    for key, value
                    in providers.items()
                },

            "source_preflight_manifest":
                relative(
                    SOURCE_PREFLIGHT_MANIFEST_FILE
                ),
        },

        "combined": {
            "units":
                int(
                    len(
                        combined_units
                    )
                ),

            "embedding_rows":
                int(
                    combined_embeddings.shape[
                        0
                    ]
                ),

            "episodes":
                int(
                    len(
                        replay_episodes
                    )
                ),

            "motifs":
                int(
                    len(
                        replay_motifs
                    )
                ),

            "activations":
                int(
                    len(
                        replay_activations
                    )
                ),
        },

        "input_hashes": {
            "historical_units":
                sha256_file(
                    HISTORICAL_UNITS_FILE
                ),

            "historical_embedding_index":
                sha256_file(
                    HISTORICAL_EMBEDDING_INDEX_FILE
                ),

            "historical_embeddings":
                sha256_file(
                    HISTORICAL_EMBEDDINGS_FILE
                ),

            "historical_assignments":
                sha256_file(
                    HISTORICAL_ASSIGNMENTS_FILE
                ),

            "new_units":
                sha256_file(
                    NEW_UNITS_FILE
                ),

            "new_articles":
                sha256_file(
                    NEW_ARTICLES_FILE
                ),

            "new_title_set_sha256":
                sha256_texts(
                    new_titles
                ),
        },

        "outputs": {
            "units":
                relative(
                    COMBINED_UNITS_FILE
                ),

            "embedding_index":
                relative(
                    COMBINED_EMBEDDING_INDEX_FILE
                ),

            "embeddings":
                relative(
                    COMBINED_EMBEDDINGS_FILE
                ),

            "assignments":
                relative(
                    ASSIGNMENTS_FILE
                ),

            "episodes":
                relative(
                    EPISODES_FILE
                ),

            "motifs":
                relative(
                    MOTIFS_FILE
                ),

            "activations":
                relative(
                    ACTIVATIONS_FILE
                ),
        },
    }

    atomic_json(
        manifest,
        MANIFEST_FILE,
    )

    print("")
    print("=" * 100)
    print("RESULTADO CANDIDATE")
    print("=" * 100)

    print(
        "Unidades históricas:",
        f"{len(historical_units):,}",
    )

    print(
        "Unidades nuevas:",
        f"{len(new_units):,}",
    )

    print(
        "Unidades combinadas:",
        f"{len(combined_units):,}",
    )

    print(
        "Embeddings históricos:",
        f"{historical_embeddings.shape[0]:,}",
    )

    print(
        "Títulos realmente nuevos:",
        f"{len(new_titles):,}",
    )

    print(
        "Embedding rows combinados:",
        f"{combined_embeddings.shape[0]:,}",
    )

    print(
        "Episodios históricos:",
        f"{len(historical_episodes):,}",
    )

    print(
        "Episodios nuevos:",
        f"{len(genuinely_new_episodes):,}",
    )

    print(
        "Motifs históricos:",
        f"{len(historical_motifs):,}",
    )

    print(
        "Motifs nuevos:",
        f"{len(genuinely_new_motifs):,}",
    )

    print(
        "Nuevas unidades unidas a episodio histórico:",
        f"{extended_historical_episodes:,}",
    )

    print(
        "Nuevas unidades asociadas a motif histórico:",
        f"{assigned_to_historical_motifs:,}",
    )

    print(
        "Activaciones totales:",
        f"{len(replay_activations):,}",
    )

    print("")
    print(
        "Candidate:",
        relative(
            OUTPUT_DIR
        ),
    )

    print(
        "Manifest:",
        relative(
            MANIFEST_FILE
        ),
    )

    print("")
    print(
        "STATE MODIFICADO: NO"
    )

    print(
        "RESEARCH MODIFICADO: NO"
    )

    print(
        "PROMOCIÓN: NO"
    )

    print(
        "RUN_STATUS: CANDIDATE_VALIDATED"
    )


if __name__ == "__main__":
    main()
