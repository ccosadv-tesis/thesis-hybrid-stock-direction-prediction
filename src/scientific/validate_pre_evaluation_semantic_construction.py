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
    / "00_manifest/run_manifest_t1.json"
)

EMBEDDINGS_FILE = (
    EMBEDDING_RUN_DIRECTORY
    / "02_embeddings/semantic_title_embeddings_t1.npy"
)

EMBEDDING_INDEX_FILE = (
    EMBEDDING_RUN_DIRECTORY
    / "02_embeddings/semantic_embedding_index_t1.csv.gz"
)

CALIBRATION_RUN_ID = "calibration_20260727_231117"

PARAMETER_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
    / "03_parameter_selection/reproducible_parameter_selection_t1"
)

SELECTED_PARAMETERS_FILE = (
    PARAMETER_DIRECTORY
    / "selected_semantic_parameters_t1.json"
)

PARAMETER_MANIFEST_FILE = (
    PARAMETER_DIRECTORY
    / "semantic_parameter_selection_manifest_t1.json"
)

STABILITY_MANIFEST_FILE = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
    / "04_parameter_stability/reproducible_stability_audit_t1"
    / "semantic_parameter_stability_manifest_t1.json"
)

OUTPUT_PARENT = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
    / "05_semantic_construction_pilot"
)

FINAL_DIRECTORY = (
    OUTPUT_PARENT
    / "reproducible_pre_evaluation_pilot_t1"
)

STAGING_DIRECTORY = (
    OUTPUT_PARENT
    / ".staging_reproducible_pre_evaluation_pilot_t1"
)

UNIT_ASSIGNMENTS_NAME = (
    "semantic_unit_episode_motif_assignments_pilot_t1.csv.gz"
)

EPISODES_NAME = (
    "semantic_episodes_pilot_t1.csv.gz"
)

MOTIFS_NAME = (
    "semantic_motifs_pilot_t1.csv.gz"
)

ACTIVATIONS_NAME = (
    "semantic_motif_activations_pilot_t1.csv.gz"
)

SUMMARY_BY_TICKER_NAME = (
    "semantic_construction_summary_by_ticker_pilot_t1.csv"
)

SUMMARY_NAME = (
    "semantic_construction_pilot_summary_t1.json"
)

REPORT_NAME = (
    "semantic_construction_pilot_report_t1.txt"
)

MANIFEST_NAME = (
    "semantic_construction_pilot_manifest_t1.json"
)

EXPECTED_SOURCE_ROWS = 100_911
EXPECTED_EMBEDDING_ROWS = 99_173
EXPECTED_EMBEDDING_DIMENSIONS = 384
EXPECTED_PILOT_ROWS = 7_838

CALIBRATION_START = "2021-01-04"
CALIBRATION_END = "2021-08-05"
FIRST_EVALUATION_DATE = "2021-08-06"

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


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso() -> str:
    return utc_now().isoformat()


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")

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


def atomic_csv_write(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(path.name + ".tmp")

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


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]

        return value

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)

        if root_first == root_second:
            return

        if self.rank[root_first] < self.rank[root_second]:
            self.parent[root_first] = root_second

        elif self.rank[root_first] > self.rank[root_second]:
            self.parent[root_second] = root_first

        else:
            self.parent[root_second] = root_first
            self.rank[root_first] += 1

    def components(self) -> list[list[int]]:
        groups: dict[int, list[int]] = {}

        for value in range(len(self.parent)):
            root = self.find(value)
            groups.setdefault(root, []).append(value)

        return sorted(
            groups.values(),
            key=lambda members: min(members),
        )


def connected_components(
    matrix: np.ndarray,
    threshold: float,
) -> list[list[int]]:
    row_count = len(matrix)

    if row_count == 0:
        return []

    if row_count == 1:
        return [[0]]

    similarities = matrix @ matrix.T
    union_find = UnionFind(row_count)

    for first in range(row_count):
        matches = np.flatnonzero(
            similarities[first, first + 1 :] >= threshold
        )

        for relative_second in matches:
            second = first + 1 + int(relative_second)
            union_find.union(first, second)

    return union_find.components()


def choose_representative(
    component: list[int],
    matrix: np.ndarray,
    unit_ids: list[str],
) -> int:
    if len(component) == 1:
        return component[0]

    component_matrix = matrix[component]
    centroid = component_matrix.mean(axis=0)

    norm = float(np.linalg.norm(centroid))

    if norm <= 0 or not math.isfinite(norm):
        raise RuntimeError(
            "No fue posible normalizar el centroide de un componente."
        )

    centroid = centroid / norm
    similarities = component_matrix @ centroid
    maximum = float(similarities.max())

    candidates = [
        component[index]
        for index, value in enumerate(similarities)
        if math.isclose(
            float(value),
            maximum,
            rel_tol=0.0,
            abs_tol=1e-8,
        )
    ]

    return min(
        candidates,
        key=lambda index: unit_ids[index],
    )


def validate_required_files() -> None:
    required = [
        CONFIG_FILE,
        EMBEDDING_MANIFEST_FILE,
        EMBEDDINGS_FILE,
        EMBEDDING_INDEX_FILE,
        SELECTED_PARAMETERS_FILE,
        PARAMETER_MANIFEST_FILE,
        STABILITY_MANIFEST_FILE,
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
    dict[str, Any],
    pd.DataFrame,
    np.ndarray,
]:
    config = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    embedding_manifest = json.loads(
        EMBEDDING_MANIFEST_FILE.read_text(encoding="utf-8")
    )

    parameter_manifest = json.loads(
        PARAMETER_MANIFEST_FILE.read_text(encoding="utf-8")
    )

    selected_parameters = json.loads(
        SELECTED_PARAMETERS_FILE.read_text(encoding="utf-8")
    )

    stability_manifest = json.loads(
        STABILITY_MANIFEST_FILE.read_text(encoding="utf-8")
    )

    if embedding_manifest["run_status"] != "validated":
        raise RuntimeError(
            "La ejecución de embeddings no está validada."
        )

    if parameter_manifest["status"] != "validated_and_frozen":
        raise RuntimeError(
            "Los parámetros semánticos no están congelados."
        )

    if selected_parameters["status"] != "selected_and_frozen":
        raise RuntimeError(
            "El archivo de parámetros no está congelado."
        )

    if stability_manifest["status"] != "validated_diagnostic":
        raise RuntimeError(
            "La auditoría de estabilidad no está validada."
        )

    expected_embedding_hash = (
        embedding_manifest["outputs"]["embeddings"]["sha256"]
    )

    if sha256_file(EMBEDDINGS_FILE) != expected_embedding_hash:
        raise RuntimeError(
            "Los embeddings no coinciden con su manifiesto."
        )

    expected_index_hash = (
        embedding_manifest["outputs"]["index"]["sha256"]
    )

    if sha256_file(EMBEDDING_INDEX_FILE) != expected_index_hash:
        raise RuntimeError(
            "El índice de embeddings no coincide con su manifiesto."
        )

    expected_parameters_hash = (
        parameter_manifest["outputs"]["selected_parameters"]["sha256"]
    )

    if (
        sha256_file(SELECTED_PARAMETERS_FILE)
        != expected_parameters_hash
    ):
        raise RuntimeError(
            "Los parámetros seleccionados no coinciden con su manifiesto."
        )

    episode_threshold = float(
        selected_parameters["episode"]["similarity_threshold"]
    )

    episode_gap = int(
        selected_parameters["episode"]["maximum_session_gap"]
    )

    motif_threshold = float(
        selected_parameters["motif"]["similarity_threshold"]
    )

    if not math.isclose(episode_threshold, 0.51, abs_tol=1e-12):
        raise RuntimeError(
            f"Umbral de episodio inesperado: {episode_threshold}"
        )

    if episode_gap != 2:
        raise RuntimeError(
            f"Gap de episodio inesperado: {episode_gap}"
        )

    if not math.isclose(motif_threshold, 0.72, abs_tol=1e-12):
        raise RuntimeError(
            f"Umbral de motivo inesperado: {motif_threshold}"
        )

    if config["execution"]["workers"] != WORKERS:
        raise RuntimeError(
            "La configuración no conserva los cuatro workers."
        )

    if (
        config["temporal_evaluation"][
            "first_out_of_sample_reference_date"
        ]
        != FIRST_EVALUATION_DATE
    ):
        raise RuntimeError(
            "La fecha de inicio de evaluación no coincide."
        )

    source_file = ROOT / config["sources"]["semantic_units"]
    input_manifest_file = ROOT / config["sources"]["input_manifest"]

    if not source_file.exists():
        raise FileNotFoundError(source_file)

    if not input_manifest_file.exists():
        raise FileNotFoundError(input_manifest_file)

    input_manifest = json.loads(
        input_manifest_file.read_text(encoding="utf-8")
    )

    expected_source_hash = (
        input_manifest["sources"]["semantic_units"]["snapshot_sha256"]
    )

    if sha256_file(source_file) != expected_source_hash:
        raise RuntimeError(
            "La fuente semántica no coincide con el snapshot congelado."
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

    index = pd.read_csv(
        EMBEDDING_INDEX_FILE,
        usecols=[
            "news_unit_id_t1",
            "embedding_row",
        ],
        low_memory=False,
    )

    if len(source) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            f"Número inesperado de unidades: {len(source)}"
        )

    if len(index) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            f"Número inesperado de filas en el índice: {len(index)}"
        )

    source["news_unit_id_t1"] = (
        source["news_unit_id_t1"]
        .astype("string")
        .str.strip()
    )

    index["news_unit_id_t1"] = (
        index["news_unit_id_t1"]
        .astype("string")
        .str.strip()
    )

    if source["news_unit_id_t1"].duplicated().any():
        raise RuntimeError(
            "La fuente contiene news_unit_id_t1 duplicados."
        )

    if index["news_unit_id_t1"].duplicated().any():
        raise RuntimeError(
            "El índice contiene news_unit_id_t1 duplicados."
        )

    merged = source.merge(
        index,
        on="news_unit_id_t1",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            "La unión entre fuente e índice no conservó todas las filas."
        )

    merged["ticker"] = (
        merged["ticker"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    dates = pd.to_datetime(
        merged["first_available_market_date"],
        errors="coerce",
    )

    if dates.isna().any():
        raise RuntimeError(
            "Existen fechas semánticas inválidas."
        )

    merged["first_available_market_date"] = (
        dates.dt.strftime("%Y-%m-%d")
    )

    merged["first_session_index"] = pd.to_numeric(
        merged["first_session_index"],
        errors="coerce",
    )

    merged["embedding_row"] = pd.to_numeric(
        merged["embedding_row"],
        errors="coerce",
    )

    if merged["first_session_index"].isna().any():
        raise RuntimeError(
            "Existen first_session_index inválidos."
        )

    if merged["embedding_row"].isna().any():
        raise RuntimeError(
            "Existen embedding_row inválidos."
        )

    if merged["first_session_index"].mod(1).ne(0).any():
        raise RuntimeError(
            "first_session_index contiene valores no enteros."
        )

    if merged["embedding_row"].mod(1).ne(0).any():
        raise RuntimeError(
            "embedding_row contiene valores no enteros."
        )

    merged["first_session_index"] = (
        merged["first_session_index"].astype(np.int64)
    )

    merged["embedding_row"] = (
        merged["embedding_row"].astype(np.int64)
    )

    if (
        merged["embedding_row"].min() < 0
        or merged["embedding_row"].max() >= EXPECTED_EMBEDDING_ROWS
    ):
        raise RuntimeError(
            "Existen embedding_row fuera del rango esperado."
        )

    boolean_expectations = {
        "description_used": False,
        "legacy_semantic_labels_used": False,
        "financial_targets_used": False,
        "within_development_cutoff_v4": True,
    }

    for column, expected in boolean_expectations.items():
        normalized = (
            merged[column]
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
            raise RuntimeError(
                f"Valores booleanos inválidos en {column}."
            )

        if converted.ne(expected).any():
            raise RuntimeError(
                f"La fuente no cumple {column}={expected}."
            )

    pilot = merged[
        (
            merged["first_available_market_date"]
            >= CALIBRATION_START
        )
        & (
            merged["first_available_market_date"]
            <= CALIBRATION_END
        )
    ].copy()

    if len(pilot) != EXPECTED_PILOT_ROWS:
        raise RuntimeError(
            "Número inesperado de unidades en el piloto. "
            f"Esperado={EXPECTED_PILOT_ROWS}; encontrado={len(pilot)}"
        )

    observed_tickers = sorted(
        pilot["ticker"].unique().tolist()
    )

    if observed_tickers != sorted(EXPECTED_TICKERS):
        raise RuntimeError(
            f"Universo de tickers inesperado: {observed_tickers}"
        )

    pilot.sort_values(
        [
            "ticker",
            "first_session_index",
            "news_unit_id_t1",
        ],
        inplace=True,
    )

    pilot.reset_index(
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
            f"Forma inesperada de embeddings: {embeddings.shape}"
        )

    if embeddings.dtype != np.float32:
        raise RuntimeError(
            "Los embeddings no utilizan float32."
        )

    return (
        config,
        embedding_manifest,
        selected_parameters,
        pilot,
        embeddings,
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
    ticker_frame = ticker_frame.copy()

    ticker_frame.sort_values(
        [
            "first_session_index",
            "news_unit_id_t1",
        ],
        inplace=True,
    )

    ticker_frame.reset_index(
        drop=True,
        inplace=True,
    )

    row_by_unit_id = {
        str(row["news_unit_id_t1"]): row
        for _, row in ticker_frame.iterrows()
    }

    episodes: dict[str, dict[str, Any]] = {}
    motifs: dict[str, dict[str, Any]] = {}

    active_episode_ids: set[str] = set()

    prior_episode_ids: list[str] = []
    prior_episode_representative_rows: list[int] = []
    prior_episode_motif_ids: list[str] = []

    unit_episode_assignments: dict[str, str] = {}

    episode_counter = 0
    motif_counter = 0

    grouped_sessions = ticker_frame.groupby(
        "first_session_index",
        sort=True,
    )

    for session_index, session_frame in grouped_sessions:
        session_index = int(session_index)

        session_frame = (
            session_frame
            .sort_values("news_unit_id_t1")
            .reset_index(drop=True)
        )

        active_episode_ids = {
            episode_id
            for episode_id in active_episode_ids
            if (
                session_index
                - int(episodes[episode_id]["last_session_index"])
                <= episode_gap
            )
        }

        for episode_id in sorted(active_episode_ids):
            recent_members = [
                member
                for member in episodes[episode_id]["recent_members"]
                if (
                    session_index
                    - int(member["session_index"])
                    <= episode_gap
                )
            ]

            episodes[episode_id]["recent_members"] = recent_members

        unit_ids = (
            session_frame["news_unit_id_t1"]
            .astype(str)
            .tolist()
        )

        embedding_rows = (
            session_frame["embedding_row"]
            .to_numpy(dtype=np.int64)
        )

        current_matrix = np.asarray(
            embeddings[embedding_rows],
            dtype=np.float32,
        )

        components = connected_components(
            current_matrix,
            episode_threshold,
        )

        component_assignments: list[
            tuple[list[int], str | None, float]
        ] = []

        active_snapshot = sorted(active_episode_ids)

        for component in components:
            component_matrix = current_matrix[component]
            best_episode_id: str | None = None
            best_similarity = float("-inf")

            for episode_id in active_snapshot:
                recent_rows = np.array(
                    [
                        int(member["embedding_row"])
                        for member in episodes[episode_id]["recent_members"]
                    ],
                    dtype=np.int64,
                )

                if len(recent_rows) == 0:
                    continue

                recent_matrix = np.asarray(
                    embeddings[recent_rows],
                    dtype=np.float32,
                )

                similarity = float(
                    np.max(
                        component_matrix
                        @ recent_matrix.T
                    )
                )

                if similarity > best_similarity + 1e-12:
                    best_similarity = similarity
                    best_episode_id = episode_id

                elif math.isclose(
                    similarity,
                    best_similarity,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    if (
                        best_episode_id is None
                        or episode_id < best_episode_id
                    ):
                        best_episode_id = episode_id

            if best_similarity < episode_threshold:
                best_episode_id = None

            component_assignments.append(
                (
                    component,
                    best_episode_id,
                    best_similarity,
                )
            )

        new_episode_ids: list[str] = []

        for component, assigned_episode_id, best_similarity in (
            component_assignments
        ):
            component_unit_ids = [
                unit_ids[index]
                for index in component
            ]

            component_embedding_rows = [
                int(embedding_rows[index])
                for index in component
            ]

            if assigned_episode_id is None:
                episode_counter += 1

                episode_id = (
                    f"{ticker}-E{episode_counter:06d}"
                )

                representative_local_index = (
                    choose_representative(
                        component,
                        current_matrix,
                        unit_ids,
                    )
                )

                representative_unit_id = unit_ids[
                    representative_local_index
                ]

                representative_embedding_row = int(
                    embedding_rows[
                        representative_local_index
                    ]
                )

                first_date = str(
                    session_frame.iloc[
                        component[0]
                    ]["first_available_market_date"]
                )

                episodes[episode_id] = {
                    "ticker": ticker,
                    "episode_id": episode_id,
                    "motif_id": None,
                    "start_session_index": session_index,
                    "end_session_index": session_index,
                    "start_date": first_date,
                    "end_date": first_date,
                    "member_unit_ids": list(component_unit_ids),
                    "member_embedding_rows": list(
                        component_embedding_rows
                    ),
                    "member_session_indices": [
                        session_index
                    ] * len(component),
                    "active_session_indices": {session_index},
                    "initial_component_units": len(component),
                    "joined_update_units": 0,
                    "representative_unit_id": representative_unit_id,
                    "representative_embedding_row": (
                        representative_embedding_row
                    ),
                    "recent_members": [
                        {
                            "session_index": session_index,
                            "embedding_row": row,
                        }
                        for row in component_embedding_rows
                    ],
                    "last_session_index": session_index,
                }

                active_episode_ids.add(episode_id)
                new_episode_ids.append(episode_id)

            else:
                episode_id = assigned_episode_id
                state = episodes[episode_id]

                current_date = str(
                    session_frame.iloc[
                        component[0]
                    ]["first_available_market_date"]
                )

                state["end_session_index"] = session_index
                state["end_date"] = current_date
                state["last_session_index"] = session_index
                state["member_unit_ids"].extend(component_unit_ids)
                state["member_embedding_rows"].extend(
                    component_embedding_rows
                )
                state["member_session_indices"].extend(
                    [session_index] * len(component)
                )
                state["active_session_indices"].add(session_index)
                state["joined_update_units"] += len(component)

                state["recent_members"].extend(
                    [
                        {
                            "session_index": session_index,
                            "embedding_row": row,
                        }
                        for row in component_embedding_rows
                    ]
                )

            for unit_id in component_unit_ids:
                if unit_id in unit_episode_assignments:
                    raise RuntimeError(
                        f"La unidad {unit_id} recibió más de un episodio."
                    )

                unit_episode_assignments[unit_id] = episode_id

        if new_episode_ids:
            new_episode_ids = sorted(new_episode_ids)

            new_representative_rows = np.array(
                [
                    int(
                        episodes[episode_id][
                            "representative_embedding_row"
                        ]
                    )
                    for episode_id in new_episode_ids
                ],
                dtype=np.int64,
            )

            new_matrix = np.asarray(
                embeddings[new_representative_rows],
                dtype=np.float32,
            )

            new_components = connected_components(
                new_matrix,
                motif_threshold,
            )

            motif_assignments: list[
                tuple[list[int], str | None, float]
            ] = []

            if prior_episode_representative_rows:
                prior_rows_array = np.array(
                    prior_episode_representative_rows,
                    dtype=np.int64,
                )

                prior_matrix = np.asarray(
                    embeddings[prior_rows_array],
                    dtype=np.float32,
                )

            else:
                prior_matrix = np.empty(
                    (
                        0,
                        EXPECTED_EMBEDDING_DIMENSIONS,
                    ),
                    dtype=np.float32,
                )

            for component in new_components:
                assigned_motif_id: str | None = None
                best_similarity = float("-inf")

                if len(prior_matrix) > 0:
                    component_matrix = new_matrix[component]
                    similarity_matrix = (
                        component_matrix
                        @ prior_matrix.T
                    )

                    flat_index = int(
                        np.argmax(similarity_matrix)
                    )

                    _, prior_index = np.unravel_index(
                        flat_index,
                        similarity_matrix.shape,
                    )

                    best_similarity = float(
                        similarity_matrix.flat[
                            flat_index
                        ]
                    )

                    if best_similarity >= motif_threshold:
                        assigned_motif_id = (
                            prior_episode_motif_ids[
                                int(prior_index)
                            ]
                        )

                motif_assignments.append(
                    (
                        component,
                        assigned_motif_id,
                        best_similarity,
                    )
                )

            for component, assigned_motif_id, best_similarity in (
                motif_assignments
            ):
                if assigned_motif_id is None:
                    motif_counter += 1
                    motif_id = (
                        f"{ticker}-M{motif_counter:06d}"
                    )

                    motifs[motif_id] = {
                        "ticker": ticker,
                        "motif_id": motif_id,
                        "episode_ids": [],
                        "first_session_index": session_index,
                        "last_session_index": session_index,
                        "first_date": None,
                        "last_date": None,
                    }

                else:
                    motif_id = assigned_motif_id

                for component_index in component:
                    episode_id = new_episode_ids[
                        component_index
                    ]

                    episode_state = episodes[
                        episode_id
                    ]

                    if episode_state["motif_id"] is not None:
                        raise RuntimeError(
                            f"El episodio {episode_id} ya tenía motivo."
                        )

                    episode_state["motif_id"] = motif_id

                    motif_state = motifs[motif_id]
                    motif_state["episode_ids"].append(episode_id)

                    episode_start_date = str(
                        episode_state["start_date"]
                    )

                    if motif_state["first_date"] is None:
                        motif_state["first_date"] = (
                            episode_start_date
                        )

                    motif_state["last_date"] = episode_start_date
                    motif_state["last_session_index"] = session_index

            for episode_id in new_episode_ids:
                prior_episode_ids.append(episode_id)

                prior_episode_representative_rows.append(
                    int(
                        episodes[episode_id][
                            "representative_embedding_row"
                        ]
                    )
                )

                prior_episode_motif_ids.append(
                    str(
                        episodes[episode_id]["motif_id"]
                    )
                )

    if len(unit_episode_assignments) != len(ticker_frame):
        raise RuntimeError(
            f"{ticker}: no todas las unidades recibieron episodio."
        )

    unit_records = []

    for _, row in ticker_frame.iterrows():
        unit_id = str(row["news_unit_id_t1"])
        episode_id = unit_episode_assignments[unit_id]
        motif_id = str(episodes[episode_id]["motif_id"])

        unit_records.append(
            {
                "news_unit_id_t1": unit_id,
                "ticker": ticker,
                "first_available_market_date": str(
                    row["first_available_market_date"]
                ),
                "first_session_index": int(
                    row["first_session_index"]
                ),
                "embedding_row": int(row["embedding_row"]),
                "episode_id": episode_id,
                "motif_id": motif_id,
                "representative_canonical_title": str(
                    row["representative_canonical_title"]
                ),
                "representative_source": (
                    ""
                    if pd.isna(row["representative_source"])
                    else str(row["representative_source"])
                ),
                "articles": int(row["articles"]),
                "sources": int(row["sources"]),
                "maximum_source_quality": (
                    ""
                    if pd.isna(row["maximum_source_quality"])
                    else str(row["maximum_source_quality"])
                ),
            }
        )

    episode_records = []

    for episode_id in sorted(episodes):
        state = episodes[episode_id]
        representative_row = row_by_unit_id[
            state["representative_unit_id"]
        ]

        episode_records.append(
            {
                "ticker": ticker,
                "episode_id": episode_id,
                "motif_id": str(state["motif_id"]),
                "start_date": str(state["start_date"]),
                "end_date": str(state["end_date"]),
                "start_session_index": int(
                    state["start_session_index"]
                ),
                "end_session_index": int(
                    state["end_session_index"]
                ),
                "session_span": int(
                    state["end_session_index"]
                    - state["start_session_index"]
                ),
                "active_market_sessions": int(
                    len(state["active_session_indices"])
                ),
                "member_units": int(
                    len(state["member_unit_ids"])
                ),
                "initial_component_units": int(
                    state["initial_component_units"]
                ),
                "joined_update_units": int(
                    state["joined_update_units"]
                ),
                "representative_unit_id": str(
                    state["representative_unit_id"]
                ),
                "representative_embedding_row": int(
                    state["representative_embedding_row"]
                ),
                "representative_title": str(
                    representative_row[
                        "representative_canonical_title"
                    ]
                ),
            }
        )

    episodes_frame = pd.DataFrame(episode_records)

    motif_records = []

    for motif_id in sorted(motifs):
        state = motifs[motif_id]
        motif_episodes = episodes_frame[
            episodes_frame["motif_id"] == motif_id
        ]

        motif_records.append(
            {
                "ticker": ticker,
                "motif_id": motif_id,
                "first_date": str(
                    motif_episodes["start_date"].min()
                ),
                "last_date": str(
                    motif_episodes["start_date"].max()
                ),
                "first_session_index": int(
                    motif_episodes[
                        "start_session_index"
                    ].min()
                ),
                "last_session_index": int(
                    motif_episodes[
                        "start_session_index"
                    ].max()
                ),
                "episode_count": int(
                    len(motif_episodes)
                ),
                "unique_episode_start_sessions": int(
                    motif_episodes[
                        "start_session_index"
                    ].nunique()
                ),
                "total_member_units": int(
                    motif_episodes["member_units"].sum()
                ),
                "is_recurrent_two_or_more_episodes": bool(
                    len(motif_episodes) >= 2
                ),
                "is_recurrent_two_or_more_sessions": bool(
                    motif_episodes[
                        "start_session_index"
                    ].nunique()
                    >= 2
                ),
            }
        )

    return {
        "units": pd.DataFrame(unit_records),
        "episodes": episodes_frame,
        "motifs": pd.DataFrame(motif_records),
    }


def build_activations(
    episodes: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    grouped = episodes.groupby(
        [
            "ticker",
            "motif_id",
        ],
        sort=True,
    )

    for (ticker, motif_id), group in grouped:
        group = group.sort_values(
            [
                "start_session_index",
                "episode_id",
            ]
        )

        prior_episode_count = 0
        prior_start_sessions: set[int] = set()

        for session_index, session_group in group.groupby(
            "start_session_index",
            sort=True,
        ):
            for _, row in session_group.iterrows():
                records.append(
                    {
                        "ticker": ticker,
                        "reference_date": str(
                            row["start_date"]
                        ),
                        "session_index": int(
                            session_index
                        ),
                        "episode_id": str(
                            row["episode_id"]
                        ),
                        "motif_id": str(motif_id),
                        "prior_episode_count": int(
                            prior_episode_count
                        ),
                        "prior_unique_start_sessions": int(
                            len(prior_start_sessions)
                        ),
                        "is_recurring_motif_activation": bool(
                            prior_episode_count >= 1
                        ),
                        "is_cross_session_recurrence": bool(
                            len(prior_start_sessions) >= 1
                        ),
                    }
                )

            prior_episode_count += int(
                len(session_group)
            )

            prior_start_sessions.add(
                int(session_index)
            )

    return (
        pd.DataFrame(records)
        .sort_values(
            [
                "ticker",
                "session_index",
                "episode_id",
            ]
        )
        .reset_index(drop=True)
    )


def safe_ratio(
    numerator: int | float,
    denominator: int | float,
) -> float | None:
    if denominator == 0:
        return None

    return float(numerator / denominator)


def summarize_scope(
    scope: str,
    units: pd.DataFrame,
    episodes: pd.DataFrame,
    motifs: pd.DataFrame,
    activations: pd.DataFrame,
) -> dict[str, Any]:
    unit_count = int(len(units))
    episode_count = int(len(episodes))
    motif_count = int(len(motifs))

    multiunit_episodes = int(
        episodes["member_units"].gt(1).sum()
    )

    units_in_multiunit_episodes = int(
        episodes.loc[
            episodes["member_units"].gt(1),
            "member_units",
        ].sum()
    )

    recurring_motifs_two_episodes = int(
        motifs["episode_count"].ge(2).sum()
    )

    recurring_motifs_two_sessions = int(
        motifs[
            "unique_episode_start_sessions"
        ].ge(2).sum()
    )

    recurring_activations = int(
        activations[
            "is_recurring_motif_activation"
        ].sum()
    )

    cross_session_activations = int(
        activations[
            "is_cross_session_recurrence"
        ].sum()
    )

    return {
        "scope": scope,
        "units": unit_count,
        "episodes": episode_count,
        "motifs": motif_count,
        "singleton_episodes": int(
            episodes["member_units"].eq(1).sum()
        ),
        "multiunit_episodes": multiunit_episodes,
        "units_in_multiunit_episodes": units_in_multiunit_episodes,
        "episode_consolidation_rate": safe_ratio(
            units_in_multiunit_episodes,
            unit_count,
        ),
        "motif_to_episode_ratio": safe_ratio(
            motif_count,
            episode_count,
        ),
        "recurring_motifs_two_or_more_episodes": (
            recurring_motifs_two_episodes
        ),
        "recurring_motifs_two_or_more_sessions": (
            recurring_motifs_two_sessions
        ),
        "motifs_with_at_least_3_episodes": int(
            motifs["episode_count"].ge(3).sum()
        ),
        "motifs_with_at_least_5_episodes": int(
            motifs["episode_count"].ge(5).sum()
        ),
        "motifs_with_at_least_8_episodes": int(
            motifs["episode_count"].ge(8).sum()
        ),
        "episode_activations": int(
            len(activations)
        ),
        "recurring_episode_activations": recurring_activations,
        "cross_session_recurring_activations": (
            cross_session_activations
        ),
        "recurring_activation_rate": safe_ratio(
            recurring_activations,
            len(activations),
        ),
        "cross_session_recurrence_rate": safe_ratio(
            cross_session_activations,
            len(activations),
        ),
        "maximum_episode_member_units": int(
            episodes["member_units"].max()
        ),
        "maximum_episode_session_span": int(
            episodes["session_span"].max()
        ),
        "maximum_motif_episode_count": int(
            motifs["episode_count"].max()
        ),
    }


def main() -> None:
    started_at = utc_now()

    validate_required_files()

    if FINAL_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe el piloto semántico:\n"
            f"{relative(FINAL_DIRECTORY)}\n"
            "No se sobrescribió."
        )

    if STAGING_DIRECTORY.exists():
        backup_staging = (
            STAGING_DIRECTORY.with_name(
                STAGING_DIRECTORY.name
                + ".backup_"
                + utc_now().strftime("%Y%m%d_%H%M%S")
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
        embedding_manifest,
        selected_parameters,
        pilot,
        embeddings,
    ) = load_and_validate_inputs()

    episode_threshold = float(
        selected_parameters["episode"]["similarity_threshold"]
    )

    episode_gap = int(
        selected_parameters["episode"]["maximum_session_gap"]
    )

    motif_threshold = float(
        selected_parameters["motif"]["similarity_threshold"]
    )

    print(
        "=== PILOTO DE CONSTRUCCIÓN SEMÁNTICA ONLINE T+1 ==="
    )

    print(
        "Ventana:",
        CALIBRATION_START,
        "→",
        CALIBRATION_END,
    )

    print(
        "Unidades:",
        f"{len(pilot):,}",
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
        "Workers:",
        WORKERS,
    )

    print(
        "Procesamiento cronológico:",
        True,
    )

    print(
        "Información futura utilizada:",
        False,
    )

    with threadpool_limits(limits=1):
        results = Parallel(
            n_jobs=WORKERS,
            prefer="threads",
            verbose=10,
        )(
            delayed(process_ticker)(
                ticker,
                pilot[
                    pilot["ticker"] == ticker
                ].copy(),
                embeddings,
                episode_threshold=episode_threshold,
                episode_gap=episode_gap,
                motif_threshold=motif_threshold,
            )
            for ticker in EXPECTED_TICKERS
        )

    units = pd.concat(
        [result["units"] for result in results],
        ignore_index=True,
    )

    episodes = pd.concat(
        [result["episodes"] for result in results],
        ignore_index=True,
    )

    motifs = pd.concat(
        [result["motifs"] for result in results],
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

    units.reset_index(drop=True, inplace=True)
    episodes.reset_index(drop=True, inplace=True)
    motifs.reset_index(drop=True, inplace=True)

    if len(units) != EXPECTED_PILOT_ROWS:
        raise RuntimeError(
            "El resultado no conserva todas las unidades."
        )

    if units["news_unit_id_t1"].nunique() != EXPECTED_PILOT_ROWS:
        raise RuntimeError(
            "Hay unidades duplicadas o perdidas en el resultado."
        )

    if units["episode_id"].eq("").any():
        raise RuntimeError(
            "Existen unidades sin episodio."
        )

    if units["motif_id"].eq("").any():
        raise RuntimeError(
            "Existen unidades sin motivo."
        )

    if episodes["episode_id"].duplicated().any():
        raise RuntimeError(
            "Existen episode_id duplicados."
        )

    if motifs["motif_id"].duplicated().any():
        raise RuntimeError(
            "Existen motif_id duplicados."
        )

    episode_member_validation = (
        units.groupby("episode_id")
        .size()
        .rename("member_units_observed")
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
        episode_member_validation[
            "member_units_observed"
        ]
        .ne(
            episode_member_validation[
                "member_units"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Los conteos de unidades por episodio no coinciden."
        )

    motif_episode_validation = (
        episodes.groupby("motif_id")
        .size()
        .rename("episode_count_observed")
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
        motif_episode_validation[
            "episode_count_observed"
        ]
        .ne(
            motif_episode_validation[
                "episode_count"
            ]
        )
        .any()
    ):
        raise RuntimeError(
            "Los conteos de episodios por motivo no coinciden."
        )

    activations = build_activations(
        episodes
    )

    summary_records = []

    summary_records.append(
        summarize_scope(
            "GLOBAL",
            units,
            episodes,
            motifs,
            activations,
        )
    )

    for ticker in EXPECTED_TICKERS:
        summary_records.append(
            summarize_scope(
                ticker,
                units[
                    units["ticker"] == ticker
                ],
                episodes[
                    episodes["ticker"] == ticker
                ],
                motifs[
                    motifs["ticker"] == ticker
                ],
                activations[
                    activations["ticker"] == ticker
                ],
            )
        )

    summary_by_ticker = pd.DataFrame(
        summary_records
    )

    global_summary = (
        summary_by_ticker[
            summary_by_ticker["scope"] == "GLOBAL"
        ]
        .iloc[0]
        .to_dict()
    )

    summary = {
        "artifact": "semantic_construction_pilot_summary_t1",
        "project_id": "thesis_final_t1",
        "calibration_run_id": CALIBRATION_RUN_ID,
        "status": "validated_diagnostic",
        "created_at_utc": utc_iso(),
        "window": {
            "start": CALIBRATION_START,
            "end": CALIBRATION_END,
            "first_evaluation_reference_date": (
                FIRST_EVALUATION_DATE
            ),
            "pre_evaluation_information_only": True,
        },
        "parameters": {
            "episode_similarity_threshold": episode_threshold,
            "episode_maximum_session_gap": episode_gap,
            "motif_similarity_threshold": motif_threshold,
            "parameters_modified": False,
        },
        "construction_rules": {
            "scope": "within_ticker",
            "chronological": True,
            "episode_linkage": (
                "maximum_pairwise_similarity_to_recent_prior_units"
            ),
            "episode_recent_window_sessions": episode_gap,
            "same_session_units_component_grouping": True,
            "episode_representative": (
                "medoid_like_observed_title_from_initial_component"
            ),
            "episode_representative_frozen_at_creation": True,
            "motif_linkage": (
                "maximum_pairwise_similarity_to_prior_episode_"
                "initial_representatives"
            ),
            "same_session_new_episode_component_grouping": True,
            "prior_evidence_requires_earlier_session": True,
            "retroactive_motif_merges": False,
        },
        "global_summary": {
            key: (
                None
                if pd.isna(value)
                else (
                    value.item()
                    if hasattr(value, "item")
                    else value
                )
            )
            for key, value in global_summary.items()
        },
        "methodological_controls": {
            "financial_data_read": False,
            "financial_targets_used": False,
            "baseline_read": False,
            "baseline_errors_used": False,
            "post_evaluation_information_used": False,
            "legacy_episode_outputs_used": False,
            "blind_sample_used": False,
            "configuration_modified": False,
            "parameters_modified": False,
            "predictive_improvement_evaluated": False,
        },
    }

    units_file = (
        STAGING_DIRECTORY
        / UNIT_ASSIGNMENTS_NAME
    )

    episodes_file = (
        STAGING_DIRECTORY
        / EPISODES_NAME
    )

    motifs_file = (
        STAGING_DIRECTORY
        / MOTIFS_NAME
    )

    activations_file = (
        STAGING_DIRECTORY
        / ACTIVATIONS_NAME
    )

    summary_by_ticker_file = (
        STAGING_DIRECTORY
        / SUMMARY_BY_TICKER_NAME
    )

    summary_file = (
        STAGING_DIRECTORY
        / SUMMARY_NAME
    )

    report_file = (
        STAGING_DIRECTORY
        / REPORT_NAME
    )

    manifest_file = (
        STAGING_DIRECTORY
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
        "PILOTO DE CONSTRUCCIÓN SEMÁNTICA ONLINE T+1",
        "",
        f"Ventana: {CALIBRATION_START} → {CALIBRATION_END}",
        f"Unidades: {len(units):,}",
        f"Episodios: {len(episodes):,}",
        f"Motivos: {len(motifs):,}",
        "",
        "PARÁMETROS",
        f"Umbral de episodio: {episode_threshold:.2f}",
        f"Gap máximo de episodio: {episode_gap}",
        f"Umbral de motivo: {motif_threshold:.2f}",
        "",
        "COBERTURA GLOBAL",
        (
            "Unidades en episodios multiunidad: "
            f"{global_summary['units_in_multiunit_episodes']}"
        ),
        (
            "Tasa de consolidación de unidades: "
            f"{global_summary['episode_consolidation_rate']}"
        ),
        (
            "Motivos con al menos 2 episodios: "
            f"{global_summary['recurring_motifs_two_or_more_episodes']}"
        ),
        (
            "Motivos con episodios en al menos 2 sesiones: "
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
            "Activaciones de motivos recurrentes: "
            f"{global_summary['recurring_episode_activations']}"
        ),
        (
            "Tasa de activación recurrente: "
            f"{global_summary['recurring_activation_rate']}"
        ),
        "",
        "CONTROLES",
        "Procesamiento cronológico: True",
        "Información futura utilizada: False",
        "Datos financieros utilizados: False",
        "Baseline utilizado: False",
        "Outputs legacy utilizados: False",
        "Configuración modificada: False",
        "Parámetros modificados: False",
        "Mejora predictiva evaluada: False",
        "",
        "Estado: DIAGNÓSTICO VALIDADO",
    ]

    report_file.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    final_units = (
        FINAL_DIRECTORY
        / UNIT_ASSIGNMENTS_NAME
    )

    final_episodes = (
        FINAL_DIRECTORY
        / EPISODES_NAME
    )

    final_motifs = (
        FINAL_DIRECTORY
        / MOTIFS_NAME
    )

    final_activations = (
        FINAL_DIRECTORY
        / ACTIVATIONS_NAME
    )

    final_summary_by_ticker = (
        FINAL_DIRECTORY
        / SUMMARY_BY_TICKER_NAME
    )

    final_summary = (
        FINAL_DIRECTORY
        / SUMMARY_NAME
    )

    final_report = (
        FINAL_DIRECTORY
        / REPORT_NAME
    )

    final_manifest = (
        FINAL_DIRECTORY
        / MANIFEST_NAME
    )

    manifest = {
        "artifact": "semantic_construction_pilot_manifest_t1",
        "project_id": "thesis_final_t1",
        "calibration_run_id": CALIBRATION_RUN_ID,
        "status": "validated_diagnostic",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": utc_iso(),
        "sources": {
            "semantic_units": {
                "path": config["sources"]["semantic_units"],
                "rows_used": int(len(pilot)),
            },
            "embedding_manifest": {
                "path": relative(EMBEDDING_MANIFEST_FILE),
                "sha256": sha256_file(EMBEDDING_MANIFEST_FILE),
            },
            "embeddings": {
                "path": relative(EMBEDDINGS_FILE),
                "sha256": sha256_file(EMBEDDINGS_FILE),
            },
            "embedding_index": {
                "path": relative(EMBEDDING_INDEX_FILE),
                "sha256": sha256_file(EMBEDDING_INDEX_FILE),
            },
            "selected_parameters": {
                "path": relative(SELECTED_PARAMETERS_FILE),
                "sha256": sha256_file(SELECTED_PARAMETERS_FILE),
            },
            "parameter_manifest": {
                "path": relative(PARAMETER_MANIFEST_FILE),
                "sha256": sha256_file(PARAMETER_MANIFEST_FILE),
            },
            "stability_manifest": {
                "path": relative(STABILITY_MANIFEST_FILE),
                "sha256": sha256_file(STABILITY_MANIFEST_FILE),
            },
        },
        "implementation": {
            "script": relative(
                Path(__file__).resolve()
            ),
            "script_sha256": sha256_file(
                Path(__file__).resolve()
            ),
            "workers": WORKERS,
            "parallel_scope": "ticker",
            "chronological": True,
        },
        "summary": summary,
        "outputs": {
            "unit_assignments": {
                "path": relative(final_units),
                "sha256": sha256_file(units_file),
            },
            "episodes": {
                "path": relative(final_episodes),
                "sha256": sha256_file(episodes_file),
            },
            "motifs": {
                "path": relative(final_motifs),
                "sha256": sha256_file(motifs_file),
            },
            "activations": {
                "path": relative(final_activations),
                "sha256": sha256_file(activations_file),
            },
            "summary_by_ticker": {
                "path": relative(final_summary_by_ticker),
                "sha256": sha256_file(summary_by_ticker_file),
            },
            "summary": {
                "path": relative(final_summary),
                "sha256": sha256_file(summary_file),
            },
            "report": {
                "path": relative(final_report),
                "sha256": sha256_file(report_file),
            },
        },
        "methodological_controls": (
            summary["methodological_controls"]
        ),
    }

    atomic_json_write(
        manifest_file,
        manifest,
    )

    STAGING_DIRECTORY.rename(
        FINAL_DIRECTORY
    )

    print("")
    print(
        "=== PILOTO SEMÁNTICO ONLINE T+1 VALIDADO ==="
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
            "recurring_episode_activations"
        ],
    )

    print(
        "Tasa de activación recurrente:",
        global_summary[
            "recurring_activation_rate"
        ],
    )

    print(
        "Configuración modificada:",
        False,
    )

    print(
        "Parámetros modificados:",
        False,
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
        "Información posterior utilizada:",
        False,
    )

    print(
        "Manifiesto:",
        relative(final_manifest),
    )

    print(
        "SHA-256 del manifiesto:",
        sha256_file(final_manifest),
    )

    print("")
    print(
        "OK: cobertura y fragmentación semántica "
        "medidas antes de la construcción completa."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)
        print(
            "ERROR CONTROLADO EN EL PILOTO "
            "DE CONSTRUCCIÓN SEMÁNTICA"
        )
        print("!" * 72)
        print(
            type(exception).__name__ + ":",
            exception,
        )
        print("")
        traceback.print_exc()
        print("")
        print(
            "No se modificaron la configuración "
            "ni los parámetros congelados."
        )
        print(
            "No se utilizaron datos financieros "
            "ni el baseline."
        )
        sys.exit(1)
