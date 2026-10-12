#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import traceback
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr
from scipy.stats import binomtest

SCRIPT_VERSION = "1.0.0"
PROJECT_ID = "thesis_final_t1"
SOURCE_RUN_ID = "run_20260728_021603"
FIRST_OOS_DATE = pd.Timestamp("2021-08-06")
EXPECTED_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "AVGO", "TSLA", "AMD", "NFLX",
]
EXPECTED_FINANCIAL_ROWS = 13_840
EXPECTED_OCCURRENCE_ROWS = 37_271
EXPECTED_BASELINE_KEYS = 12_350
EXPECTED_EVALUABLE_KEYS = 12_340

HIGH_CONSISTENCY_VALUES = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
MEDIUM_CONSISTENCY_VALUES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
HIGH_SUPPORT_VALUES = [6, 8, 10, 12]
MEDIUM_SUPPORT_VALUES = [4, 5, 6, 8]
LOW_SUPPORT_VALUES = [2, 3, 4, 5]
MOVEMENT_QUANTILES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CONFIDENCE_LEVELS = ["high", "medium", "low", "very_low"]
WINDOWS: dict[str, tuple[int, ...]] = {
    "L1": (0,),
    "L23": (1,),
    "L45": (2,),
    "L1_L23": (0, 1),
    "L1_L45": (0, 2),
    "L23_L45": (1, 2),
    "L1_L23_L45": (0, 1, 2),
}
DAILY_METHODS = ["DAILY_MAJORITY", "DAILY_WEIGHTED"]
RETRAINING_REGIMES = {"R20": 20, "R5": 5, "R1": 1}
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
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.05,
    "random_state": 42,
    "n_jobs": 1,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "verbosity": 0,
}
MIN_INITIAL_TRAIN_ROWS = 100
DEFAULT_BATCH_SIZE = 128
DEFAULT_BOOTSTRAP_REPLICATIONS = 1000
BOOTSTRAP_BLOCK_SIZE = 20
RANDOM_SEED = 42


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: dict[str, Any], length: int = 16) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame, compression: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if compression is None and path.name.endswith(".gz"):
        compression = "gzip"
    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression=compression,
    )
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_boolean(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    converted = normalized.map({"true": True, "1": True, "false": False, "0": False})
    if converted.isna().any():
        invalid = normalized[converted.isna()].drop_duplicates().head(10).tolist()
        raise RuntimeError(f"Valores booleanos inválidos: {invalid}")
    return converted.astype(bool)


def safe_divide(numerator: np.ndarray | float, denominator: np.ndarray | float) -> np.ndarray | float:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(np.asarray(numerator, dtype=float), dtype=float),
        where=np.asarray(denominator) != 0,
    )


@dataclass(frozen=True)
class Paths:
    root: Path
    financial: Path
    semantic_source: Path
    occurrences: Path
    frozen_baseline_predictions: Path
    source_manifest: Path
    output_root: Path
    run_dir: Path
    preflight_dir: Path
    registry_dir: Path
    aggregate_dir: Path
    grid_dir: Path
    ranking_dir: Path
    frozen_dir: Path
    features_dir: Path
    models_dir: Path
    comparisons_dir: Path
    reports_dir: Path


def resolve_paths(root: Path, run_id: str) -> Paths:
    source_run = root / "artifacts/scientific/results/runs" / SOURCE_RUN_ID
    output_root = root / "artifacts/scientific/results/exhaustive_formula_search"
    run_dir = output_root / run_id
    return Paths(
        root=root,
        financial=root / "data/scientific/inputs/source_snapshot_t1_v1/financial_features_daily_target_t1.csv",
        semantic_source=root / "data/scientific/inputs/source_snapshot_t1_v1/semantic_units_t1.csv.gz",
        occurrences=source_run / "04_semantic_features/semantic_motif_occurrences_with_outcomes_t1.csv.gz",
        frozen_baseline_predictions=root / "data/scientific/inputs/source_snapshot_t1_v1/baseline_walk_forward_predictions_t1.csv",
        source_manifest=root / "data/scientific/inputs/source_snapshot_t1_v1/input_sources_manifest_t1.json",
        output_root=output_root,
        run_dir=run_dir,
        preflight_dir=run_dir / "00_preflight",
        registry_dir=run_dir / "01_online_registry",
        aggregate_dir=run_dir / "02_cell_aggregates",
        grid_dir=run_dir / "03_exhaustive_grid",
        ranking_dir=run_dir / "04_rankings",
        frozen_dir=run_dir / "05_frozen_formulas",
        features_dir=run_dir / "06_winner_features",
        models_dir=run_dir / "07_models",
        comparisons_dir=run_dir / "08_comparisons",
        reports_dir=run_dir / "09_reports",
    )


def stage_done(paths: Paths, stage: str) -> Path:
    return paths.run_dir / f".{stage}.done.json"


def mark_stage(paths: Paths, stage: str, payload: dict[str, Any]) -> None:
    atomic_json(stage_done(paths, stage), {"stage": stage, "completed_at_utc": utc_now(), **payload})


def is_stage_done(paths: Paths, stage: str) -> bool:
    return stage_done(paths, stage).exists()


def load_financial(paths: Paths) -> pd.DataFrame:
    frame = pd.read_csv(paths.financial, low_memory=False)
    required = {
        "ticker", "date", "return_1d", "log_return_1d", "volatility_20d",
        "ma_5", "ma_20", "ma_50", "volume", "target_return_1d",
        "target_direction_1d",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Faltan columnas financieras: {missing}")
    frame["ticker"] = frame["ticker"].astype("string").str.upper().str.strip()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame.sort_values(["ticker", "date"], inplace=True)
    frame.reset_index(drop=True, inplace=True)
    frame["session_index"] = frame.groupby("ticker", sort=False).cumcount().astype(np.int32)
    frame["day_id"] = np.arange(len(frame), dtype=np.int32)
    frame["target_return_1d"] = pd.to_numeric(frame["target_return_1d"], errors="coerce")
    frame["target_direction_1d"] = pd.to_numeric(frame["target_direction_1d"], errors="coerce").astype("Int64")
    return frame


def load_occurrences(paths: Paths, financial: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(paths.occurrences, low_memory=False)
    required = {
        "ticker", "reference_date", "session_index", "motif_id",
        "target_session_index", "semantic_recurrence_at_activation",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Faltan columnas de ocurrencias: {missing}")
    frame["ticker"] = frame["ticker"].astype("string").str.upper().str.strip()
    frame["reference_date"] = pd.to_datetime(frame["reference_date"], errors="raise").dt.normalize()
    frame["session_index"] = pd.to_numeric(frame["session_index"], errors="raise").astype(np.int32)
    frame["target_session_index"] = pd.to_numeric(frame["target_session_index"], errors="coerce").astype("Int64")
    frame["semantic_recurrence_at_activation"] = normalize_boolean(frame["semantic_recurrence_at_activation"])
    truth = financial[[
        "ticker", "date", "day_id", "session_index", "target_return_1d", "target_direction_1d"
    ]].rename(columns={"date": "reference_date", "session_index": "financial_session_index"})
    drop = [c for c in ["target_return_1d", "target_direction_1d", "target_known", "day_id"] if c in frame.columns]
    if drop:
        frame.drop(columns=drop, inplace=True)
    frame = frame.merge(
        truth,
        on=["ticker", "reference_date"],
        how="left",
        validate="many_to_one",
    )
    if frame["day_id"].isna().any():
        raise RuntimeError("Existen ocurrencias sin correspondencia empresa-fecha financiera.")
    mismatch = frame["session_index"].astype(int) != frame["financial_session_index"].astype(int)
    if mismatch.any():
        sample = frame.loc[mismatch, ["ticker", "reference_date", "session_index", "financial_session_index"]].head()
        raise RuntimeError(f"session_index no coincide con el calendario financiero:\n{sample}")
    frame.drop(columns=["financial_session_index"], inplace=True)
    frame.sort_values(["ticker", "session_index", "motif_id"], inplace=True)
    frame.reset_index(drop=True, inplace=True)
    return frame


def preflight(paths: Paths, resume: bool) -> None:
    stage = "preflight"
    if resume and is_stage_done(paths, stage):
        print("[preflight] ya validado; se reutiliza.")
        return
    paths.preflight_dir.mkdir(parents=True, exist_ok=True)
    required_files = [
        paths.financial,
        paths.semantic_source,
        paths.occurrences,
        paths.frozen_baseline_predictions,
        paths.source_manifest,
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError("Faltan archivos:\n" + "\n".join(missing))
    financial = load_financial(paths)
    occurrences = load_occurrences(paths, financial)
    source = pd.read_csv(paths.semantic_source, low_memory=False)
    baseline = pd.read_csv(paths.frozen_baseline_predictions, low_memory=False)
    if len(financial) != EXPECTED_FINANCIAL_ROWS:
        raise RuntimeError(f"Filas financieras inesperadas: {len(financial)}")
    if len(occurrences) != EXPECTED_OCCURRENCE_ROWS:
        raise RuntimeError(f"Filas de ocurrencias inesperadas: {len(occurrences)}")
    if len(baseline) != EXPECTED_BASELINE_KEYS:
        raise RuntimeError(f"Filas baseline inesperadas: {len(baseline)}")
    tickers = sorted(financial["ticker"].unique().tolist())
    if tickers != sorted(EXPECTED_TICKERS):
        raise RuntimeError(f"Tickers inesperados: {tickers}")
    if financial[["ticker", "date"]].duplicated().any():
        raise RuntimeError("Existen duplicados empresa-fecha en datos financieros.")
    if occurrences[["ticker", "reference_date", "motif_id"]].duplicated().any():
        raise RuntimeError("Existen duplicados empresa-fecha-motivo en ocurrencias.")
    source_checks = {}
    for column, expected in [
        ("description_used", False),
        ("legacy_semantic_labels_used", False),
        ("financial_targets_used", False),
        ("within_development_cutoff_v4", True),
    ]:
        if column not in source.columns:
            raise RuntimeError(f"Falta columna de control semántico: {column}")
        values = normalize_boolean(source[column])
        violations = int((values != expected).sum())
        source_checks[column] = {"expected": expected, "violations": violations}
        if violations:
            raise RuntimeError(f"Control semántico incumplido: {column} tiene {violations} violaciones.")
    if "semantic_source_column" not in source.columns:
        raise RuntimeError("Falta semantic_source_column.")
    source_values = sorted(source["semantic_source_column"].astype("string").dropna().unique().tolist())
    if source_values != ["representative_canonical_title"]:
        raise RuntimeError(f"Fuente semántica inesperada: {source_values}")
    report = {
        "artifact": "exhaustive_formula_search_preflight_t1",
        "script_version": SCRIPT_VERSION,
        "created_at_utc": utc_now(),
        "financial_rows": int(len(financial)),
        "occurrence_rows": int(len(occurrences)),
        "semantic_source_rows": int(len(source)),
        "baseline_key_rows": int(len(baseline)),
        "tickers": tickers,
        "financial_start": financial["date"].min().strftime("%Y-%m-%d"),
        "financial_end": financial["date"].max().strftime("%Y-%m-%d"),
        "source_controls": source_checks,
        "input_hashes": {str(path.relative_to(paths.root)): sha256_file(path) for path in required_files},
    }
    atomic_json(paths.preflight_dir / "preflight_manifest_t1.json", report)
    mark_stage(paths, stage, {"manifest": str((paths.preflight_dir / "preflight_manifest_t1.json").relative_to(paths.root))})
    print("[preflight] OK")


def state_from_counts(up: int, down: int) -> tuple[int, float, int]:
    support = up + down
    if support == 0:
        return 0, 0.0, 0
    if up > down:
        direction = 1
    elif down > up:
        direction = -1
    else:
        direction = 0
    consistency = max(up, down) / support
    return support, float(consistency), direction


def build_online_registry(paths: Paths, resume: bool) -> None:
    stage = "registry"
    registry_file = paths.registry_dir / "expanded_online_pattern_registry_t1.csv.gz"
    day_table_file = paths.registry_dir / "day_table_t1.csv.gz"
    if resume and is_stage_done(paths, stage) and registry_file.exists() and day_table_file.exists():
        print("[registry] ya construido; se reutiliza.")
        return
    paths.registry_dir.mkdir(parents=True, exist_ok=True)
    financial = load_financial(paths)
    occurrences = load_occurrences(paths, financial)
    day_table = financial[["day_id", "ticker", "date", "session_index", "target_direction_1d", "target_return_1d"]].copy()
    day_table["is_oos"] = day_table["date"].ge(FIRST_OOS_DATE)
    atomic_csv(day_table_file, day_table)

    movement_labels = [f"q{int(q * 100):02d}" for q in MOVEMENT_QUANTILES]
    records: list[dict[str, Any]] = []
    print("[registry] reconstruyendo estados online y ventanas L1/L23/L45...")
    for ticker in EXPECTED_TICKERS:
        tfin = financial[financial["ticker"] == ticker].sort_values("session_index").reset_index(drop=True)
        tocc = occurrences[occurrences["ticker"] == ticker].copy()
        current_by_session = {int(s): g.copy() for s, g in tocc.groupby("session_index", sort=True)}
        due_rows = tocc[tocc["target_session_index"].notna()].copy()
        due_by_session = {int(s): g.copy() for s, g in due_rows.groupby("target_session_index", sort=True)}
        semantic_history: dict[str, dict[str, int]] = defaultdict(lambda: {"up": 0, "down": 0})
        movement_history: list[dict[str, dict[str, int]]] = [
            defaultdict(lambda: {"up": 0, "down": 0}) for _ in MOVEMENT_QUANTILES
        ]
        absolute_return_history: list[float] = []
        activation_buffer: deque[tuple[int, list[str], pd.Timestamp]] = deque()
        for row in tfin.itertuples(index=False):
            session = int(row.session_index)
            due = due_by_session.get(session)
            # Al inicio de la sesión s ya se conoce el retorno t+1 de la sesión s-1.
            # El umbral de magnitud se calcula con retornos anteriores y excluye el retorno actual.
            realized_return = None
            realized_direction = None
            if session > 0:
                previous = tfin.iloc[session - 1]
                if pd.notna(previous["target_return_1d"]) and pd.notna(previous["target_direction_1d"]):
                    realized_return = float(previous["target_return_1d"])
                    realized_direction = int(previous["target_direction_1d"])
            if absolute_return_history:
                thresholds = np.quantile(
                    np.asarray(absolute_return_history, dtype=np.float64),
                    MOVEMENT_QUANTILES,
                    method="linear",
                )
            else:
                thresholds = np.full(len(MOVEMENT_QUANTILES), np.nan)
            if due is not None and not due.empty:
                if realized_return is None or realized_direction is None:
                    raise RuntimeError(f"Hay outcomes semánticos sin retorno financiero conocido en {ticker} sesión {session}.")
                due_returns = pd.to_numeric(due["target_return_1d"], errors="coerce").dropna().unique()
                due_directions = pd.to_numeric(due["target_direction_1d"], errors="coerce").dropna().astype(int).unique()
                if len(due_returns) != 1 or len(due_directions) != 1:
                    raise RuntimeError(f"Outcome inconsistente por ticker/sesión en {ticker} sesión {session}.")
                if not np.isclose(float(due_returns[0]), realized_return, equal_nan=False) or int(due_directions[0]) != realized_direction:
                    raise RuntimeError(f"Outcome semántico y financiero no coinciden en {ticker} sesión {session}.")
                magnitude = abs(realized_return)
                for evidence in due.itertuples(index=False):
                    motif = str(evidence.motif_id)
                    if realized_direction == 1:
                        semantic_history[motif]["up"] += 1
                    else:
                        semantic_history[motif]["down"] += 1
                    for q_idx, threshold in enumerate(thresholds):
                        if np.isfinite(threshold) and magnitude >= float(threshold):
                            if realized_direction == 1:
                                movement_history[q_idx][motif]["up"] += 1
                            else:
                                movement_history[q_idx][motif]["down"] += 1
            # La distribución de movimiento usa todos los retornos del ticker, no solo días con noticias.
            if realized_return is not None:
                absolute_return_history.append(abs(realized_return))
            current = current_by_session.get(session)
            if current is not None and not current.empty:
                motifs = current["motif_id"].astype("string").tolist()
                activation_buffer.append((session, motifs, pd.Timestamp(row.date)))
            while activation_buffer and activation_buffer[0][0] < session - 4:
                activation_buffer.popleft()
            target = int(row.target_direction_1d) if pd.notna(row.target_direction_1d) else -1
            for activation_session, motifs, activation_date in activation_buffer:
                gap = session - activation_session
                if gap == 0:
                    band = 0
                elif gap in (1, 2):
                    band = 1
                elif gap in (3, 4):
                    band = 2
                else:
                    continue
                for motif in motifs:
                    sem = semantic_history[motif]
                    sem_support, sem_consistency, sem_direction = state_from_counts(sem["up"], sem["down"])
                    record: dict[str, Any] = {
                        "day_id": int(row.day_id),
                        "ticker": ticker,
                        "prediction_date": pd.Timestamp(row.date),
                        "prediction_session_index": session,
                        "activation_date": activation_date,
                        "activation_session_index": activation_session,
                        "window_band": band,
                        "motif_id": motif,
                        "target_direction_1d": target,
                        "semantic_support": sem_support,
                        "semantic_consistency": sem_consistency,
                        "semantic_direction": sem_direction,
                    }
                    for q_idx, label in enumerate(movement_labels):
                        mov = movement_history[q_idx][motif]
                        support, consistency, direction = state_from_counts(mov["up"], mov["down"])
                        record[f"movement_{label}_support"] = support
                        record[f"movement_{label}_consistency"] = consistency
                        record[f"movement_{label}_direction"] = direction
                    records.append(record)
        print(f"  {ticker}: {len(tocc):,} ocurrencias; registro acumulado {len(records):,}")
    registry = pd.DataFrame.from_records(records)
    registry.sort_values(["day_id", "window_band", "motif_id"], inplace=True)
    registry.reset_index(drop=True, inplace=True)
    atomic_csv(registry_file, registry)
    manifest = {
        "artifact": "expanded_online_pattern_registry_t1",
        "created_at_utc": utc_now(),
        "rows": int(len(registry)),
        "unique_days": int(registry["day_id"].nunique()),
        "unique_motifs": int(registry["motif_id"].nunique()),
        "movement_quantiles": MOVEMENT_QUANTILES,
        "windows": WINDOWS,
        "future_information_used": False,
        "movement_threshold_rule": "rolling ticker quantile computed from prior known absolute t+1 returns; current return excluded",
        "sha256": sha256_file(registry_file),
    }
    atomic_json(paths.registry_dir / "online_registry_manifest_t1.json", manifest)
    mark_stage(paths, stage, {"rows": int(len(registry)), "sha256": manifest["sha256"]})
    print(f"[registry] OK: {len(registry):,} filas")


SUPPORT_CUTS = np.array(sorted(set(HIGH_SUPPORT_VALUES + MEDIUM_SUPPORT_VALUES + LOW_SUPPORT_VALUES)), dtype=np.int16)
CONSISTENCY_CUTS = np.array(sorted(set(HIGH_CONSISTENCY_VALUES + MEDIUM_CONSISTENCY_VALUES)), dtype=np.float32)
SUPPORT_REPRESENTATIVES = np.concatenate(([0], SUPPORT_CUTS)).astype(np.int16)
CONSISTENCY_REPRESENTATIVES = np.concatenate(([0.0], CONSISTENCY_CUTS)).astype(np.float32)
N_SUPPORT_BINS = len(SUPPORT_REPRESENTATIVES)
N_CONSISTENCY_BINS = len(CONSISTENCY_REPRESENTATIVES)
N_CELLS = N_SUPPORT_BINS * N_CONSISTENCY_BINS * 2


def cell_components() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    supports = np.zeros(N_CELLS, dtype=np.int16)
    consistencies = np.zeros(N_CELLS, dtype=np.float32)
    directions = np.zeros(N_CELLS, dtype=np.int8)
    for s_idx, support in enumerate(SUPPORT_REPRESENTATIVES):
        for c_idx, consistency in enumerate(CONSISTENCY_REPRESENTATIVES):
            for d_idx, direction in enumerate((-1, 1)):
                cell = ((s_idx * N_CONSISTENCY_BINS) + c_idx) * 2 + d_idx
                supports[cell] = support
                consistencies[cell] = consistency
                directions[cell] = direction
    return supports, consistencies, directions


def route_variants() -> list[tuple[str, str, float | None]]:
    variants = [("SEMANTIC", "semantic", None)]
    variants.extend(("MOVEMENT", f"movement_q{int(q * 100):02d}", q) for q in MOVEMENT_QUANTILES)
    return variants


def build_sparse_aggregate(
    day_ids: np.ndarray,
    bands: np.ndarray,
    support: np.ndarray,
    consistency: np.ndarray,
    direction: np.ndarray,
    target: np.ndarray,
    oos_day_mask: np.ndarray,
    n_days: int,
) -> dict[str, Any]:
    directional = np.isin(direction, [-1, 1])
    support_bin = np.searchsorted(SUPPORT_CUTS, support, side="right")
    consistency_bin = np.searchsorted(CONSISTENCY_CUTS, consistency, side="right")
    direction_bin = (direction > 0).astype(np.int8)
    cells = ((support_bin * N_CONSISTENCY_BINS) + consistency_bin) * 2 + direction_bin
    matrices: dict[str, list[sparse.csr_matrix]] = {k: [] for k in ["count", "vote", "weighted", "support_sum", "consistency_sum"]}
    for band in range(3):
        mask = directional & (bands == band)
        rows = day_ids[mask]
        cols = cells[mask]
        shape = (n_days, N_CELLS)
        matrices["count"].append(sparse.coo_matrix((np.ones(mask.sum(), dtype=np.float32), (rows, cols)), shape=shape).tocsr())
        matrices["vote"].append(sparse.coo_matrix((direction[mask].astype(np.float32), (rows, cols)), shape=shape).tocsr())
        matrices["weighted"].append(sparse.coo_matrix(((direction[mask] * consistency[mask]).astype(np.float32), (rows, cols)), shape=shape).tocsr())
        matrices["support_sum"].append(sparse.coo_matrix((support[mask].astype(np.float32), (rows, cols)), shape=shape).tocsr())
        matrices["consistency_sum"].append(sparse.coo_matrix((consistency[mask].astype(np.float32), (rows, cols)), shape=shape).tocsr())
    activation_mask = directional & (bands == 0) & oos_day_mask[day_ids] & np.isin(target, [0, 1])
    activation_cells = cells[activation_mask]
    activation_target = target[activation_mask]
    activation_direction = direction[activation_mask]
    tp = np.bincount(activation_cells[(activation_direction == 1) & (activation_target == 1)], minlength=N_CELLS).astype(np.int64)
    fp = np.bincount(activation_cells[(activation_direction == 1) & (activation_target == 0)], minlength=N_CELLS).astype(np.int64)
    fn = np.bincount(activation_cells[(activation_direction == -1) & (activation_target == 1)], minlength=N_CELLS).astype(np.int64)
    tn = np.bincount(activation_cells[(activation_direction == -1) & (activation_target == 0)], minlength=N_CELLS).astype(np.int64)
    return {"matrices": matrices, "activation": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def save_aggregate(paths: Paths, variant: str, aggregate: dict[str, Any], metadata: dict[str, Any]) -> None:
    variant_dir = paths.aggregate_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    for metric, band_matrices in aggregate["matrices"].items():
        for band, matrix in enumerate(band_matrices):
            sparse.save_npz(variant_dir / f"{metric}_band{band}.npz", matrix, compressed=True)
    np.savez_compressed(variant_dir / "activation_confusion_by_cell.npz", **aggregate["activation"])
    atomic_json(variant_dir / "aggregate_manifest.json", metadata)


def load_aggregate(paths: Paths, variant: str) -> dict[str, Any]:
    variant_dir = paths.aggregate_dir / variant
    matrices: dict[str, list[sparse.csr_matrix]] = {}
    for metric in ["count", "vote", "weighted", "support_sum", "consistency_sum"]:
        matrices[metric] = [sparse.load_npz(variant_dir / f"{metric}_band{band}.npz").tocsr() for band in range(3)]
    activation_npz = np.load(variant_dir / "activation_confusion_by_cell.npz")
    activation = {key: activation_npz[key] for key in activation_npz.files}
    return {"matrices": matrices, "activation": activation}


def build_cell_aggregates(paths: Paths, resume: bool) -> None:
    stage = "aggregates"
    if resume and is_stage_done(paths, stage):
        manifests = [paths.aggregate_dir / variant / "aggregate_manifest.json" for _, variant, _ in route_variants()]
        if all(path.exists() for path in manifests):
            print("[aggregates] ya construidos; se reutilizan.")
            return
    paths.aggregate_dir.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(paths.registry_dir / "expanded_online_pattern_registry_t1.csv.gz", low_memory=False)
    day_table = pd.read_csv(paths.registry_dir / "day_table_t1.csv.gz", low_memory=False)
    day_table["date"] = pd.to_datetime(day_table["date"], errors="raise").dt.normalize()
    oos_day_mask = day_table["date"].ge(FIRST_OOS_DATE).to_numpy(dtype=bool)
    n_days = len(day_table)
    common = {
        "day_ids": registry["day_id"].to_numpy(dtype=np.int32),
        "bands": registry["window_band"].to_numpy(dtype=np.int8),
        "target": registry["target_direction_1d"].to_numpy(dtype=np.int8),
    }
    for route, variant, quantile in route_variants():
        manifest_path = paths.aggregate_dir / variant / "aggregate_manifest.json"
        if resume and manifest_path.exists():
            print(f"[aggregates] {variant} ya existe; se reutiliza.")
            continue
        if route == "SEMANTIC":
            prefix = "semantic"
        else:
            prefix = f"movement_q{int(float(quantile) * 100):02d}"
        support = registry[f"{prefix}_support"].to_numpy(dtype=np.int32)
        consistency = registry[f"{prefix}_consistency"].to_numpy(dtype=np.float32)
        direction = registry[f"{prefix}_direction"].to_numpy(dtype=np.int8)
        aggregate = build_sparse_aggregate(
            common["day_ids"], common["bands"], support, consistency, direction,
            common["target"], oos_day_mask, n_days,
        )
        metadata = {
            "artifact": "cell_aggregate_t1",
            "route": route,
            "variant": variant,
            "movement_quantile": quantile,
            "created_at_utc": utc_now(),
            "n_days": n_days,
            "n_cells": N_CELLS,
            "support_cuts": SUPPORT_CUTS.tolist(),
            "consistency_cuts": [float(v) for v in CONSISTENCY_CUTS],
        }
        save_aggregate(paths, variant, aggregate, metadata)
        print(f"[aggregates] {variant} OK")
    mark_stage(paths, stage, {"variants": [variant for _, variant, _ in route_variants()]})


def enumerate_class_formulas() -> tuple[pd.DataFrame, np.ndarray]:
    cell_support, cell_consistency, cell_direction = cell_components()
    records: list[dict[str, Any]] = []
    selectors: list[np.ndarray] = []
    for high_threshold in HIGH_CONSISTENCY_VALUES:
        for medium_threshold in MEDIUM_CONSISTENCY_VALUES:
            if high_threshold <= medium_threshold:
                continue
            for high_support in HIGH_SUPPORT_VALUES:
                for medium_support in MEDIUM_SUPPORT_VALUES:
                    for low_support in LOW_SUPPORT_VALUES:
                        if not (high_support > medium_support > low_support):
                            continue
                        high_mask = (cell_support >= high_support) & (cell_consistency >= high_threshold)
                        medium_mask = (~high_mask) & (cell_support >= medium_support) & (cell_consistency >= medium_threshold)
                        low_mask = (~high_mask) & (~medium_mask) & (cell_support >= low_support)
                        very_low_mask = (~high_mask) & (~medium_mask) & (~low_mask)
                        masks = {
                            "high": high_mask,
                            "medium": medium_mask,
                            "low": low_mask,
                            "very_low": very_low_mask,
                        }
                        base = {
                            "high_consistency": high_threshold,
                            "medium_consistency": medium_threshold,
                            "high_min_support": high_support,
                            "medium_min_support": medium_support,
                            "low_min_support": low_support,
                        }
                        for confidence in CONFIDENCE_LEVELS:
                            payload = {**base, "confidence": confidence}
                            class_formula_id = "CF_" + canonical_hash(payload)
                            records.append({"class_formula_id": class_formula_id, **payload})
                            selectors.append(masks[confidence].astype(np.float32))
    frame = pd.DataFrame(records)
    selector_matrix = np.column_stack(selectors).astype(np.float32)
    return frame, selector_matrix


def metrics_from_confusion(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray, denominator: int) -> dict[str, np.ndarray]:
    n = tp + fp + fn + tn
    accuracy = safe_divide(tp + tn, n)
    precision_up = safe_divide(tp, tp + fp)
    recall_up = safe_divide(tp, tp + fn)
    precision_down = safe_divide(tn, tn + fn)
    recall_down = safe_divide(tn, tn + fp)
    f1_up = safe_divide(2 * precision_up * recall_up, precision_up + recall_up)
    f1_down = safe_divide(2 * precision_down * recall_down, precision_down + recall_down)
    f1_macro = (f1_up + f1_down) / 2.0
    balanced_accuracy = (recall_up + recall_down) / 2.0
    coverage = safe_divide(n, denominator)
    z = safe_divide((tp + tn) - 0.5 * n, np.sqrt(np.maximum(0.25 * n, 1e-12)))
    p_one_sided = 1.0 - ndtr(z)
    return {
        "rows_directional": n,
        "coverage": coverage,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_up": precision_up,
        "recall_up": recall_up,
        "f1_up": f1_up,
        "precision_down": precision_down,
        "recall_down": recall_down,
        "f1_down": f1_down,
        "f1_macro": f1_macro,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "p_accuracy_gt_0_5_approx": p_one_sided,
    }


def append_result_rows(
    output_rows: list[dict[str, Any]],
    class_batch: pd.DataFrame,
    route: str,
    variant: str,
    movement_quantile: float | None,
    window: str,
    method: str,
    metrics: dict[str, np.ndarray],
) -> None:
    for local_idx, class_row in enumerate(class_batch.itertuples(index=False)):
        payload = {
            "route": route,
            "variant": variant,
            "movement_quantile": movement_quantile,
            "class_formula_id": class_row.class_formula_id,
            "confidence": class_row.confidence,
            "high_consistency": float(class_row.high_consistency),
            "medium_consistency": float(class_row.medium_consistency),
            "high_min_support": int(class_row.high_min_support),
            "medium_min_support": int(class_row.medium_min_support),
            "low_min_support": int(class_row.low_min_support),
            "window": window,
            "prediction_method": method,
        }
        config_id = "CFG_" + canonical_hash(payload)
        row = {"configuration_id": config_id, **payload}
        for name, values in metrics.items():
            value = values[local_idx]
            row[name] = int(value) if name in {"rows_directional", "tp", "fp", "fn", "tn"} else float(value)
        output_rows.append(row)


def evaluate_variant_grid(
    paths: Paths,
    route: str,
    variant: str,
    movement_quantile: float | None,
    class_formulas: pd.DataFrame,
    selector_matrix: np.ndarray,
    batch_size: int,
    resume: bool,
) -> Path:
    output_file = paths.grid_dir / f"grid_results_{variant}_t1.csv.gz"
    if resume and output_file.exists():
        print(f"[grid] {variant} ya evaluado; se reutiliza.")
        return output_file
    aggregate = load_aggregate(paths, variant)
    day_table = pd.read_csv(paths.registry_dir / "day_table_t1.csv.gz", low_memory=False)
    day_table["date"] = pd.to_datetime(day_table["date"], errors="raise").dt.normalize()
    target = pd.to_numeric(day_table["target_direction_1d"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8)
    oos = day_table["date"].ge(FIRST_OOS_DATE).to_numpy(dtype=bool) & np.isin(target, [0, 1])
    denominator = int(oos.sum())
    all_rows: list[dict[str, Any]] = []
    activation = aggregate["activation"]
    n_formulas = len(class_formulas)
    print(f"[grid] {variant}: {n_formulas:,} fórmulas de clase")
    for start in range(0, n_formulas, batch_size):
        end = min(start + batch_size, n_formulas)
        class_batch = class_formulas.iloc[start:end]
        selector = selector_matrix[:, start:end]
        tp = selector.T @ activation["tp"]
        fp = selector.T @ activation["fp"]
        fn = selector.T @ activation["fn"]
        tn = selector.T @ activation["tn"]
        activation_metrics = metrics_from_confusion(tp, fp, fn, tn, denominator)
        append_result_rows(
            all_rows, class_batch, route, variant, movement_quantile,
            "L1", "ACTIVATION", activation_metrics,
        )
        band_count: list[np.ndarray] = []
        band_vote: list[np.ndarray] = []
        band_weighted: list[np.ndarray] = []
        for band in range(3):
            band_count.append(np.asarray(aggregate["matrices"]["count"][band] @ selector))
            band_vote.append(np.asarray(aggregate["matrices"]["vote"][band] @ selector))
            band_weighted.append(np.asarray(aggregate["matrices"]["weighted"][band] @ selector))
        for window_name, selected_bands in WINDOWS.items():
            counts = sum(band_count[b] for b in selected_bands)
            majority_scores = sum(band_vote[b] for b in selected_bands)
            weighted_scores = sum(band_weighted[b] for b in selected_bands)
            for method, scores in [("DAILY_MAJORITY", majority_scores), ("DAILY_WEIGHTED", weighted_scores)]:
                predictions = np.sign(scores).astype(np.int8)
                valid = oos[:, None] & (predictions != 0) & (counts > 0)
                true_up = target[:, None] == 1
                pred_up = predictions == 1
                tp = np.sum(valid & true_up & pred_up, axis=0)
                fp = np.sum(valid & (~true_up) & pred_up, axis=0)
                fn = np.sum(valid & true_up & (~pred_up), axis=0)
                tn = np.sum(valid & (~true_up) & (~pred_up), axis=0)
                metrics = metrics_from_confusion(tp, fp, fn, tn, denominator)
                append_result_rows(
                    all_rows, class_batch, route, variant, movement_quantile,
                    window_name, method, metrics,
                )
        if start == 0 or end == n_formulas or (start // batch_size) % 10 == 0:
            print(f"  {variant}: {end:,}/{n_formulas:,}")
    result = pd.DataFrame(all_rows)
    total_tests = len(result)
    result["bonferroni_p_accuracy_gt_0_5"] = np.minimum(1.0, result["p_accuracy_gt_0_5_approx"] * total_tests)
    atomic_csv(output_file, result)
    manifest = {
        "artifact": "exhaustive_direct_grid_variant_t1",
        "route": route,
        "variant": variant,
        "movement_quantile": movement_quantile,
        "rows": int(len(result)),
        "class_formulas": int(n_formulas),
        "expected_rows": int(n_formulas * (1 + len(WINDOWS) * len(DAILY_METHODS))),
        "sha256": sha256_file(output_file),
        "created_at_utc": utc_now(),
    }
    atomic_json(paths.grid_dir / f"grid_manifest_{variant}_t1.json", manifest)
    del aggregate, all_rows, result
    gc.collect()
    return output_file


def exhaustive_grid(paths: Paths, resume: bool, batch_size: int) -> None:
    stage = "grid"
    paths.grid_dir.mkdir(parents=True, exist_ok=True)
    class_formula_file = paths.grid_dir / "class_formula_inventory_t1.csv.gz"
    selector_file = paths.grid_dir / "class_formula_selector_matrix_t1.npy"
    if not (resume and class_formula_file.exists() and selector_file.exists()):
        class_formulas, selector_matrix = enumerate_class_formulas()
        atomic_csv(class_formula_file, class_formulas)
        np.save(selector_file, selector_matrix)
        inventory = {
            "artifact": "class_formula_inventory_t1",
            "rows": int(len(class_formulas)),
            "selector_shape": list(selector_matrix.shape),
            "valid_threshold_pairs": int(sum(1 for h in HIGH_CONSISTENCY_VALUES for m in MEDIUM_CONSISTENCY_VALUES if h > m)),
            "valid_support_triplets": int(sum(1 for h in HIGH_SUPPORT_VALUES for m in MEDIUM_SUPPORT_VALUES for l in LOW_SUPPORT_VALUES if h > m > l)),
            "confidence_levels": CONFIDENCE_LEVELS,
            "created_at_utc": utc_now(),
        }
        atomic_json(paths.grid_dir / "class_formula_inventory_manifest_t1.json", inventory)
    else:
        class_formulas = pd.read_csv(class_formula_file, low_memory=False)
        selector_matrix = np.load(selector_file)
    expected_files = []
    for route, variant, quantile in route_variants():
        expected_files.append(evaluate_variant_grid(
            paths, route, variant, quantile, class_formulas, selector_matrix, batch_size, resume
        ))
    combined_file = paths.grid_dir / "direct_formula_grid_results_all_t1.csv.gz"
    if not (resume and combined_file.exists()):
        frames = [pd.read_csv(path, low_memory=False) for path in expected_files]
        combined = pd.concat(frames, ignore_index=True)
        atomic_csv(combined_file, combined)
        del frames, combined
        gc.collect()
    manifest = {
        "artifact": "exhaustive_direct_formula_grid_t1",
        "created_at_utc": utc_now(),
        "variant_files": [str(path.relative_to(paths.root)) for path in expected_files],
        "combined_file": str(combined_file.relative_to(paths.root)),
        "combined_sha256": sha256_file(combined_file),
        "all_variants_completed": all(path.exists() for path in expected_files),
    }
    atomic_json(paths.grid_dir / "exhaustive_grid_manifest_t1.json", manifest)
    mark_stage(paths, stage, manifest)
    print("[grid] producto cartesiano completo evaluado.")


def rank_grid(paths: Paths, resume: bool) -> None:
    stage = "ranking"
    winners_file = paths.ranking_dir / "provisional_winners_by_route_confidence_t1.csv"
    if resume and is_stage_done(paths, stage) and winners_file.exists():
        print("[ranking] ya calculado; se reutiliza.")
        return
    paths.ranking_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(paths.grid_dir / "direct_formula_grid_results_all_t1.csv.gz", low_memory=False)
    grid = grid[grid["rows_directional"] > 0].copy()
    grid["global_bonferroni_p_accuracy_gt_0_5"] = np.minimum(
        1.0,
        grid["p_accuracy_gt_0_5_approx"].to_numpy(dtype=float) * len(grid),
    )
    daily = grid[grid["prediction_method"].isin(DAILY_METHODS)].copy()
    sort_columns = ["balanced_accuracy", "accuracy", "f1_macro", "coverage", "rows_directional"]
    ascending = [False, False, False, False, False]
    daily.sort_values(sort_columns, ascending=ascending, inplace=True)
    daily["rank_global_daily"] = np.arange(1, len(daily) + 1)
    daily["rank_route"] = daily.groupby("route", sort=False).cumcount() + 1
    daily["rank_route_confidence"] = daily.groupby(["route", "confidence"], sort=False).cumcount() + 1
    top_global = daily.head(1000).copy()
    top_by_group = daily.groupby(["route", "confidence"], sort=False, group_keys=False).head(100).copy()
    winners = daily.groupby(["route", "confidence"], sort=False, group_keys=False).head(1).copy()
    absolute_route = daily.groupby("route", sort=False, group_keys=False).head(1).copy()
    absolute_overall = daily.head(1).copy()
    activation = grid[grid["prediction_method"] == "ACTIVATION"].copy()
    activation.sort_values(sort_columns, ascending=ascending, inplace=True)
    activation_winners = activation.groupby(["route", "confidence"], sort=False, group_keys=False).head(1).copy()
    atomic_csv(paths.ranking_dir / "top_1000_global_daily_t1.csv", top_global)
    atomic_csv(paths.ranking_dir / "top_100_by_route_confidence_t1.csv", top_by_group)
    atomic_csv(winners_file, winners)
    atomic_csv(paths.ranking_dir / "absolute_winner_by_route_t1.csv", absolute_route)
    atomic_csv(paths.ranking_dir / "absolute_winner_overall_t1.csv", absolute_overall)
    atomic_csv(paths.ranking_dir / "activation_winners_by_route_confidence_t1.csv", activation_winners)
    inventory = {
        "artifact": "exhaustive_formula_rankings_t1",
        "created_at_utc": utc_now(),
        "evaluated_configurations_with_predictions": int(len(grid)),
        "daily_configurations": int(len(daily)),
        "activation_configurations": int(len(activation)),
        "winner_count_route_confidence": int(len(winners)),
        "selection_order": sort_columns,
        "selection_ascending": ascending,
        "no_minimum_coverage_filter": True,
        "note": "All valid combinations are retained; coverage and sample size are reported but do not exclude a configuration.",
    }
    atomic_json(paths.ranking_dir / "ranking_manifest_t1.json", inventory)
    mark_stage(paths, stage, inventory)
    print("[ranking] ganadores provisionales calculados para las ocho ramas.")
    print(winners[["route", "confidence", "configuration_id", "balanced_accuracy", "accuracy", "coverage", "rows_directional"]].to_string(index=False))


def load_winner_rows(paths: Paths) -> pd.DataFrame:
    winners = pd.read_csv(paths.ranking_dir / "provisional_winners_by_route_confidence_t1.csv", low_memory=False)
    expected = {(r, c) for r in ["SEMANTIC", "MOVEMENT"] for c in CONFIDENCE_LEVELS}
    actual = set(zip(winners["route"], winners["confidence"]))
    if actual != expected:
        raise RuntimeError(f"Ganadores incompletos. Esperados={expected}; actuales={actual}")
    return winners


def selector_for_formula(row: pd.Series) -> np.ndarray:
    cell_support, cell_consistency, _ = cell_components()
    high = (cell_support >= int(row["high_min_support"])) & (cell_consistency >= float(row["high_consistency"]))
    medium = (~high) & (cell_support >= int(row["medium_min_support"])) & (cell_consistency >= float(row["medium_consistency"]))
    low = (~high) & (~medium) & (cell_support >= int(row["low_min_support"]))
    very_low = (~high) & (~medium) & (~low)
    return {"high": high, "medium": medium, "low": low, "very_low": very_low}[str(row["confidence"])].astype(np.float32)


def freeze_and_build_features(paths: Paths, resume: bool) -> None:
    stage = "freeze_features"
    if resume and is_stage_done(paths, stage):
        print("[freeze/features] ya completado; se reutiliza.")
        return
    paths.frozen_dir.mkdir(parents=True, exist_ok=True)
    paths.features_dir.mkdir(parents=True, exist_ok=True)
    winners = load_winner_rows(paths)
    day_table = pd.read_csv(paths.registry_dir / "day_table_t1.csv.gz", low_memory=False)
    day_table["date"] = pd.to_datetime(day_table["date"], errors="raise").dt.normalize()
    config_target_dir = paths.root / "config/frozen_exhaustive_formulas"
    config_target_dir.mkdir(parents=True, exist_ok=True)
    frozen_records = []
    for _, row in winners.iterrows():
        route = str(row["route"])
        confidence = str(row["confidence"])
        variant = str(row["variant"])
        branch_id = f"{route.lower()}_{confidence}"
        formula_payload = {key: (None if pd.isna(row[key]) else row[key]) for key in row.index}
        formula_payload.update({
            "artifact": "frozen_exhaustive_formula_t1",
            "branch_id": branch_id,
            "frozen_at_utc": utc_now(),
            "source_search_run": paths.run_dir.name,
            "selection_policy": "maximum balanced_accuracy; ties by accuracy, macro F1, coverage, directional rows",
            "search_was_exhaustive": True,
            "future_daily_reoptimization_required": False,
            "daily_application_rule": "apply frozen formula; update pattern histories only with known outcomes",
        })
        formula_payload["formula_sha256"] = hashlib.sha256(
            json.dumps(formula_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        run_formula_file = paths.frozen_dir / f"frozen_formula_{branch_id}_t1.json"
        config_formula_file = config_target_dir / f"frozen_formula_{branch_id}_t1.json"
        if config_formula_file.exists():
            backup = config_formula_file.with_name(config_formula_file.name + ".backup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(config_formula_file, backup)
        atomic_json(run_formula_file, formula_payload)
        atomic_json(config_formula_file, formula_payload)
        aggregate = load_aggregate(paths, variant)
        selector = selector_for_formula(row).reshape(-1, 1)
        bands = WINDOWS[str(row["window"])]
        count = sum(np.asarray(aggregate["matrices"]["count"][b] @ selector).ravel() for b in bands)
        vote = sum(np.asarray(aggregate["matrices"]["vote"][b] @ selector).ravel() for b in bands)
        weighted = sum(np.asarray(aggregate["matrices"]["weighted"][b] @ selector).ravel() for b in bands)
        support_sum = sum(np.asarray(aggregate["matrices"]["support_sum"][b] @ selector).ravel() for b in bands)
        consistency_sum = sum(np.asarray(aggregate["matrices"]["consistency_sum"][b] @ selector).ravel() for b in bands)
        score = vote if row["prediction_method"] == "DAILY_MAJORITY" else weighted
        direction = np.sign(score).astype(np.int8)
        features = day_table[["day_id", "ticker", "date"]].copy()
        prefix = branch_id
        features[f"{prefix}_pattern_count"] = count.astype(np.float32)
        features[f"{prefix}_score"] = score.astype(np.float32)
        features[f"{prefix}_direction"] = direction.astype(np.int8)
        features[f"{prefix}_margin"] = safe_divide(np.abs(score), np.maximum(count, 1)).astype(np.float32)
        features[f"{prefix}_mean_support"] = safe_divide(support_sum, np.maximum(count, 1)).astype(np.float32)
        features[f"{prefix}_mean_consistency"] = safe_divide(consistency_sum, np.maximum(count, 1)).astype(np.float32)
        features[f"{prefix}_active"] = (count > 0).astype(np.int8)
        feature_file = paths.features_dir / f"winner_features_{branch_id}_t1.csv.gz"
        atomic_csv(feature_file, features)
        frozen_records.append({
            "branch_id": branch_id,
            "route": route,
            "confidence": confidence,
            "configuration_id": row["configuration_id"],
            "formula_file": str(run_formula_file.relative_to(paths.root)),
            "config_formula_file": str(config_formula_file.relative_to(paths.root)),
            "feature_file": str(feature_file.relative_to(paths.root)),
            "feature_sha256": sha256_file(feature_file),
        })
        print(f"[freeze/features] {branch_id} congelado y materializado")
    atomic_csv(paths.frozen_dir / "frozen_formula_inventory_t1.csv", pd.DataFrame(frozen_records))
    manifest = {
        "artifact": "frozen_formula_inventory_t1",
        "created_at_utc": utc_now(),
        "branches": frozen_records,
        "formula_count": len(frozen_records),
    }
    atomic_json(paths.frozen_dir / "frozen_formula_inventory_manifest_t1.json", manifest)
    mark_stage(paths, stage, manifest)


def build_financial_model_frame(paths: Paths) -> pd.DataFrame:
    frame = load_financial(paths)
    frame["daily_return"] = pd.to_numeric(frame["return_1d"], errors="coerce")
    frame["log_return"] = pd.to_numeric(frame["log_return_1d"], errors="coerce")
    for lag in [1, 3, 5, 7]:
        frame[f"return_lag_{lag}"] = frame.groupby("ticker", sort=False)["return_1d"].shift(lag)
    for column in ["volatility_20d", "ma_5", "ma_20", "ma_50", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def prepare_model_datasets(paths: Paths) -> dict[str, Path]:
    dataset_dir = paths.models_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    financial = build_financial_model_frame(paths)
    base_columns = ["ticker", "date", "target_direction_1d", *FINANCIAL_FEATURES]
    baseline_file = dataset_dir / "model_dataset_baseline_t1.csv.gz"
    if not baseline_file.exists():
        atomic_csv(baseline_file, financial[base_columns])
    datasets = {"baseline": baseline_file}
    inventory = pd.read_csv(paths.frozen_dir / "frozen_formula_inventory_t1.csv", low_memory=False)
    for row in inventory.itertuples(index=False):
        branch_id = row.branch_id
        feature_file = paths.root / row.feature_file
        features = pd.read_csv(feature_file, low_memory=False)
        features["date"] = pd.to_datetime(features["date"], errors="raise").dt.normalize()
        branch_columns = [c for c in features.columns if c.startswith(branch_id + "_")]
        merged = financial[base_columns].merge(
            features[["ticker", "date", *branch_columns]],
            on=["ticker", "date"], how="left", validate="one_to_one"
        )
        merged[branch_columns] = merged[branch_columns].fillna(0)
        output = dataset_dir / f"model_dataset_{branch_id}_t1.csv.gz"
        atomic_csv(output, merged)
        datasets[branch_id] = output
    return datasets


def worker_train_ticker(task: dict[str, Any]) -> dict[str, Any]:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise RuntimeError("xgboost no está disponible en el entorno activo.") from exc
    dataset_file = Path(task["dataset_file"])
    ticker = task["ticker"]
    feature_columns = task["feature_columns"]
    regime = task["regime"]
    retrain_every = int(task["retrain_every"])
    schedule_dates = pd.to_datetime(task["schedule_dates"], errors="raise").normalize()
    output_file = Path(task["output_file"])
    frame = pd.read_csv(dataset_file, low_memory=False)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame = frame[frame["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["target_direction_1d"] = pd.to_numeric(frame["target_direction_1d"], errors="coerce")
    records = []
    model = None
    retrain_count = 0
    prediction_counter = 0
    for prediction_date in schedule_dates:
        current = frame[frame["date"] == prediction_date]
        if current.empty:
            raise RuntimeError(f"No existe fila {ticker} {prediction_date.date()} en {dataset_file}")
        train = frame[(frame["date"] < prediction_date) & frame["target_direction_1d"].notna()].dropna(subset=feature_columns)
        current_complete = current.dropna(subset=feature_columns)
        if len(train) < MIN_INITIAL_TRAIN_ROWS or current_complete.empty:
            records.append({
                "ticker": ticker, "reference_date": prediction_date, "predicted_direction": np.nan,
                "predicted_probability_up": np.nan, "target_direction_1d": current["target_direction_1d"].iloc[0],
                "training_rows": int(len(train)), "retrained": False, "regime": regime,
            })
            prediction_counter += 1
            continue
        should_retrain = model is None or prediction_counter % retrain_every == 0
        if should_retrain:
            model = XGBClassifier(**XGB_PARAMS)
            model.fit(train[feature_columns].to_numpy(dtype=np.float32), train["target_direction_1d"].astype(int).to_numpy())
            retrain_count += 1
        probability = float(model.predict_proba(current_complete[feature_columns].to_numpy(dtype=np.float32))[0, 1])
        prediction = int(probability >= 0.5)
        records.append({
            "ticker": ticker, "reference_date": prediction_date, "predicted_direction": prediction,
            "predicted_probability_up": probability, "target_direction_1d": current["target_direction_1d"].iloc[0],
            "training_rows": int(len(train)), "retrained": bool(should_retrain), "regime": regime,
        })
        prediction_counter += 1
    result = pd.DataFrame(records)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(output_file, result)
    return {
        "ticker": ticker,
        "output_file": str(output_file),
        "rows": int(len(result)),
        "retrain_count": retrain_count,
        "sha256": sha256_file(output_file),
    }


def train_models(paths: Paths, resume: bool, workers: int) -> None:
    stage = "models"
    if resume and is_stage_done(paths, stage):
        print("[models] ya completados; se reutilizan.")
        return
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    datasets = prepare_model_datasets(paths)
    schedule = pd.read_csv(paths.frozen_baseline_predictions, low_memory=False)
    date_column = "reference_date" if "reference_date" in schedule.columns else "date"
    schedule[date_column] = pd.to_datetime(schedule[date_column], errors="raise").dt.normalize()
    dataset_inventory = pd.read_csv(paths.frozen_dir / "frozen_formula_inventory_t1.csv", low_memory=False)
    branches = ["baseline", *dataset_inventory["branch_id"].tolist()]
    all_manifests = []
    for regime, retrain_every in RETRAINING_REGIMES.items():
        for branch in branches:
            branch_dir = paths.models_dir / regime / branch
            combined_file = branch_dir / f"predictions_{branch}_{regime}_t1.csv.gz"
            if resume and combined_file.exists():
                print(f"[models] {regime}/{branch} ya existe; se reutiliza.")
                all_manifests.append({"regime": regime, "branch": branch, "combined_file": str(combined_file.relative_to(paths.root)), "sha256": sha256_file(combined_file)})
                continue
            dataset_file = datasets[branch]
            sample = pd.read_csv(dataset_file, nrows=1)
            branch_features = [c for c in sample.columns if c not in {"ticker", "date", "target_direction_1d", *FINANCIAL_FEATURES}]
            feature_columns = FINANCIAL_FEATURES if branch == "baseline" else [*FINANCIAL_FEATURES, *branch_features]
            tasks = []
            for ticker in EXPECTED_TICKERS:
                ticker_file = branch_dir / "tickers" / f"{ticker}.csv.gz"
                if resume and ticker_file.exists():
                    continue
                ticker_dates = schedule.loc[schedule["ticker"].astype("string").str.upper() == ticker, date_column].dt.strftime("%Y-%m-%d").tolist()
                tasks.append({
                    "dataset_file": str(dataset_file),
                    "ticker": ticker,
                    "feature_columns": feature_columns,
                    "regime": regime,
                    "retrain_every": retrain_every,
                    "schedule_dates": ticker_dates,
                    "output_file": str(ticker_file),
                })
            if tasks:
                print(f"[models] ejecutando {regime}/{branch} con {len(tasks)} tickers pendientes...")
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    future_map = {executor.submit(worker_train_ticker, task): task for task in tasks}
                    for future in as_completed(future_map):
                        info = future.result()
                        print(f"  {regime}/{branch}/{info['ticker']}: {info['rows']} filas; reentrenos={info['retrain_count']}")
            ticker_files = [branch_dir / "tickers" / f"{ticker}.csv.gz" for ticker in EXPECTED_TICKERS]
            missing = [str(path) for path in ticker_files if not path.exists()]
            if missing:
                raise RuntimeError("Faltan resultados por ticker:\n" + "\n".join(missing))
            combined = pd.concat([pd.read_csv(path, low_memory=False) for path in ticker_files], ignore_index=True)
            combined["reference_date"] = pd.to_datetime(combined["reference_date"], errors="raise").dt.normalize()
            combined.sort_values(["ticker", "reference_date"], inplace=True)
            atomic_csv(combined_file, combined)
            manifest = {
                "artifact": "walk_forward_model_predictions_t1",
                "regime": regime,
                "retrain_every": retrain_every,
                "branch": branch,
                "feature_columns": feature_columns,
                "rows": int(len(combined)),
                "tickers": EXPECTED_TICKERS,
                "xgb_params": XGB_PARAMS,
                "sha256": sha256_file(combined_file),
                "created_at_utc": utc_now(),
            }
            atomic_json(branch_dir / "model_manifest_t1.json", manifest)
            all_manifests.append({"regime": regime, "branch": branch, "combined_file": str(combined_file.relative_to(paths.root)), "sha256": manifest["sha256"]})
            del combined
            gc.collect()
    master = {"artifact": "all_walk_forward_models_t1", "created_at_utc": utc_now(), "models": all_manifests}
    atomic_json(paths.models_dir / "all_models_manifest_t1.json", master)
    mark_stage(paths, stage, master)


def scalar_metrics(frame: pd.DataFrame, pred_col: str = "predicted_direction", truth_col: str = "target_direction_1d") -> dict[str, Any]:
    valid = frame[pd.to_numeric(frame[pred_col], errors="coerce").isin([0, 1]) & pd.to_numeric(frame[truth_col], errors="coerce").isin([0, 1])].copy()
    if valid.empty:
        return {"rows": 0, "accuracy": None, "balanced_accuracy": None, "precision_up": None, "recall_up": None, "f1_up": None, "f1_macro": None}
    y = valid[truth_col].astype(int).to_numpy()
    p = valid[pred_col].astype(int).to_numpy()
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    metrics = metrics_from_confusion(np.array([tp]), np.array([fp]), np.array([fn]), np.array([tn]), len(valid))
    return {name: (int(values[0]) if name in {"rows_directional", "tp", "fp", "fn", "tn"} else float(values[0])) for name, values in metrics.items() if name != "coverage"} | {"rows": int(len(valid))}


def balanced_accuracy_arrays(y: np.ndarray, p: np.ndarray) -> float:
    tp = ((y == 1) & (p == 1)).sum()
    fn = ((y == 1) & (p == 0)).sum()
    tn = ((y == 0) & (p == 0)).sum()
    fp = ((y == 0) & (p == 1)).sum()
    return float((safe_divide(tp, tp + fn) + safe_divide(tn, tn + fp)) / 2.0)


def block_bootstrap_delta(frame: pd.DataFrame, replications: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ticker_blocks: dict[str, list[np.ndarray]] = {}
    for ticker, group in frame.groupby("ticker", sort=False):
        indices = np.arange(len(group))
        blocks = [indices[start:start + BOOTSTRAP_BLOCK_SIZE] for start in range(0, len(indices), BOOTSTRAP_BLOCK_SIZE)]
        ticker_blocks[str(ticker)] = blocks
    deltas = np.empty(replications, dtype=np.float64)
    grouped = {str(t): g.reset_index(drop=True) for t, g in frame.groupby("ticker", sort=False)}
    for replication in range(replications):
        y_parts = []
        b_parts = []
        h_parts = []
        for ticker, blocks in ticker_blocks.items():
            selected = rng.integers(0, len(blocks), size=len(blocks))
            sampled_idx = np.concatenate([blocks[i] for i in selected])[:len(grouped[ticker])]
            group = grouped[ticker]
            y_parts.append(group["target_direction_1d"].to_numpy(dtype=np.int8)[sampled_idx])
            b_parts.append(group["baseline_pred"].to_numpy(dtype=np.int8)[sampled_idx])
            h_parts.append(group["hybrid_pred"].to_numpy(dtype=np.int8)[sampled_idx])
        y = np.concatenate(y_parts)
        b = np.concatenate(b_parts)
        h = np.concatenate(h_parts)
        deltas[replication] = balanced_accuracy_arrays(y, h) - balanced_accuracy_arrays(y, b)
    return float(deltas.mean()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def compare_models(paths: Paths, resume: bool, bootstrap_replications: int) -> None:
    stage = "comparisons"
    summary_file = paths.comparisons_dir / "independent_branch_comparison_summary_t1.csv"
    if resume and is_stage_done(paths, stage) and summary_file.exists():
        print("[comparisons] ya completadas; se reutilizan.")
        return
    paths.comparisons_dir.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(paths.frozen_dir / "frozen_formula_inventory_t1.csv", low_memory=False)
    rows = []
    detailed_rows = []
    for regime in RETRAINING_REGIMES:
        baseline_file = paths.models_dir / regime / "baseline" / f"predictions_baseline_{regime}_t1.csv.gz"
        baseline = pd.read_csv(baseline_file, low_memory=False)
        baseline["reference_date"] = pd.to_datetime(baseline["reference_date"], errors="raise").dt.normalize()
        baseline.rename(columns={"predicted_direction": "baseline_pred"}, inplace=True)
        for branch_id in inventory["branch_id"]:
            hybrid_file = paths.models_dir / regime / branch_id / f"predictions_{branch_id}_{regime}_t1.csv.gz"
            hybrid = pd.read_csv(hybrid_file, low_memory=False)
            hybrid["reference_date"] = pd.to_datetime(hybrid["reference_date"], errors="raise").dt.normalize()
            hybrid.rename(columns={"predicted_direction": "hybrid_pred"}, inplace=True)
            paired = baseline[["ticker", "reference_date", "target_direction_1d", "baseline_pred"]].merge(
                hybrid[["ticker", "reference_date", "hybrid_pred"]],
                on=["ticker", "reference_date"], how="inner", validate="one_to_one"
            )
            paired = paired[
                pd.to_numeric(paired["target_direction_1d"], errors="coerce").isin([0, 1])
                & pd.to_numeric(paired["baseline_pred"], errors="coerce").isin([0, 1])
                & pd.to_numeric(paired["hybrid_pred"], errors="coerce").isin([0, 1])
            ].copy()
            paired[["target_direction_1d", "baseline_pred", "hybrid_pred"]] = paired[["target_direction_1d", "baseline_pred", "hybrid_pred"]].astype(int)
            base_metrics = scalar_metrics(paired.rename(columns={"baseline_pred": "predicted_direction"}))
            hybrid_metrics = scalar_metrics(paired.rename(columns={"hybrid_pred": "predicted_direction"}))
            base_correct = paired["baseline_pred"] == paired["target_direction_1d"]
            hybrid_correct = paired["hybrid_pred"] == paired["target_direction_1d"]
            baseline_only = int((base_correct & ~hybrid_correct).sum())
            hybrid_only = int((~base_correct & hybrid_correct).sum())
            discordant = baseline_only + hybrid_only
            mcnemar_p = float(binomtest(min(baseline_only, hybrid_only), n=discordant, p=0.5, alternative="two-sided").pvalue) if discordant else 1.0
            bootstrap_mean, ci_low, ci_high = block_bootstrap_delta(paired, bootstrap_replications, RANDOM_SEED)
            summary = {
                "regime": regime,
                "branch_id": branch_id,
                "rows": int(len(paired)),
                "baseline_accuracy": base_metrics["accuracy"],
                "hybrid_accuracy": hybrid_metrics["accuracy"],
                "delta_accuracy": hybrid_metrics["accuracy"] - base_metrics["accuracy"],
                "baseline_balanced_accuracy": base_metrics["balanced_accuracy"],
                "hybrid_balanced_accuracy": hybrid_metrics["balanced_accuracy"],
                "delta_balanced_accuracy": hybrid_metrics["balanced_accuracy"] - base_metrics["balanced_accuracy"],
                "baseline_f1_macro": base_metrics["f1_macro"],
                "hybrid_f1_macro": hybrid_metrics["f1_macro"],
                "delta_f1_macro": hybrid_metrics["f1_macro"] - base_metrics["f1_macro"],
                "baseline_only_correct": baseline_only,
                "hybrid_only_correct": hybrid_only,
                "mcnemar_exact_p": mcnemar_p,
                "bootstrap_delta_ba_mean": bootstrap_mean,
                "bootstrap_delta_ba_ci_low": ci_low,
                "bootstrap_delta_ba_ci_high": ci_high,
            }
            rows.append(summary)
            for grouping, grouped_frame in [("GLOBAL", paired)]:
                pass
            for ticker, group in paired.groupby("ticker", sort=True):
                bm = scalar_metrics(group.rename(columns={"baseline_pred": "predicted_direction"}))
                hm = scalar_metrics(group.rename(columns={"hybrid_pred": "predicted_direction"}))
                detailed_rows.append({
                    "regime": regime, "branch_id": branch_id, "group_type": "TICKER", "group": ticker,
                    "rows": len(group), "baseline_ba": bm["balanced_accuracy"], "hybrid_ba": hm["balanced_accuracy"],
                    "delta_ba": hm["balanced_accuracy"] - bm["balanced_accuracy"],
                })
            paired["year"] = paired["reference_date"].dt.year
            for year, group in paired.groupby("year", sort=True):
                bm = scalar_metrics(group.rename(columns={"baseline_pred": "predicted_direction"}))
                hm = scalar_metrics(group.rename(columns={"hybrid_pred": "predicted_direction"}))
                detailed_rows.append({
                    "regime": regime, "branch_id": branch_id, "group_type": "YEAR", "group": int(year),
                    "rows": len(group), "baseline_ba": bm["balanced_accuracy"], "hybrid_ba": hm["balanced_accuracy"],
                    "delta_ba": hm["balanced_accuracy"] - bm["balanced_accuracy"],
                })
            paired_file = paths.comparisons_dir / f"paired_{branch_id}_{regime}_t1.csv.gz"
            atomic_csv(paired_file, paired)
            print(f"[comparisons] {regime}/{branch_id}: ΔBA={summary['delta_balanced_accuracy']:.6f}; p={mcnemar_p:.6g}")
    summary = pd.DataFrame(rows).sort_values("delta_balanced_accuracy", ascending=False)
    details = pd.DataFrame(detailed_rows)
    atomic_csv(summary_file, summary)
    atomic_csv(paths.comparisons_dir / "independent_branch_comparison_details_t1.csv", details)
    manifest = {
        "artifact": "independent_branch_comparisons_t1",
        "created_at_utc": utc_now(),
        "comparisons": int(len(summary)),
        "bootstrap_replications": bootstrap_replications,
        "bootstrap_block_size": BOOTSTRAP_BLOCK_SIZE,
        "sha256": sha256_file(summary_file),
    }
    atomic_json(paths.comparisons_dir / "comparison_manifest_t1.json", manifest)
    mark_stage(paths, stage, manifest)


def final_report(paths: Paths) -> None:
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    winners = pd.read_csv(paths.ranking_dir / "provisional_winners_by_route_confidence_t1.csv", low_memory=False)
    lines = [
        "EXHAUSTIVE PATTERN FORMULA SEARCH T1",
        "",
        f"Run ID: {paths.run_dir.name}",
        f"Script version: {SCRIPT_VERSION}",
        f"Generated: {utc_now()}",
        "",
        "SEARCH DESIGN",
        "- Full valid Cartesian product executed once.",
        "- Routes evaluated independently: SEMANTIC and MOVEMENT.",
        "- Confidence levels evaluated independently: high, medium, low, very_low.",
        "- Movement quantiles: q50 to q95.",
        "- Windows: L1, L23, L45 and all non-empty combinations.",
        "- Daily aggregation: majority and consistency-weighted.",
        "- No result-based pruning or minimum-coverage exclusion.",
        "",
        "PROVISIONAL WINNERS",
    ]
    for row in winners.itertuples(index=False):
        lines.extend([
            f"{row.route}/{row.confidence}",
            f"  configuration_id={row.configuration_id}",
            f"  variant={row.variant}",
            f"  high/medium consistency={row.high_consistency}/{row.medium_consistency}",
            f"  supports={row.high_min_support}/{row.medium_min_support}/{row.low_min_support}",
            f"  window={row.window}",
            f"  method={row.prediction_method}",
            f"  BA={row.balanced_accuracy}",
            f"  accuracy={row.accuracy}",
            f"  coverage={row.coverage}",
            f"  rows={row.rows_directional}",
        ])
    comparison_file = paths.comparisons_dir / "independent_branch_comparison_summary_t1.csv"
    if comparison_file.exists():
        comparisons = pd.read_csv(comparison_file, low_memory=False).sort_values("delta_balanced_accuracy", ascending=False)
        lines.extend(["", "MODEL COMPARISONS"])
        for row in comparisons.itertuples(index=False):
            lines.append(
                f"{row.regime}/{row.branch_id}: baseline_BA={row.baseline_balanced_accuracy:.6f}; "
                f"hybrid_BA={row.hybrid_balanced_accuracy:.6f}; delta={row.delta_balanced_accuracy:.6f}; "
                f"CI95=[{row.bootstrap_delta_ba_ci_low:.6f}, {row.bootstrap_delta_ba_ci_high:.6f}]; "
                f"McNemar_p={row.mcnemar_exact_p:.6g}"
            )
    report_file = paths.reports_dir / "exhaustive_pattern_experiment_report_t1.txt"
    report_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_manifest = {
        "artifact": "exhaustive_pattern_experiment_run_t1",
        "project_id": PROJECT_ID,
        "script_version": SCRIPT_VERSION,
        "run_id": paths.run_dir.name,
        "created_at_utc": utc_now(),
        "stages": {stage: is_stage_done(paths, stage) for stage in ["preflight", "registry", "aggregates", "grid", "ranking", "freeze_features", "models", "comparisons"]},
        "report": str(report_file.relative_to(paths.root)),
        "report_sha256": sha256_file(report_file),
    }
    atomic_json(paths.run_dir / "run_manifest_t1.json", run_manifest)
    print(f"[report] {report_file}")


def choose_run_id(output_root: Path, requested: str | None, resume: bool) -> str:
    pointer = output_root / "latest_run_id.txt"
    if requested:
        return requested
    if resume and pointer.exists():
        return pointer.read_text(encoding="utf-8").strip()
    run_id = "exhaustive_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)
    pointer.write_text(run_id + "\n", encoding="utf-8")
    return run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Búsqueda exhaustiva única, congelamiento y validación de patrones T+1."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Raíz del repositorio.")
    parser.add_argument("--run-id", default=None, help="ID de corrida. Con --resume se usa latest_run_id.txt si se omite.")
    parser.add_argument(
        "--stage",
        choices=["search", "freeze", "train", "compare", "all"],
        default="search",
        help="search=preflight+registro+grid+ranking; freeze=congela y materializa; train=modelos; compare=comparaciones; all=todo.",
    )
    parser.add_argument("--resume", action="store_true", help="Reutiliza etapas y checkpoints completos.")
    parser.add_argument("--workers", type=int, default=4, help="Workers de entrenamiento por ticker.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Tamaño de lote para la cuadrícula.")
    parser.add_argument("--bootstrap-replications", type=int, default=DEFAULT_BOOTSTRAP_REPLICATIONS)
    parser.add_argument(
        "--confirm-freeze",
        action="store_true",
        help="Obligatorio para congelar fórmulas y escribir en config/frozen_exhaustive_formulas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    preliminary_output = root / "artifacts/scientific/results/exhaustive_formula_search"
    run_id = choose_run_id(preliminary_output, args.run_id, args.resume)
    paths = resolve_paths(root, run_id)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("BÚSQUEDA EXHAUSTIVA DE FÓRMULAS DE PATRONES T+1")
    print("=" * 78)
    print(f"Run ID: {run_id}")
    print(f"Stage: {args.stage}")
    print(f"Resume: {args.resume}")
    print(f"Root: {root}")
    print("")
    if args.stage in {"search", "all"}:
        preflight(paths, args.resume)
        build_online_registry(paths, args.resume)
        build_cell_aggregates(paths, args.resume)
        exhaustive_grid(paths, args.resume, args.batch_size)
        rank_grid(paths, args.resume)
        final_report(paths)
        print("\nSEARCH completado. Revise los ganadores provisionales antes de congelar.")
        if args.stage == "search":
            return
    if args.stage in {"freeze", "all"}:
        if not args.confirm_freeze:
            raise RuntimeError("Para congelar debe añadir --confirm-freeze después de revisar los ganadores provisionales.")
        freeze_and_build_features(paths, args.resume)
        final_report(paths)
        if args.stage == "freeze":
            return
    if args.stage in {"train", "all"}:
        if not is_stage_done(paths, "freeze_features"):
            raise RuntimeError("Primero ejecute --stage freeze --confirm-freeze.")
        train_models(paths, args.resume, args.workers)
        final_report(paths)
        if args.stage == "train":
            return
    if args.stage in {"compare", "all"}:
        if not is_stage_done(paths, "models"):
            raise RuntimeError("Primero complete --stage train.")
        compare_models(paths, args.resume, args.bootstrap_replications)
        final_report(paths)
    print("\nOK: etapa solicitada completada.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n" + "!" * 78)
        print("ERROR CONTROLADO")
        print("!" * 78)
        print(f"{type(exc).__name__}: {exc}")
        print("")
        traceback.print_exc()
        sys.exit(1)
