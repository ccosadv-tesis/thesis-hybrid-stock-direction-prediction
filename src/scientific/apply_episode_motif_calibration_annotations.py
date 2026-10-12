from __future__ import annotations

import hashlib
import json
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_RUN_ID = "calibration_20260727_231117"

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

CALIBRATION_DIR = (
    ROOT
    / "artifacts/scientific/results/calibration"
    / CALIBRATION_RUN_ID
)

SOURCE_FILE = (
    CALIBRATION_DIR
    / "01_annotation"
    / "episode_motif_calibration_annotation_t1.csv"
)

FINAL_DIR = (
    CALIBRATION_DIR
    / "01_annotation"
    / "reproducible_annotation_t1"
)

STAGING_DIR = (
    CALIBRATION_DIR
    / "01_annotation"
    / ".staging_reproducible_annotation_t1"
)

ANNOTATED_NAME = (
    "episode_motif_calibration_annotation_t1_"
    "annotated_by_code.csv"
)

DECISION_LOG_NAME = (
    "episode_motif_calibration_annotation_t1_"
    "decision_log.csv"
)

REPORT_NAME = (
    "episode_motif_calibration_annotation_t1_"
    "validation_report.json"
)

MANIFEST_NAME = (
    "episode_motif_calibration_annotation_t1_"
    "annotation_manifest.json"
)

EXPECTED_SOURCE_SHA256 = (
    "b9dd4388e16f21a3e442fd464fc801a39"
    "b51c9f704d88e51aa790efb35547060"
)

EXPECTED_ROWS = 200

SOURCE_COLUMNS = [
    "pair_id",
    "ticker",
    "date_a",
    "title_a",
    "source_a",
    "articles_a",
    "sources_a",
    "date_b",
    "title_b",
    "source_b",
    "articles_b",
    "sources_b",
    "episode_label",
    "motif_label",
    "annotator_notes",
]


# ---------------------------------------------------------------------
# DECISIONES EXPLÍCITAS DE EPISODIO
# ---------------------------------------------------------------------

SAME_EPISODE_IDS = {
    "CAL-0001",
    "CAL-0003",
    "CAL-0006",
    "CAL-0008",
    "CAL-0009",
    "CAL-0010",
    "CAL-0011",
    "CAL-0015",
    "CAL-0017",
    "CAL-0018",
    "CAL-0019",
    "CAL-0020",
    "CAL-0023",
    "CAL-0024",
    "CAL-0025",
    "CAL-0027",
    "CAL-0028",
    "CAL-0030",
    "CAL-0037",
    "CAL-0038",
    "CAL-0040",
    "CAL-0042",
    "CAL-0043",
    "CAL-0046",
    "CAL-0051",
    "CAL-0055",
    "CAL-0056",
    "CAL-0062",
    "CAL-0066",
    "CAL-0072",
    "CAL-0073",
    "CAL-0074",
    "CAL-0077",
    "CAL-0081",
    "CAL-0082",
    "CAL-0085",
    "CAL-0087",
    "CAL-0088",
    "CAL-0090",
    "CAL-0094",
    "CAL-0097",
    "CAL-0100",
    "CAL-0106",
    "CAL-0113",
    "CAL-0116",
    "CAL-0119",
    "CAL-0121",
    "CAL-0123",
    "CAL-0125",
    "CAL-0127",
    "CAL-0130",
    "CAL-0131",
    "CAL-0133",
    "CAL-0135",
    "CAL-0137",
    "CAL-0141",
    "CAL-0144",
    "CAL-0145",
    "CAL-0146",
    "CAL-0147",
    "CAL-0151",
    "CAL-0152",
    "CAL-0154",
    "CAL-0157",
    "CAL-0158",
    "CAL-0159",
    "CAL-0161",
    "CAL-0162",
    "CAL-0166",
    "CAL-0173",
    "CAL-0178",
    "CAL-0180",
    "CAL-0184",
    "CAL-0185",
    "CAL-0187",
    "CAL-0188",
    "CAL-0190",
    "CAL-0193",
    "CAL-0194",
    "CAL-0195",
    "CAL-0196",
    "CAL-0198",
    "CAL-0200",
}

UNCERTAIN_EPISODE_IDS = {
    "CAL-0029",
    "CAL-0095",
    "CAL-0101",
}


# ---------------------------------------------------------------------
# DECISIONES EXPLÍCITAS DE MOTIVO
# ---------------------------------------------------------------------

SAME_MOTIF_IDS = {
    "CAL-0001",
    "CAL-0002",
    "CAL-0003",
    "CAL-0006",
    "CAL-0008",
    "CAL-0009",
    "CAL-0010",
    "CAL-0011",
    "CAL-0012",
    "CAL-0013",
    "CAL-0015",
    "CAL-0016",
    "CAL-0017",
    "CAL-0018",
    "CAL-0019",
    "CAL-0020",
    "CAL-0022",
    "CAL-0023",
    "CAL-0024",
    "CAL-0025",
    "CAL-0026",
    "CAL-0027",
    "CAL-0028",
    "CAL-0030",
    "CAL-0031",
    "CAL-0032",
    "CAL-0033",
    "CAL-0034",
    "CAL-0035",
    "CAL-0037",
    "CAL-0038",
    "CAL-0040",
    "CAL-0041",
    "CAL-0042",
    "CAL-0043",
    "CAL-0044",
    "CAL-0045",
    "CAL-0046",
    "CAL-0047",
    "CAL-0050",
    "CAL-0051",
    "CAL-0052",
    "CAL-0053",
    "CAL-0054",
    "CAL-0055",
    "CAL-0056",
    "CAL-0057",
    "CAL-0062",
    "CAL-0063",
    "CAL-0064",
    "CAL-0065",
    "CAL-0066",
    "CAL-0068",
    "CAL-0069",
    "CAL-0070",
    "CAL-0071",
    "CAL-0072",
    "CAL-0073",
    "CAL-0074",
    "CAL-0075",
    "CAL-0076",
    "CAL-0077",
    "CAL-0078",
    "CAL-0081",
    "CAL-0082",
    "CAL-0084",
    "CAL-0085",
    "CAL-0086",
    "CAL-0087",
    "CAL-0088",
    "CAL-0089",
    "CAL-0090",
    "CAL-0091",
    "CAL-0093",
    "CAL-0094",
    "CAL-0096",
    "CAL-0097",
    "CAL-0098",
    "CAL-0099",
    "CAL-0100",
    "CAL-0101",
    "CAL-0103",
    "CAL-0105",
    "CAL-0106",
    "CAL-0111",
    "CAL-0112",
    "CAL-0113",
    "CAL-0116",
    "CAL-0117",
    "CAL-0119",
    "CAL-0120",
    "CAL-0121",
    "CAL-0122",
    "CAL-0123",
    "CAL-0125",
    "CAL-0126",
    "CAL-0127",
    "CAL-0128",
    "CAL-0130",
    "CAL-0131",
    "CAL-0133",
    "CAL-0134",
    "CAL-0135",
    "CAL-0137",
    "CAL-0141",
    "CAL-0142",
    "CAL-0144",
    "CAL-0145",
    "CAL-0146",
    "CAL-0147",
    "CAL-0148",
    "CAL-0149",
    "CAL-0150",
    "CAL-0151",
    "CAL-0152",
    "CAL-0153",
    "CAL-0154",
    "CAL-0156",
    "CAL-0157",
    "CAL-0158",
    "CAL-0159",
    "CAL-0161",
    "CAL-0162",
    "CAL-0163",
    "CAL-0166",
    "CAL-0167",
    "CAL-0169",
    "CAL-0170",
    "CAL-0172",
    "CAL-0173",
    "CAL-0174",
    "CAL-0175",
    "CAL-0176",
    "CAL-0177",
    "CAL-0178",
    "CAL-0179",
    "CAL-0180",
    "CAL-0184",
    "CAL-0185",
    "CAL-0187",
    "CAL-0188",
    "CAL-0190",
    "CAL-0191",
    "CAL-0193",
    "CAL-0194",
    "CAL-0195",
    "CAL-0196",
    "CAL-0198",
    "CAL-0199",
    "CAL-0200",
}

UNCERTAIN_MOTIF_IDS = {
    "CAL-0029",
    "CAL-0095",
}


def now_utc() -> datetime:
    return datetime.now(
        timezone.utc
    )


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
    payload: dict,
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

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    temporary.replace(path)


def validate_source() -> pd.DataFrame:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            CONFIG_FILE
        )

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            SOURCE_FILE
        )

    actual_hash = sha256_file(
        SOURCE_FILE
    )

    if actual_hash != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            "El CSV ciego original no coincide "
            "con el hash esperado. "
            f"Esperado={EXPECTED_SOURCE_SHA256}; "
            f"encontrado={actual_hash}."
        )

    frame = pd.read_csv(
        SOURCE_FILE,
        dtype="string",
        keep_default_na=False,
    )

    if list(frame.columns) != SOURCE_COLUMNS:
        raise RuntimeError(
            "El esquema u orden de columnas "
            "de la muestra ciega cambió.\n"
            f"Esperado={SOURCE_COLUMNS}\n"
            f"Encontrado={list(frame.columns)}"
        )

    if len(frame) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Se esperaban {EXPECTED_ROWS} pares "
            f"y se encontraron {len(frame)}."
        )

    if (
        frame[
            "pair_id"
        ]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "La muestra contiene pair_id duplicados."
        )

    expected_ids = [
        f"CAL-{number:04d}"
        for number in range(
            1,
            EXPECTED_ROWS + 1,
        )
    ]

    if (
        frame[
            "pair_id"
        ].tolist()
        != expected_ids
    ):
        raise RuntimeError(
            "Los pair_id o su orden no coinciden "
            "con la muestra congelada."
        )

    nonblank = {
        column:
            int(
                frame[
                    column
                ]
                .ne("")
                .sum()
            )
        for column in [
            "episode_label",
            "motif_label",
            "annotator_notes",
        ]
    }

    if any(
        nonblank.values()
    ):
        raise RuntimeError(
            "El CSV fuente ya contiene anotaciones. "
            f"Conteos no vacíos={nonblank}."
        )

    return frame


def build_decisions(
    source: pd.DataFrame,
) -> pd.DataFrame:
    all_ids = set(
        source[
            "pair_id"
        ]
    )

    decision_sets = {
        "SAME_EPISODE_IDS":
            SAME_EPISODE_IDS,

        "UNCERTAIN_EPISODE_IDS":
            UNCERTAIN_EPISODE_IDS,

        "SAME_MOTIF_IDS":
            SAME_MOTIF_IDS,

        "UNCERTAIN_MOTIF_IDS":
            UNCERTAIN_MOTIF_IDS,
    }

    for name, values in decision_sets.items():
        unknown = sorted(
            values - all_ids
        )

        if unknown:
            raise RuntimeError(
                f"{name} contiene pair_id "
                f"inexistentes: {unknown}"
            )

    if (
        SAME_EPISODE_IDS
        & UNCERTAIN_EPISODE_IDS
    ):
        raise RuntimeError(
            "Un pair_id aparece como SAME_EPISODE "
            "y UNCERTAIN_EPISODE."
        )

    if (
        SAME_MOTIF_IDS
        & UNCERTAIN_MOTIF_IDS
    ):
        raise RuntimeError(
            "Un pair_id aparece como SAME_MOTIF "
            "y UNCERTAIN_MOTIF."
        )

    if not SAME_EPISODE_IDS.issubset(
        SAME_MOTIF_IDS
    ):
        invalid = sorted(
            SAME_EPISODE_IDS
            - SAME_MOTIF_IDS
        )

        raise RuntimeError(
            "Se viola SAME_EPISODE → SAME_MOTIF "
            f"en: {invalid}"
        )

    annotation_notes = {
        (
            "SAME_EPISODE",
            "SAME_MOTIF",
        ): (
            "Los títulos fueron clasificados como "
            "cobertura del mismo acontecimiento "
            "empresarial concreto y, por tanto, "
            "del mismo motivo semántico."
        ),

        (
            "DIFFERENT_EPISODE",
            "SAME_MOTIF",
        ): (
            "Los títulos describen acontecimientos "
            "independientes, pero pertenecen al mismo "
            "tipo de patrón semántico recurrente."
        ),

        (
            "DIFFERENT_EPISODE",
            "DIFFERENT_MOTIF",
        ): (
            "Los títulos describen acontecimientos "
            "independientes y motivos semánticos "
            "diferentes."
        ),

        (
            "UNCERTAIN",
            "UNCERTAIN",
        ): (
            "La información visible en los títulos "
            "no permite resolver con suficiente "
            "seguridad ni el episodio ni el motivo."
        ),

        (
            "UNCERTAIN",
            "SAME_MOTIF",
        ): (
            "No puede confirmarse que sea el mismo "
            "episodio, aunque el tipo de motivo "
            "semántico sí es coincidente."
        ),

        (
            "DIFFERENT_EPISODE",
            "UNCERTAIN",
        ): (
            "Los episodios son distintos, pero el "
            "título no permite resolver con suficiente "
            "seguridad si comparten motivo."
        ),
    }

    records = []

    for decision_order, pair_id in enumerate(
        source[
            "pair_id"
        ],
        start=1,
    ):
        if pair_id in SAME_EPISODE_IDS:
            episode_label = (
                "SAME_EPISODE"
            )

        elif pair_id in UNCERTAIN_EPISODE_IDS:
            episode_label = (
                "UNCERTAIN"
            )

        else:
            episode_label = (
                "DIFFERENT_EPISODE"
            )

        if pair_id in SAME_MOTIF_IDS:
            motif_label = (
                "SAME_MOTIF"
            )

        elif pair_id in UNCERTAIN_MOTIF_IDS:
            motif_label = (
                "UNCERTAIN"
            )

        else:
            motif_label = (
                "DIFFERENT_MOTIF"
            )

        combination = (
            episode_label,
            motif_label,
        )

        if combination not in annotation_notes:
            raise RuntimeError(
                "Combinación no prevista para "
                f"{pair_id}: {combination}"
            )

        records.append(
            {
                "decision_order":
                    decision_order,

                "pair_id":
                    pair_id,

                "episode_label":
                    episode_label,

                "motif_label":
                    motif_label,

                "annotator_notes":
                    annotation_notes[
                        combination
                    ],
            }
        )

    decisions = pd.DataFrame(
        records
    )

    if len(decisions) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Se esperaban {EXPECTED_ROWS} "
            "decisiones."
        )

    return decisions


def generate_outputs(
    source: pd.DataFrame,
    decisions: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    annotated = (
        source
        .drop(
            columns=[
                "episode_label",
                "motif_label",
                "annotator_notes",
            ]
        )
        .merge(
            decisions.drop(
                columns=[
                    "decision_order"
                ]
            ),
            on="pair_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )
    )

    annotated = annotated[
        SOURCE_COLUMNS
    ]

    if (
        annotated[
            "pair_id"
        ].tolist()
        != source[
            "pair_id"
        ].tolist()
    ):
        raise RuntimeError(
            "El orden de los pares cambió "
            "al aplicar las decisiones."
        )

    decision_log = decisions.merge(
        source[
            [
                "pair_id",
                "ticker",
                "date_a",
                "title_a",
                "date_b",
                "title_b",
            ]
        ],
        on="pair_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    decision_log = decision_log[
        [
            "decision_order",
            "pair_id",
            "ticker",
            "date_a",
            "title_a",
            "date_b",
            "title_b",
            "episode_label",
            "motif_label",
            "annotator_notes",
        ]
    ]

    episode_counts = {
        str(label):
            int(count)
        for label, count in (
            annotated[
                "episode_label"
            ]
            .value_counts()
            .sort_index()
            .items()
        )
    }

    motif_counts = {
        str(label):
            int(count)
        for label, count in (
            annotated[
                "motif_label"
            ]
            .value_counts()
            .sort_index()
            .items()
        )
    }

    expected_episode_counts = {
        "DIFFERENT_EPISODE": 114,
        "SAME_EPISODE": 83,
        "UNCERTAIN": 3,
    }

    expected_motif_counts = {
        "DIFFERENT_MOTIF": 48,
        "SAME_MOTIF": 150,
        "UNCERTAIN": 2,
    }

    if (
        episode_counts
        != expected_episode_counts
    ):
        raise RuntimeError(
            "Distribución inesperada de episodios. "
            f"Esperada={expected_episode_counts}; "
            f"obtenida={episode_counts}"
        )

    if (
        motif_counts
        != expected_motif_counts
    ):
        raise RuntimeError(
            "Distribución inesperada de motivos. "
            f"Esperada={expected_motif_counts}; "
            f"obtenida={motif_counts}"
        )

    logical_rule = not (
        annotated[
            "episode_label"
        ].eq(
            "SAME_EPISODE"
        )
        & ~annotated[
            "motif_label"
        ].eq(
            "SAME_MOTIF"
        )
    ).any()

    if not logical_rule:
        raise RuntimeError(
            "La regla SAME_EPISODE → "
            "SAME_MOTIF no se cumple."
        )

    validation = {
        "rows":
            int(
                len(annotated)
            ),

        "unique_pair_ids":
            int(
                annotated[
                    "pair_id"
                ].nunique()
            ),

        "decision_log_rows":
            int(
                len(decision_log)
            ),

        "episode_counts":
            episode_counts,

        "motif_counts":
            motif_counts,

        "logical_rule_same_episode_requires_same_motif":
            logical_rule,

        "blank_episode_labels":
            int(
                annotated[
                    "episode_label"
                ]
                .eq("")
                .sum()
            ),

        "blank_motif_labels":
            int(
                annotated[
                    "motif_label"
                ]
                .eq("")
                .sum()
            ),

        "blank_notes":
            int(
                annotated[
                    "annotator_notes"
                ]
                .eq("")
                .sum()
            ),
    }

    return (
        annotated,
        decision_log,
        validation,
    )


def update_config(
    manifest: dict,
    manifest_path: Path,
    annotated_path: Path,
    decision_log_path: Path,
    report_path: Path,
) -> Path:
    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    semantic = config.setdefault(
        "semantic_calibration",
        {},
    )

    configured_run = semantic.get(
        "calibration_run_id"
    )

    if configured_run not in {
        None,
        CALIBRATION_RUN_ID,
    }:
        raise RuntimeError(
            "La configuración apunta a otro "
            "calibration_run_id: "
            f"{configured_run}"
        )

    timestamp = now_utc().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_annotation_"
            f"freeze_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        backup,
    )

    semantic.update(
        {
            "status":
                "annotation_completed_by_"
                "reproducible_code",

            "annotation_status":
                "completed",

            "calibration_run_id":
                CALIBRATION_RUN_ID,

            "annotation_method":
                "explicit_pair_id_sets_"
                "applied_by_code",

            "source_annotation_file":
                relative(
                    SOURCE_FILE
                ),

            "source_annotation_file_sha256":
                EXPECTED_SOURCE_SHA256,

            "annotated_file":
                relative(
                    annotated_path
                ),

            "annotated_file_sha256":
                manifest[
                    "outputs"
                ][
                    "annotated_file"
                ][
                    "sha256"
                ],

            "decision_log":
                relative(
                    decision_log_path
                ),

            "decision_log_sha256":
                manifest[
                    "outputs"
                ][
                    "decision_log"
                ][
                    "sha256"
                ],

            "validation_report":
                relative(
                    report_path
                ),

            "validation_report_sha256":
                manifest[
                    "outputs"
                ][
                    "validation_report"
                ][
                    "sha256"
                ],

            "annotation_manifest":
                relative(
                    manifest_path
                ),

            "annotation_manifest_status":
                "validated",

            "analysis_key_opened_during_annotation":
                False,

            "similarities_viewed_during_annotation":
                False,

            "session_gaps_viewed_during_annotation":
                False,

            "financial_data_used_during_annotation":
                False,

            "baseline_used_during_annotation":
                False,

            "post_evaluation_information_used_during_annotation":
                False,

            "episode_similarity_threshold":
                None,

            "episode_maximum_session_gap":
                None,

            "motif_similarity_threshold":
                None,
        }
    )

    config[
        "configuration_status"
    ] = (
        "semantic_annotation_completed_"
        "parameter_selection_pending"
    )

    atomic_json_write(
        CONFIG_FILE,
        config,
    )

    return backup


def main() -> None:
    started_at = now_utc()

    if FINAL_DIR.exists():
        raise FileExistsError(
            "Ya existe el directorio final de "
            "anotación reproducible: "
            f"{relative(FINAL_DIR)}. "
            "No se sobrescribió ningún resultado."
        )

    if STAGING_DIR.exists():
        backup_staging = (
            STAGING_DIR.with_name(
                STAGING_DIR.name
                + ".backup_"
                + now_utc().strftime(
                    "%Y%m%d_%H%M%S"
                )
            )
        )

        STAGING_DIR.rename(
            backup_staging
        )

        print(
            "Staging previo respaldado:",
            relative(
                backup_staging
            ),
        )

    STAGING_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    source = validate_source()

    decisions = build_decisions(
        source
    )

    (
        annotated,
        decision_log,
        validation,
    ) = generate_outputs(
        source,
        decisions,
    )

    annotated_staging = (
        STAGING_DIR
        / ANNOTATED_NAME
    )

    decision_log_staging = (
        STAGING_DIR
        / DECISION_LOG_NAME
    )

    report_staging = (
        STAGING_DIR
        / REPORT_NAME
    )

    manifest_staging = (
        STAGING_DIR
        / MANIFEST_NAME
    )

    atomic_csv_write(
        annotated_staging,
        annotated,
    )

    atomic_csv_write(
        decision_log_staging,
        decision_log,
    )

    controls = {
        "annotation_applied_by_code":
            True,

        "pair_level_decisions_embedded_in_script":
            True,

        "source_hash_verified":
            True,

        "source_file_overwritten":
            False,

        "analysis_key_opened":
            False,

        "similarities_viewed":
            False,

        "session_gaps_viewed":
            False,

        "financial_data_read":
            False,

        "financial_targets_used":
            False,

        "baseline_read":
            False,

        "baseline_errors_used":
            False,

        "post_evaluation_information_used":
            False,

        "thresholds_selected":
            False,
    }

    report = {
        "artifact":
            "episode_motif_calibration_"
            "annotation_validation_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "validated",

        "created_at_utc":
            now_utc().isoformat(),

        "validation":
            validation,

        "methodological_controls":
            controls,
    }

    atomic_json_write(
        report_staging,
        report,
    )

    final_annotated = (
        FINAL_DIR
        / ANNOTATED_NAME
    )

    final_decision_log = (
        FINAL_DIR
        / DECISION_LOG_NAME
    )

    final_report = (
        FINAL_DIR
        / REPORT_NAME
    )

    final_manifest = (
        FINAL_DIR
        / MANIFEST_NAME
    )

    manifest = {
        "artifact":
            "episode_motif_calibration_"
            "annotation_manifest_t1",

        "project_id":
            "thesis_final_t1",

        "calibration_run_id":
            CALIBRATION_RUN_ID,

        "status":
            "validated",

        "started_at_utc":
            started_at.isoformat(),

        "finished_at_utc":
            now_utc().isoformat(),

        "source": {
            "path":
                relative(
                    SOURCE_FILE
                ),

            "sha256":
                EXPECTED_SOURCE_SHA256,

            "rows":
                EXPECTED_ROWS,

            "source_remains_unmodified":
                True,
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

            "decision_representation":
                "explicit_pair_id_sets",

            "decision_count":
                int(
                    len(decisions)
                ),
        },

        "validation":
            validation,

        "outputs": {
            "annotated_file": {
                "path":
                    relative(
                        final_annotated
                    ),

                "sha256":
                    sha256_file(
                        annotated_staging
                    ),
            },

            "decision_log": {
                "path":
                    relative(
                        final_decision_log
                    ),

                "sha256":
                    sha256_file(
                        decision_log_staging
                    ),
            },

            "validation_report": {
                "path":
                    relative(
                        final_report
                    ),

                "sha256":
                    sha256_file(
                        report_staging
                    ),
            },
        },

        "methodological_controls":
            controls,
    }

    atomic_json_write(
        manifest_staging,
        manifest,
    )

    STAGING_DIR.rename(
        FINAL_DIR
    )

    backup = update_config(
        manifest=manifest,
        manifest_path=
            final_manifest,
        annotated_path=
            final_annotated,
        decision_log_path=
            final_decision_log,
        report_path=
            final_report,
    )

    print(
        "=== ANOTACIÓN DE CALIBRACIÓN T+1 "
        "GENERADA POR CÓDIGO ==="
    )

    print(
        "Calibration run:",
        CALIBRATION_RUN_ID,
    )

    print(
        "Hash de fuente verificado:",
        True,
    )

    print(
        "Filas anotadas:",
        validation[
            "rows"
        ],
    )

    print(
        "Episodios:",
        validation[
            "episode_counts"
        ],
    )

    print(
        "Motivos:",
        validation[
            "motif_counts"
        ],
    )

    print(
        "Regla SAME_EPISODE → SAME_MOTIF:",
        validation[
            "logical_rule_same_episode_requires_same_motif"
        ],
    )

    print(
        "Fuente ciega sobrescrita:",
        False,
    )

    print(
        "Clave de análisis leída:",
        False,
    )

    print(
        "Similitudes leídas:",
        False,
    )

    print(
        "Gaps leídos:",
        False,
    )

    print(
        "Datos financieros leídos:",
        False,
    )

    print(
        "Baseline leído:",
        False,
    )

    print(
        "Umbrales seleccionados:",
        False,
    )

    print(
        "Archivo anotado:",
        relative(
            final_annotated
        ),
    )

    print(
        "Log de decisiones:",
        relative(
            final_decision_log
        ),
    )

    print(
        "Reporte:",
        relative(
            final_report
        ),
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
        "OK: anotación reproducible generada "
        "sin sobrescribir la muestra ciega original."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)

        print(
            "ERROR CONTROLADO AL APLICAR "
            "LA ANOTACIÓN DE CALIBRACIÓN"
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
            "No se seleccionó ningún umbral."
        )

        print(
            "No se sobrescribió la muestra "
            "ciega original."
        )

        sys.exit(1)
