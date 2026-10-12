from argparse import ArgumentParser
from datetime import date, timedelta
from pathlib import Path
import sys

import pandas as pd
import yaml
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.universe import (
    get_historical_start_date,
    get_target_tickers,
    get_tickers,
)


STANDARD_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
]



def parse_args():
    parser = ArgumentParser(
        description=(
            "Descarga incremental o histórica de precios "
            "para el universo configurado."
        )
    )

    parser.add_argument(
        "--target-universe",
        action="store_true",
        help=(
            "Usa los diez target_tickers sin modificar "
            "la bandera global del pipeline."
        ),
    )

    parser.add_argument(
        "--historical-backfill",
        action="store_true",
        help=(
            "Fuerza la descarga desde historical_start_date "
            "para todos los tickers seleccionados."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Muestra el plan sin llamar a Yahoo Finance "
            "ni escribir archivos."
        ),
    )

    return parser.parse_args()

def load_config(
    config_path: Path = PROJECT_ROOT / "config/config.yaml",
) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe el archivo de configuración: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def clean_yfinance_columns(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normaliza columnas descargadas de yfinance.

    Maneja columnas simples y columnas MultiIndex.
    """
    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            "_".join(
                str(level)
                for level in column
                if str(level).strip()
            )
            for column in data.columns
        ]

    data = data.reset_index()

    data.columns = [
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace(".", "")
        for column in data.columns
    ]

    return data


def find_column(
    data: pd.DataFrame,
    possible_names: list[str],
) -> str:
    """
    Encuentra una columna aunque yfinance incluya el ticker
    como sufijo o modifique ligeramente el nombre.
    """
    columns = list(data.columns)

    for name in possible_names:
        if name in columns:
            return name

    for name in possible_names:
        prefix = f"{name}_"
        matches = [
            column
            for column in columns
            if column.startswith(prefix)
        ]

        if matches:
            return matches[0]

    for name in possible_names:
        suffix = f"_{name}"
        matches = [
            column
            for column in columns
            if column.endswith(suffix)
        ]

        if matches:
            return matches[0]

    for name in possible_names:
        matches = [
            column
            for column in columns
            if name in column
        ]

        if matches:
            return matches[0]

    raise KeyError(
        f"No se encontró ninguna columna equivalente a "
        f"{possible_names}. Columnas disponibles: {columns}"
    )


def normalize_price_frame(
    data: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """
    Normaliza un archivo de precios existente o recién descargado.
    """
    ticker = str(ticker).upper().strip()

    if data is None or data.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    normalized = data.copy()

    normalized.columns = [
        str(column).strip().lower()
        for column in normalized.columns
    ]

    if "ticker" not in normalized.columns:
        normalized["ticker"] = ticker

    if "date" not in normalized.columns:
        raise KeyError(
            f"El dataset de {ticker} no contiene la columna date."
        )

    if (
        "adjusted_close" not in normalized.columns
        and "close" in normalized.columns
    ):
        normalized["adjusted_close"] = normalized["close"]

    missing_columns = [
        column
        for column in STANDARD_COLUMNS
        if column not in normalized.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Faltan columnas obligatorias para {ticker}: "
            f"{missing_columns}"
        )

    normalized["ticker"] = (
        normalized["ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    normalized["date"] = pd.to_datetime(
        normalized["date"],
        errors="coerce",
    ).dt.normalize()

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
    ]

    for column in numeric_columns:
        normalized[column] = pd.to_numeric(
            normalized[column],
            errors="coerce",
        )

    normalized = normalized[
        normalized["ticker"].eq(ticker)
    ].copy()

    normalized = normalized.dropna(
        subset=["date", "close"],
    )

    normalized = normalized[STANDARD_COLUMNS]

    normalized = (
        normalized
        .drop_duplicates(
            subset=["ticker", "date"],
            keep="last",
        )
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )

    return normalized


def load_existing_prices(
    output_file: Path,
    ticker: str,
) -> pd.DataFrame:
    if not output_file.exists():
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    existing = pd.read_csv(output_file)

    return normalize_price_frame(
        existing,
        ticker,
    )


def get_download_start_date(
    existing: pd.DataFrame,
    historical_start_date: str,
    force_full_history: bool = False,
) -> str:
    """
    Para un ticker nuevo usa el inicio histórico.

    En modo histórico fuerza el inicio configurado para todos
    los tickers, aunque ya tengan datos locales.

    En modo incremental comienza el día posterior a la última
    fecha almacenada.
    """
    historical_start = pd.Timestamp(
        historical_start_date
    ).date().isoformat()

    if force_full_history:
        return historical_start

    if existing.empty:
        return historical_start

    latest_date = pd.to_datetime(
        existing["date"],
        errors="coerce",
    ).max()

    if pd.isna(latest_date):
        return historical_start

    return (
        latest_date.normalize()
        + pd.Timedelta(days=1)
    ).date().isoformat()


def download_prices(
    ticker: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Descarga precios desde Yahoo Finance.

    end_date es exclusiva para yfinance.
    """
    ticker = str(ticker).upper().strip()

    if pd.Timestamp(start_date) >= pd.Timestamp(end_date):
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data is None or data.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    data = clean_yfinance_columns(data)

    date_col = find_column(
        data,
        ["date", "datetime", "index"],
    )

    open_col = find_column(data, ["open"])
    high_col = find_column(data, ["high"])
    low_col = find_column(data, ["low"])
    close_col = find_column(data, ["close"])
    volume_col = find_column(data, ["volume"])

    try:
        adjusted_close_col = find_column(
            data,
            ["adj_close", "adjusted_close"],
        )
    except KeyError:
        adjusted_close_col = close_col

    clean_data = pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.to_datetime(
                data[date_col],
                errors="coerce",
            ),
            "open": data[open_col],
            "high": data[high_col],
            "low": data[low_col],
            "close": data[close_col],
            "adjusted_close": data[adjusted_close_col],
            "volume": data[volume_col],
        }
    )

    return normalize_price_frame(
        clean_data,
        ticker,
    )


def merge_price_frames(
    existing: pd.DataFrame,
    downloaded: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    frames = [
        frame
        for frame in [existing, downloaded]
        if frame is not None and not frame.empty
    ]

    if not frames:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    merged = pd.concat(
        frames,
        ignore_index=True,
    )

    return normalize_price_frame(
        merged,
        ticker,
    )


def atomic_write_csv(
    data: pd.DataFrame,
    output_file: Path,
) -> None:
    """
    Escribe primero un archivo temporal y después sustituye
    el archivo final para evitar archivos incompletos.
    """
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = output_file.with_name(
        f"{output_file.name}.tmp"
    )

    data.to_csv(
        temporary_file,
        index=False,
    )

    temporary_file.replace(output_file)


def main() -> None:
    args = parse_args()
    config = load_config()

    if args.target_universe:
        tickers = get_target_tickers()
        universe_mode = "target_universe"
    else:
        tickers = get_tickers()
        universe_mode = "pipeline_universe"

    historical_start_date = get_historical_start_date()

    raw_path_value = config.get(
        "paths",
        {},
    ).get("raw_data")

    if not raw_path_value:
        raise KeyError(
            "No se encontró paths.raw_data en config/config.yaml"
        )

    raw_path = Path(raw_path_value)

    if not raw_path.is_absolute():
        raw_path = PROJECT_ROOT / raw_path

    raw_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    download_end_date = (
        date.today()
        + timedelta(days=1)
    ).isoformat()

    print("=== DESCARGA CONTROLADA DE PRECIOS ===")
    print("Project root:", PROJECT_ROOT)
    print("Modo de universo:", universe_mode)
    print("Tickers seleccionados:", tickers)
    print("Fecha histórica inicial:", historical_start_date)
    print(
        "Modo histórico completo:",
        args.historical_backfill,
    )
    print("Dry run:", args.dry_run)
    print(
        "Fecha final solicitada:",
        download_end_date,
        "(exclusiva)",
    )
    print("Directorio raw:", raw_path)
    print("")

    available_frames = []
    failures = []
    missing_without_data = []

    for ticker in tickers:
        ticker = str(ticker).upper().strip()

        output_file = raw_path / f"{ticker}_prices_raw.csv"

        print("=" * 80)
        print("Ticker:", ticker)
        print("Archivo:", output_file)

        try:
            existing = load_existing_prices(
                output_file,
                ticker,
            )
        except Exception as exc:
            failures.append(
                f"{ticker}: no se pudo leer el archivo existente: {exc}"
            )

            print(
                "ERROR: no se pudo validar el archivo existente."
            )
            print("Detalle:", exc)
            print(
                "El archivo no será sobrescrito."
            )
            continue

        if existing.empty:
            print("Filas existentes: 0")
            print("Última fecha existente: no disponible")
        else:
            print("Filas existentes:", len(existing))
            print(
                "Última fecha existente:",
                existing["date"].max().date(),
            )

        start_date = get_download_start_date(
            existing,
            historical_start_date,
            force_full_history=args.historical_backfill,
        )

        print("Fecha inicial de descarga:", start_date)

        if args.dry_run:
            print(
                "DRY RUN: no se descargará ni escribirá este ticker."
            )
            continue

        downloaded = pd.DataFrame(
            columns=STANDARD_COLUMNS
        )

        try:
            downloaded = download_prices(
                ticker=ticker,
                start_date=start_date,
                end_date=download_end_date,
            )

            print(
                "Filas nuevas descargadas:",
                len(downloaded),
            )

        except Exception as exc:
            failures.append(
                f"{ticker}: fallo en Yahoo Finance: {exc}"
            )

            print(
                "ERROR durante la descarga desde Yahoo Finance."
            )
            print("Detalle:", exc)
            print(
                "Se conservarán los datos existentes."
            )

        merged = merge_price_frames(
            existing=existing,
            downloaded=downloaded,
            ticker=ticker,
        )

        if merged.empty:
            missing_without_data.append(ticker)

            print(
                "ERROR: no existen datos válidos para este ticker."
            )
            print(
                "No se creará ni sobrescribirá su archivo."
            )
            continue

        if downloaded.empty:
            print(
                "Sin fechas nuevas. Se conserva el archivo existente."
            )
        else:
            atomic_write_csv(
                merged,
                output_file,
            )

            print(
                "Archivo actualizado de forma segura:",
                output_file,
            )

        print("Filas finales:", len(merged))
        print(
            "Rango final:",
            merged["date"].min().date(),
            "->",
            merged["date"].max().date(),
        )

        available_frames.append(merged)

    if args.dry_run:
        print("")
        print("=" * 80)
        print("RESUMEN DEL PLAN")
        print("=" * 80)
        print("Tickers planificados:", len(tickers))
        print("Inicio histórico:", historical_start_date)
        print("No se llamó a Yahoo Finance.")
        print("No se modificó ningún archivo.")
        print("Proceso dry-run terminado correctamente.")
        return

    print("")
    print("=" * 80)
    print("CONSTRUCCIÓN DEL ARCHIVO COMBINADO")
    print("=" * 80)

    if missing_without_data:
        print(
            "No se actualizará prices_raw.csv porque faltan "
            "datos completos para:",
            missing_without_data,
        )
    elif len(available_frames) != len(tickers):
        print(
            "No se actualizará prices_raw.csv porque no se "
            "pudieron validar todos los tickers activos."
        )
    else:
        combined = pd.concat(
            available_frames,
            ignore_index=True,
        )

        combined = (
            combined
            .drop_duplicates(
                subset=["ticker", "date"],
                keep="last",
            )
            .sort_values(["ticker", "date"])
            .reset_index(drop=True)
        )

        combined_file = raw_path / "prices_raw.csv"

        atomic_write_csv(
            combined,
            combined_file,
        )

        print(
            "Archivo combinado actualizado:",
            combined_file,
        )
        print("Filas totales:", len(combined))
        print(
            "Tickers incluidos:",
            sorted(combined["ticker"].unique()),
        )
        print(
            "Rango combinado:",
            combined["date"].min().date(),
            "->",
            combined["date"].max().date(),
        )

    if failures:
        print("")
        print("ADVERTENCIAS O ERRORES DE DESCARGA:")

        for failure in failures:
            print("-", failure)

        print(
            "Los archivos válidos existentes fueron preservados."
        )
        raise SystemExit(1)

    if missing_without_data:
        raise SystemExit(1)

    print("")
    print("Proceso terminado correctamente.")


if __name__ == "__main__":
    main()
