from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_FILE = PROJECT_ROOT / "config" / "universe.yaml"


def load_universe():
    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError(f"No existe el archivo de universo: {UNIVERSE_FILE}")

    with UNIVERSE_FILE.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_execution_config():
    universe = load_universe()
    return universe.get("execution", {})


def use_target_universe_for_pipeline():
    execution = get_execution_config()
    return bool(execution.get("use_target_universe_for_pipeline", False))


def historical_backfill_enabled():
    execution = get_execution_config()
    return bool(execution.get("enable_historical_backfill", False))


def get_max_api_calls_per_run():
    execution = get_execution_config()
    return int(execution.get("max_api_calls_per_run", 80))


def get_active_tickers():
    universe = load_universe()
    return [ticker.upper().strip() for ticker in universe.get("active_tickers", [])]


def get_target_tickers():
    universe = load_universe()
    return [ticker.upper().strip() for ticker in universe.get("target_tickers", [])]


def get_tickers():
    """
    Tickers usados por pipeline/app/validaciones.

    Mientras use_target_universe_for_pipeline = false:
        devuelve solo active_tickers.

    Cuando use_target_universe_for_pipeline = true:
        devuelve target_tickers.
    """
    if use_target_universe_for_pipeline():
        return get_target_tickers()

    return get_active_tickers()


def get_horizons():
    universe = load_universe()
    return [int(h) for h in universe.get("project", {}).get("horizons", [1, 3, 5, 7])]


def get_company_aliases(scope="pipeline"):
    """
    scope:
      - "pipeline": aliases de los tickers activos del pipeline
      - "target": aliases de las 10 acciones objetivo
      - "all": aliases de todos los tickers definidos
    """
    universe = load_universe()

    if scope == "target":
        allowed_tickers = set(get_target_tickers())
    elif scope == "all":
        allowed_tickers = None
    else:
        allowed_tickers = set(get_tickers())

    result = {}

    for item in universe.get("tickers", []):
        ticker = item["ticker"].upper().strip()

        if allowed_tickers is not None and ticker not in allowed_tickers:
            continue

        company = item.get("company", "")
        aliases = item.get("aliases", [])
        result[ticker] = list(dict.fromkeys([ticker, company] + aliases))

    return result



def get_company_relevance_terms(scope="pipeline"):
    """
    Devuelve términos curados para filtrar y clasificar noticias por empresa.

    A diferencia de aliases, evita términos demasiado genéricos que pueden
    generar falsos positivos al activar el universo completo.
    """
    universe = load_universe()

    if scope == "target":
        allowed_tickers = get_target_tickers()
    elif scope == "all":
        allowed_tickers = list(
            get_company_aliases(scope="all").keys()
        )
    else:
        allowed_tickers = get_tickers()

    configured = universe.get("news_relevance_terms", {})
    fallback_aliases = get_company_aliases(scope="all")
    result = {}

    for ticker in allowed_tickers:
        raw_terms = configured.get(
            ticker,
            fallback_aliases.get(ticker, [ticker]),
        )

        values = [ticker] + list(raw_terms)
        cleaned = []
        seen = set()

        for value in values:
            term = str(value).strip()
            key = term.casefold()

            if not term or key in seen:
                continue

            seen.add(key)
            cleaned.append(term)

        result[ticker] = cleaned

    return result

def get_historical_start_date():
    universe = load_universe()
    return universe.get("project", {}).get("historical_start_date", "2021-01-01")
