"""
auto_refresh.py -- Scheduler automatique pour TrendSensAI.

Regenere periodiquement les artefacts lus par dow.py :
  - predictions_hybrid_arima_transformer.csv (via hybrid_arima_transformer.py)
  - data/reddit_sentiment/reddit_sentiment_latest.json (via sentiment_model_loader.py)

Usage :
    python auto_refresh.py                  # Daemon : refresh quotidien a REFRESH_HOUR
    python auto_refresh.py --once           # Un seul refresh puis exit
    python auto_refresh.py --initial        # Refresh immediat puis passe en daemon
    python auto_refresh.py --only sentiment # Ne refresh que le sentiment
    python auto_refresh.py --only predictions

A lancer en parallele de Streamlit dans un second terminal. Logs dans
logs/auto_refresh.log. Statut machine-readable dans refresh_status.json
(consomme par le badge de fraicheur de dow.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# =============================================================================
# CONFIG
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.resolve()

# Utilise le meme interpreteur Python que celui qui lance ce script.
# Garantit que les scripts refresh ont acces aux memes deps (torch, fredapi...).
PYTHON_EXE = sys.executable

# Heure locale du refresh quotidien. DJIA ouvre 09:30 ET, donc 07:00 local
# donne un buffer confortable sur les fuseaux europeens.
REFRESH_HOUR = 7
REFRESH_MINUTE = 0

# Timeout par script (secondes). ARIMA + Transformer peut prendre 20-30 min,
# sentiment ~5 min. 1h est une marge large.
REFRESH_TIMEOUT_S = 3600

# Scripts a executer (dans cet ordre : le plus rapide d'abord)
REFRESH_JOBS = [
    {
        "name": "sentiment",
        "script": PROJECT_ROOT / "sentiment_model_loader.py",
        "output": PROJECT_ROOT / "data" / "reddit_sentiment" / "reddit_sentiment_latest.json",
    },
    {
        "name": "predictions",
        "script": PROJECT_ROOT / "hybrid_arima_transformer.py",
        "output": PROJECT_ROOT / "predictions_hybrid_arima_transformer.csv",
    },
]

LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "auto_refresh.log"
LOCK_FILE = LOGS_DIR / "auto_refresh.lock"
STATUS_FILE = PROJECT_ROOT / "refresh_status.json"

# =============================================================================
# LOGGING
# =============================================================================
LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("auto_refresh")


# =============================================================================
# LOCK
# =============================================================================
def _acquire_lock() -> bool:
    if LOCK_FILE.exists():
        try:
            pid = int(LOCK_FILE.read_text().strip())
            log.error(
                f"Un autre auto_refresh tourne deja (PID={pid}). "
                f"Si c'est faux, supprime {LOCK_FILE} a la main."
            )
            return False
        except (ValueError, OSError):
            log.warning(f"Lock file illisible, ecrasement : {LOCK_FILE}")
    LOCK_FILE.write_text(str(os.getpid()))
    return True


def _release_lock() -> None:
    try:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()
    except OSError:
        pass


# =============================================================================
# STATUS JSON
# =============================================================================
def _load_status() -> dict:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            log.warning("refresh_status.json illisible, reinitialise")
    return {"predictions": {}, "sentiment": {}}


def _save_status(status: dict) -> None:
    try:
        STATUS_FILE.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        log.error(f"Echec ecriture {STATUS_FILE}: {e}")


# =============================================================================
# REFRESH
# =============================================================================
def _run_job(job: dict) -> dict:
    """Lance un script Python en subprocess et retourne un dict de statut."""
    name = job["name"]
    script_path: Path = job["script"]
    output_path: Path = job["output"]

    log.info(f"--- REFRESH {name.upper()} ---")
    entry: dict = {
        "last_attempt": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
    }

    if not script_path.exists():
        log.error(f"[{name}] script introuvable : {script_path}")
        entry["status"] = "missing_script"
        return entry

    start = time.time()
    try:
        result = subprocess.run(
            [PYTHON_EXE, str(script_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=REFRESH_TIMEOUT_S,
            encoding="utf-8",
            errors="replace",
        )
        duration = time.time() - start
        if result.returncode == 0 and output_path.exists():
            entry.update(
                {
                    "status": "ok",
                    "last_success": datetime.now().isoformat(timespec="seconds"),
                    "duration_s": round(duration, 1),
                    "output_mtime": datetime.fromtimestamp(
                        output_path.stat().st_mtime
                    ).isoformat(timespec="seconds"),
                }
            )
            log.info(f"[{name}] OK en {duration:.0f}s -> {output_path.name}")
        else:
            entry.update(
                {
                    "status": "error",
                    "duration_s": round(duration, 1),
                    "returncode": result.returncode,
                    "stderr_tail": (result.stderr or "")[-500:],
                }
            )
            log.error(
                f"[{name}] ECHEC (rc={result.returncode}) apres {duration:.0f}s"
            )
            if result.stderr:
                log.error(f"  stderr (500 derniers chars) :\n{result.stderr[-500:]}")
    except subprocess.TimeoutExpired:
        entry.update({"status": "timeout", "duration_s": REFRESH_TIMEOUT_S})
        log.error(f"[{name}] TIMEOUT apres {REFRESH_TIMEOUT_S}s")
    except Exception as e:
        entry.update({"status": "exception", "error": str(e)})
        log.exception(f"[{name}] EXCEPTION : {e}")

    return entry


def refresh_all(only: str | None = None) -> None:
    """Regenere tous les artefacts (sauf si 'only' specifie un nom de job)."""
    log.info(f"=== refresh_all (only={only}) @ {datetime.now().isoformat(timespec='seconds')} ===")
    status = _load_status()
    for job in REFRESH_JOBS:
        if only and job["name"] != only:
            continue
        status[job["name"]] = _run_job(job)
        _save_status(status)
    log.info("=== refresh_all terminee ===")


def _output_age_hours(job: dict) -> float | None:
    out = job["output"]
    if not out.exists():
        return None
    return (time.time() - out.stat().st_mtime) / 3600.0


def needs_refresh(job: dict, max_age_hours: float) -> bool:
    """True si le output du job est absent ou > max_age_hours."""
    age = _output_age_hours(job)
    return age is None or age > max_age_hours


def refresh_if_stale(max_age_hours: float, only: str | None = None) -> dict:
    """
    Refresh uniquement les jobs dont le output est stale.

    Retourne un dict {job_name: 'ok'|'skipped'|'error'|'timeout'|'exception'}.
    """
    log.info(
        f"=== refresh_if_stale (max_age={max_age_hours}h, only={only}) "
        f"@ {datetime.now().isoformat(timespec='seconds')} ==="
    )
    status = _load_status()
    results: dict = {}
    for job in REFRESH_JOBS:
        name = job["name"]
        if only and name != only:
            continue
        age = _output_age_hours(job)
        if age is None:
            log.info(f"[{name}] output absent -> refresh necessaire")
            must_refresh = True
        elif age > max_age_hours:
            log.info(f"[{name}] stale ({age:.1f}h > {max_age_hours}h) -> refresh")
            must_refresh = True
        else:
            log.info(f"[{name}] frais ({age:.1f}h <= {max_age_hours}h) -> skip")
            must_refresh = False

        if must_refresh:
            entry = _run_job(job)
            status[name] = entry
            _save_status(status)
            results[name] = entry.get("status", "unknown")
        else:
            results[name] = "skipped"
    log.info(f"=== refresh_if_stale done : {results} ===")
    return results


# =============================================================================
# SCHEDULER LOOP
# =============================================================================
def _next_run_time() -> datetime:
    now = datetime.now()
    target = now.replace(hour=REFRESH_HOUR, minute=REFRESH_MINUTE, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


def daemon_loop(initial: bool = False, only: str | None = None) -> None:
    if initial:
        log.info("Refresh initial demande")
        refresh_all(only=only)
    while True:
        next_t = _next_run_time()
        sleep_s = (next_t - datetime.now()).total_seconds()
        log.info(
            f"Prochain refresh : {next_t.isoformat(timespec='seconds')} "
            f"(dans {sleep_s / 3600:.1f}h)"
        )
        # Sleep en morceaux de 60s pour permettre un Ctrl+C responsive
        while sleep_s > 0:
            chunk = min(sleep_s, 60.0)
            time.sleep(chunk)
            sleep_s -= chunk
        refresh_all(only=only)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-refresh scheduler pour TrendSensAI"
    )
    parser.add_argument("--once", action="store_true", help="Un seul refresh puis exit")
    parser.add_argument(
        "--initial", action="store_true", help="Refresh immediat puis passe en daemon"
    )
    parser.add_argument(
        "--if-stale",
        type=float,
        metavar="HOURS",
        help="Refresh uniquement si output plus vieux que HOURS heures",
    )
    parser.add_argument(
        "--only",
        choices=["sentiment", "predictions"],
        help="Ne refresh qu'un seul job",
    )
    args = parser.parse_args()

    log.info(f"auto_refresh demarre (PID={os.getpid()}, python={PYTHON_EXE})")
    log.info(f"Heure refresh quotidien : {REFRESH_HOUR:02d}:{REFRESH_MINUTE:02d}")

    if not _acquire_lock():
        sys.exit(1)
    try:
        if args.if_stale is not None:
            refresh_if_stale(max_age_hours=args.if_stale, only=args.only)
        elif args.once:
            refresh_all(only=args.only)
        else:
            daemon_loop(initial=args.initial, only=args.only)
    except KeyboardInterrupt:
        log.info("Arret utilisateur (Ctrl+C)")
    finally:
        _release_lock()
        log.info("auto_refresh stoppe")


if __name__ == "__main__":
    main()
