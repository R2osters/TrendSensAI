"""
launch_trendsensai.py -- Point d'entree unique pour TrendSensAI.

Zero intervention manuelle requise :

    1. Verifie la fraicheur de predictions_hybrid_arima_transformer.csv
       et de reddit_sentiment_latest.json.
    2. Si l'un des deux est plus vieux que MAX_AGE_HOURS (defaut 24h),
       le regenere automatiquement en appelant auto_refresh.refresh_if_stale().
       Sinon, saute le refresh (gain de temps au relancement).
    3. Demarre Streamlit, qui ouvre automatiquement le navigateur sur
       http://localhost:8501 avec des donnees garanties fraiches.

Usage :
    python launch_trendsensai.py                # Seuil 24h (defaut)
    python launch_trendsensai.py --max-age 6    # Refresh si > 6h
    python launch_trendsensai.py --max-age 0    # Force le refresh systematique
    python launch_trendsensai.py --no-refresh   # Skip totalement le refresh

Ou double-clique sur run.bat.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()

DEFAULT_MAX_AGE_HOURS = 24.0
STREAMLIT_APP = "dow.py"

# Dependances imperatives pour le refresh (sentiment + predictions)
REQUIRED_MODULES = ["torch", "fredapi", "pmdarima", "statsmodels", "transformers"]


def _python_has_modules(python_exe: str, modules: list[str], timeout: int = 90) -> bool:
    """
    Retourne True si tous les modules sont importables par python_exe.

    Note : le timeout est genereux (90s) car le premier `import torch` a
    froid sur Windows charge ~1.5 GB de DLLs CUDA et peut prendre 15-60s.
    """
    probe = "; ".join(f"import {m}" for m in modules)
    try:
        r = subprocess.run(
            [python_exe, "-c", probe],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _find_python_with_torch() -> str | None:
    """
    Cherche un interpreteur Python qui a toutes les deps necessaires.

    Verifie d'abord sys.executable, puis les chemins anaconda connus,
    puis scan des envs conda, puis `python` en PATH.
    """
    candidates: list[str] = [sys.executable]

    # Chemins anaconda hardcodes (priorite haute pour ce poste)
    anaconda_root = Path.home() / "anaconda3"
    candidates.append(str(anaconda_root / "python.exe"))
    # Envs conda eventuelles
    envs_dir = anaconda_root / "envs"
    if envs_dir.exists():
        candidates.extend(glob.glob(str(envs_dir / "*" / "python.exe")))

    # Miniconda fallback
    miniconda = Path.home() / "miniconda3" / "python.exe"
    candidates.append(str(miniconda))

    # `python` en PATH en dernier recours
    candidates.append("python")

    # Deduplication en preservant l'ordre
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        c_norm = os.path.normcase(os.path.abspath(c)) if os.path.sep in c else c
        if c_norm not in seen:
            seen.add(c_norm)
            unique.append(c)

    for cand in unique:
        if os.path.sep in cand and not os.path.exists(cand):
            continue
        if _python_has_modules(cand, REQUIRED_MODULES):
            return cand
    return None


def _ensure_good_python() -> None:
    """
    Verifie que l'interpreteur courant a toutes les deps. Sinon, cherche un
    autre Python qui convient et se relance avec via os.execv (remplace le
    process courant). Si rien ne marche, sort en erreur explicite.
    """
    if _python_has_modules(sys.executable, REQUIRED_MODULES):
        return

    print()
    print("  [ATTENTION] L'interpreteur Python courant ne contient pas toutes")
    print(f"  les dependances necessaires ({', '.join(REQUIRED_MODULES)}).")
    print(f"  Python courant : {sys.executable}")
    print("  Recherche d'un Python alternatif (chaque test peut prendre")
    print("   jusqu'a 60s a cause du chargement CUDA de torch)...")
    sys.stdout.flush()

    good = _find_python_with_torch()
    if good is None:
        print()
        print("  ERREUR : aucun Python avec les bonnes dependances n'a ete trouve.")
        print("  Installe les modules manquants avec :")
        print(f"    {sys.executable} -m pip install torch fredapi pmdarima statsmodels transformers")
        print("  ou lance directement via run.bat (qui utilise Anaconda).")
        sys.exit(1)

    print(f"  [OK] Python trouve : {good}")
    print("  Relancement du launcher avec cet interpreteur...")
    print()
    sys.stdout.flush()
    # Sur Windows, subprocess.run + exit est plus fiable qu'os.execv
    # (qui a des quirks de redirection stdout/stderr avec cmd.exe)
    try:
        result = subprocess.run(
            [good, str(Path(__file__).resolve())] + sys.argv[1:],
            cwd=str(PROJECT_ROOT),
        )
        sys.exit(result.returncode)
    except KeyboardInterrupt:
        sys.exit(130)


# Verification AVANT d'importer auto_refresh (qui peut toucher a torch via ses scripts)
_ensure_good_python()

sys.path.insert(0, str(PROJECT_ROOT))
import auto_refresh  # noqa: E402


def banner(msg: str) -> None:
    bar = "=" * 74
    print()
    print(bar)
    print(f"  {msg}")
    print(bar)
    sys.stdout.flush()


def print_status_line(job_name: str, status: str) -> None:
    icons = {
        "ok": "[OK]      ",
        "skipped": "[frais]   ",
        "error": "[ECHEC]   ",
        "timeout": "[TIMEOUT] ",
        "exception": "[CRASH]   ",
        "missing_script": "[MANQUE]  ",
    }
    icon = icons.get(status, "[????]    ")
    print(f"  {icon} {job_name}: {status}")


def check_freshness_summary() -> None:
    """Affiche un tableau de l'etat actuel des artefacts avant refresh."""
    print("  Etat actuel des artefacts :")
    for job in auto_refresh.REFRESH_JOBS:
        age = auto_refresh._output_age_hours(job)
        if age is None:
            age_str = "absent"
        elif age < 24:
            age_str = f"{age:.1f}h"
        else:
            age_str = f"{age/24:.1f}j"
        out_name = job["output"].name
        print(f"    - {job['name']:12s} : {age_str:12s}  ({out_name})")
    sys.stdout.flush()


def launch_streamlit() -> int:
    """Lance Streamlit avec le meme interpreteur Python. Retourne le code de sortie."""
    banner(f"Demarrage de Streamlit ({STREAMLIT_APP})")
    print("  Le navigateur va s'ouvrir sur http://localhost:8501")
    print("  Ctrl+C dans ce terminal pour arreter l'application")
    print()
    sys.stdout.flush()

    cmd = [sys.executable, "-m", "streamlit", "run", STREAMLIT_APP]
    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        return result.returncode
    except KeyboardInterrupt:
        print("\n  Arret Streamlit (Ctrl+C)")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launcher automatique TrendSensAI (refresh + Streamlit)"
    )
    parser.add_argument(
        "--max-age",
        type=float,
        default=DEFAULT_MAX_AGE_HOURS,
        help=f"Age max tolere en heures (defaut: {DEFAULT_MAX_AGE_HOURS})",
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Saute completement le refresh et lance Streamlit directement",
    )
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    banner("TrendSensAI - Launcher automatique")
    print(f"  Python       : {sys.executable}")
    print(f"  Projet       : {PROJECT_ROOT}")
    if args.no_refresh:
        print("  Mode refresh : desactive (--no-refresh)")
    else:
        print(f"  Seuil age    : {args.max_age}h")
    print()
    check_freshness_summary()

    if not args.no_refresh:
        banner(f"Verification fraicheur (refresh si > {args.max_age}h)")
        try:
            results = auto_refresh.refresh_if_stale(max_age_hours=args.max_age)
        except KeyboardInterrupt:
            print("\n  Refresh interrompu (Ctrl+C). Abandon.")
            return 130
        except Exception as e:
            print(f"\n  Refresh a leve une exception : {e}")
            print("  Lancement de Streamlit quand meme avec les donnees existantes.")
            results = {}

        print()
        print("  Resume :")
        for name, status in results.items():
            print_status_line(name, status)
        print()

        errors = [n for n, s in results.items() if s in ("error", "timeout", "exception", "missing_script")]
        if errors:
            print(f"  ATTENTION : {len(errors)} job(s) en erreur : {', '.join(errors)}")
            print(f"  Voir logs/auto_refresh.log pour le detail")
            print(f"  Streamlit va quand meme demarrer avec les donnees precedentes.")
            print()

    return launch_streamlit()


if __name__ == "__main__":
    sys.exit(main())
