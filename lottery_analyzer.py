"""
Lottery Statistical Analyzer & Combinations Generator
======================================================
Module d'analyse statistique de tirages de loterie (Loto, EuroMillions, etc.)
et de génération de grilles selon plusieurs stratégies mathématiques.

Auteur : Expert Data Science & Python
Licence : MIT
"""

from __future__ import annotations

import argparse
import csv
import itertools
import logging
import math
import re
import secrets
import sys
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =====================================================================
# 0. AVERTISSEMENT SCIENTIFIQUE ET UTILITAIRES MATHÉMATIQUES
# =====================================================================

MATHEMATICAL_DISCLAIMER = """
========================================================================================
                          AVERTISSEMENT SCIENTIFIQUE ET LÉGAL
========================================================================================
1. INDÉPENDANCE STOCHASTIQUE :
   Les jeux de tirage (Loto, EuroMillions) sont des processus stochastiques à tirages
   indépendants et sans mémoire (tirages sans remise identiquement distribués).
   Chaque combinaison équiprobable possède rigoureusement la même probabilité théorique
   d'apparaître lors du prochain tirage, quel que soit l'historique passé.

2. SOPHISME DU JOUEUR (GAMBLER'S FALLACY) :
   Considérer qu'un numéro a "plus de chances" de sortir parce qu'il est "en retard"
   ou qu'il est "chaud" relève d'une illusion cognitive. La loi des grands nombres
   garantit une convergence asymptotique des fréquences, mais n'exerce aucune force
   corrective à court terme.

3. AUCUNE GARANTIE DE GAIN :
   Ces stratégies mathématiques et statistiques sont fournies à des fins d'analyse,
   d'optimisation de couverture et de modélisation ludique. Aucune méthode au monde ne
   peut modifier l'espérance mathématique de gain d'un jeu de hasard pur, qui reste
   strictement négative.
========================================================================================
"""


def _configure_console_utf8() -> None:
    """Configure la sortie console en UTF-8 sous Windows (uniquement en mode CLI)."""
    if sys.platform.startswith("win"):
        for stream in (sys.stdout, sys.stderr):
            try:
                encoding = getattr(stream, "encoding", None)
                if encoding and encoding.lower() != "utf-8" and hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _strip_accents_lower(text: str) -> str:
    """Normalise une chaîne en minuscules sans accents pour la détection de colonnes."""
    normalized = unicodedata.normalize("NFKD", str(text).strip())
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return without_accents.lower()


def _pluralize(count: int, singular: str, plural: Optional[str] = None) -> str:
    """Retourne la forme singulier/pluriel française appropriée."""
    word = singular if abs(count) <= 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def _chi2_survival_function(chi2_stat: float, df: int) -> float:
    """
    Calcule la fonction de survie (p-value) P(X >= chi2_stat) pour une loi du Chi-2
    à `df` degrés de liberté via la fonction gamma incomplète régularisée Q(df/2, x/2).
    Implémentation exacte en Python pur (séries + fraction continue de Lentz).
    """
    if df <= 0:
        return 1.0
    if chi2_stat <= 0.0:
        return 1.0

    a = 0.5 * df
    x = 0.5 * chi2_stat
    eps = 1e-14
    max_iter = 500

    log_prefactor = -x + a * math.log(x) - math.lgamma(a)

    if x < a + 1.0:
        # Développement en série pour P(a, x), puis Q(a, x) = 1 - P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_iter):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        p_lower = total * math.exp(log_prefactor)
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Fraction continue modifiée de Lentz pour Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, max_iter + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    q_upper = math.exp(log_prefactor) * h
    return max(0.0, min(1.0, q_upper))


# =====================================================================
# 1. CONFIGURATION DES RÈGLES DE JEU (POO)
# =====================================================================

@dataclass(frozen=True)
class GameConfig:
    """Configuration validée des règles d'un jeu de loterie."""
    name: str
    main_count: int               # Nombre de numéros principaux à tirer (ex: 5)
    main_min: int                 # Numéro minimum (ex: 1)
    main_max: int                 # Numéro maximum (ex: 49)
    bonus_count: int = 0          # Nombre de numéros bonus/chance/étoiles (ex: 1 ou 2)
    bonus_min: int = 1
    bonus_max: int = 10
    bonus_label: str = "Bonus"    # "Chance", "Étoile", etc.

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Le nom du jeu ne peut pas être vide.")
        if self.main_min >= self.main_max:
            raise ValueError(
                f"Plage principale invalide : main_min ({self.main_min}) doit être < main_max ({self.main_max})."
            )
        main_pool_size = self.main_max - self.main_min + 1
        if self.main_count < 1 or self.main_count > main_pool_size:
            raise ValueError(
                f"main_count ({self.main_count}) doit être compris entre 1 et {main_pool_size}."
            )
        if self.bonus_count < 0:
            raise ValueError(f"bonus_count ({self.bonus_count}) ne peut pas être négatif.")
        if self.bonus_count > 0:
            if self.bonus_min > self.bonus_max:
                raise ValueError(
                    f"Plage bonus invalide : bonus_min ({self.bonus_min}) > bonus_max ({self.bonus_max})."
                )
            bonus_pool_size = self.bonus_max - self.bonus_min + 1
            if self.bonus_count > bonus_pool_size:
                raise ValueError(
                    f"bonus_count ({self.bonus_count}) dépasse la taille de la plage bonus ({bonus_pool_size})."
                )

    @property
    def main_range(self) -> range:
        return range(self.main_min, self.main_max + 1)

    @property
    def bonus_range(self) -> range:
        if self.bonus_count == 0:
            return range(0)
        return range(self.bonus_min, self.bonus_max + 1)

    @property
    def main_pool_size(self) -> int:
        return self.main_max - self.main_min + 1

    @property
    def bonus_pool_size(self) -> int:
        return (self.bonus_max - self.bonus_min + 1) if self.bonus_count > 0 else 0

    @property
    def low_threshold(self) -> int:
        """Seuil inclusif séparant les numéros bas (<= seuil) des numéros hauts (> seuil)."""
        return (self.main_min + self.main_max) // 2

    @property
    def theoretical_expected_sum(self) -> float:
        """Espérance mathématique de la somme des numéros principaux."""
        mu_single = (self.main_min + self.main_max) / 2.0
        return self.main_count * mu_single

    @property
    def theoretical_std_sum(self) -> float:
        """Écart-type théorique de la somme pour un tirage sans remise."""
        n_total = self.main_pool_size
        k = self.main_count
        if n_total <= 1 or k >= n_total:
            return 0.0
        var_single = (n_total**2 - 1) / 12.0
        # Correction de population finie (tirage sans remise)
        var_sum = k * var_single * ((n_total - k) / (n_total - 1))
        return math.sqrt(var_sum)


# Configurations prédéfinies
PRESET_GAMES: Dict[str, GameConfig] = {
    "loto": GameConfig(
        name="Loto Français (FDJ)",
        main_count=5,
        main_min=1,
        main_max=49,
        bonus_count=1,
        bonus_min=1,
        bonus_max=10,
        bonus_label="Chance",
    ),
    "euromillions": GameConfig(
        name="EuroMillions",
        main_count=5,
        main_min=1,
        main_max=50,
        bonus_count=2,
        bonus_min=1,
        bonus_max=12,
        bonus_label="Étoile",
    ),
    "mini_loto": GameConfig(
        name="Mini Loto (Test)",
        main_count=5,
        main_min=1,
        main_max=25,
        bonus_count=1,
        bonus_min=1,
        bonus_max=5,
        bonus_label="Bonus",
    ),
}


# =====================================================================
# 2. CHARGEMENT & PARSING DES DONNÉES (POO)
# =====================================================================

@dataclass(frozen=True)
class LoadReport:
    """Rapport d'intégrité produit lors du chargement d'un historique."""
    raw_rows: int
    valid_rows: int
    dropped_rows: int
    has_date_col: bool
    has_bonus_cols: bool


class LotteryDataLoader:
    """
    Gestionnaire d'importation, de validation et de normalisation des fichiers CSV.
    Prend en charge les formats FDJ officiels (dates DD/MM/YYYY ou YYYYMMDD),
    fichiers personnalisés, séparateurs variables et détection automatique de colonnes.
    """

    def __init__(self, config: GameConfig, min_draws: int = 5):
        if min_draws < 1:
            raise ValueError("min_draws doit être >= 1.")
        self.config = config
        self.min_draws = min_draws
        self.last_report: Optional[LoadReport] = None

    def detect_separator(self, filepath: Path) -> str:
        """Détecte automatiquement le séparateur CSV (, ; \\t |)."""
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            sample = f.read(4096)
        if not sample.strip():
            return ";"
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            return dialect.delimiter
        except csv.Error:
            # FDJ utilise majoritairement le point-virgule
            if ";" in sample:
                return ";"
            if "\t" in sample:
                return "\t"
            return ","

    def _parse_dates(self, series: pd.Series) -> pd.Series:
        """
        Parse intelligemment les dates courantes (DD/MM/YYYY, YYYY-MM-DD, YYYYMMDD entier FDJ)
        sans tomber dans le piège pandas des entiers interprétés comme nanosecondes.
        """
        str_series = series.astype(str).str.strip()
        non_empty = str_series[str_series.ne("") & str_series.ne("nan") & str_series.ne("None")]
        if non_empty.empty:
            return pd.Series(pd.NaT, index=series.index)

        # Format entier compact FDJ : YYYYMMDD (ex: 20241109 ou 20241109.0)
        compact_clean = str_series.str.replace(r"\.0$", "", regex=True)
        non_empty_compact = compact_clean[non_empty.index]
        if non_empty_compact.str.fullmatch(r"\d{8}").mean() >= 0.8:
            return pd.to_datetime(compact_clean, format="%Y%m%d", errors="coerce")

        # Format ISO : YYYY-MM-DD ou YYYY/MM/DD
        if non_empty.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() >= 0.8:
            return pd.to_datetime(str_series, format="mixed", dayfirst=False, errors="coerce")

        # Format européen / FDJ standard : DD/MM/YYYY
        if non_empty.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}").mean() >= 0.8:
            return pd.to_datetime(str_series, format="%d/%m/%Y", errors="coerce")

        return pd.to_datetime(str_series, format="mixed", dayfirst=True, errors="coerce")

    def load_csv(
        self,
        filepath: str | Path,
        main_cols: Optional[List[str]] = None,
        bonus_cols: Optional[List[str]] = None,
        date_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Charge et valide le CSV d'historique des tirages.
        Retourne un DataFrame normalisé contenant :
        ['draw_date', 'num_1', ..., 'num_k', ('bonus_1', ...)]
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Le fichier d'historique spécifié est introuvable : {path.resolve()}")

        sep = self.detect_separator(path)
        df: Optional[pd.DataFrame] = None
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(
                    path,
                    sep=sep,
                    encoding=encoding,
                    low_memory=False,
                    on_bad_lines="skip",
                )
                break
            except UnicodeDecodeError as exc:
                last_err = exc
            except pd.errors.EmptyDataError as exc:
                raise ValueError(f"Le fichier CSV est vide : {path.name}") from exc

        if df is None:
            raise ValueError(f"Impossible de décoder le fichier CSV '{path.name}' : {last_err}")
        if df.empty:
            raise ValueError(f"Le fichier CSV est vide : {path.name}")

        return self.normalize_dataframe(df, main_cols=main_cols, bonus_cols=bonus_cols, date_col=date_col)

    def normalize_dataframe(
        self,
        df: pd.DataFrame,
        main_cols: Optional[List[str]] = None,
        bonus_cols: Optional[List[str]] = None,
        date_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Identifie, valide (bornes, entiers stricts, unicité par tirage) et normalise les colonnes."""
        if df.empty:
            raise ValueError("Le DataFrame d'historique est vide.")

        raw_rows = len(df)
        clean_df = pd.DataFrame(index=df.index)
        col_norm_map = {_strip_accents_lower(c): c for c in df.columns}

        # 1. Détection et parsing de la colonne de date
        date_candidates = ("date_de_tirage", "date", "date_tirage", "draw_date", "datetirage")
        resolved_date_col: Optional[str] = None
        if date_col is not None:
            if date_col not in df.columns:
                raise KeyError(f"Colonne de date spécifiée absente du CSV : '{date_col}'")
            resolved_date_col = date_col
        else:
            for cand in date_candidates:
                if cand in col_norm_map:
                    resolved_date_col = col_norm_map[cand]
                    break

        has_valid_dates = False
        if resolved_date_col is not None:
            parsed_dates = self._parse_dates(df[resolved_date_col])
            if parsed_dates.notna().any():
                clean_df["draw_date"] = parsed_dates
                has_valid_dates = True
            else:
                logger.warning(
                    "La colonne de date '%s' n'a pu être parsée ; ordre des lignes conservé.",
                    resolved_date_col,
                )

        if not has_valid_dates:
            clean_df["draw_date"] = pd.date_range(end=pd.Timestamp.today().normalize(), periods=raw_rows, freq="3D")

        # 2. Détection des colonnes bonus (avant fallback numérique principal pour éviter confusion)
        resolved_bonus_cols: List[str] = []
        if self.config.bonus_count > 0:
            if bonus_cols is not None:
                if len(bonus_cols) != self.config.bonus_count:
                    raise ValueError(
                        f"Nombre de colonnes bonus fourni ({len(bonus_cols)}) différent de "
                        f"bonus_count ({self.config.bonus_count})."
                    )
                for col in bonus_cols:
                    if col not in df.columns:
                        raise KeyError(f"Colonne bonus spécifiée absente : '{col}'")
                    resolved_bonus_cols.append(col)
            else:
                bonus_patterns = [
                    ["numero_chance"] if self.config.bonus_count == 1 else [],
                    ["num_chance"] if self.config.bonus_count == 1 else [],
                    ["boule_chance"] if self.config.bonus_count == 1 else [],
                    ["chance"] if self.config.bonus_count == 1 else [],
                    [f"etoile_{i}" for i in range(1, self.config.bonus_count + 1)],
                    [f"etoile{i}" for i in range(1, self.config.bonus_count + 1)],
                    [f"star_{i}" for i in range(1, self.config.bonus_count + 1)],
                    [f"bonus_{i}" for i in range(1, self.config.bonus_count + 1)],
                    [f"bonus{i}" for i in range(1, self.config.bonus_count + 1)],
                ]
                for pat in bonus_patterns:
                    if pat and all(p in col_norm_map for p in pat):
                        resolved_bonus_cols = [col_norm_map[p] for p in pat]
                        break

                if not resolved_bonus_cols:
                    logger.warning(
                        "Aucune colonne bonus (%s) détectée dans le fichier ; les statistiques bonus seront ignorées.",
                        self.config.bonus_label,
                    )

        # 3. Détection des colonnes de numéros principaux
        resolved_main_cols: List[str] = []
        if main_cols is not None:
            if len(main_cols) != self.config.main_count:
                raise ValueError(
                    f"Nombre de colonnes principales fourni ({len(main_cols)}) différent de "
                    f"main_count ({self.config.main_count})."
                )
            for col in main_cols:
                if col not in df.columns:
                    raise KeyError(f"Colonne spécifiée absente du CSV : '{col}'")
                resolved_main_cols.append(col)
        else:
            patterns = [
                [f"boule_{i}" for i in range(1, self.config.main_count + 1)],
                [f"boule{i}" for i in range(1, self.config.main_count + 1)],
                [f"num_{i}" for i in range(1, self.config.main_count + 1)],
                [f"num{i}" for i in range(1, self.config.main_count + 1)],
                [f"n_{i}" for i in range(1, self.config.main_count + 1)],
                [f"n{i}" for i in range(1, self.config.main_count + 1)],
            ]
            for pat in patterns:
                if all(p in col_norm_map for p in pat):
                    resolved_main_cols = [col_norm_map[p] for p in pat]
                    break

            if not resolved_main_cols:
                excluded = set(resolved_bonus_cols)
                if resolved_date_col is not None:
                    excluded.add(resolved_date_col)
                candidate_numeric = []
                for orig_col in df.columns:
                    if orig_col in excluded:
                        continue
                    col_series = pd.to_numeric(df[orig_col], errors="coerce")
                    valid_vals = col_series.dropna()
                    if len(valid_vals) > 0.8 * raw_rows:
                        is_int = np.all(np.floor(valid_vals) == valid_vals)
                        if is_int and valid_vals.min() >= self.config.main_min and valid_vals.max() <= self.config.main_max:
                            candidate_numeric.append(orig_col)
                if len(candidate_numeric) >= self.config.main_count:
                    resolved_main_cols = candidate_numeric[:self.config.main_count]
                else:
                    raise ValueError(
                        f"Impossible d'identifier automatiquement les {self.config.main_count} colonnes de numéros. "
                        f"Colonnes disponibles : {list(df.columns)}"
                    )

        # 4. Extraction numérique et validation stricte (entiers, bornes, unicité par tirage)
        main_col_names = [f"num_{i}" for i in range(1, self.config.main_count + 1)]
        bonus_col_names = [f"bonus_{i}" for i in range(1, len(resolved_bonus_cols) + 1)]

        for col_out, col_in in zip(main_col_names, resolved_main_cols):
            clean_df[col_out] = pd.to_numeric(df[col_in], errors="coerce")
        for col_out, col_in in zip(bonus_col_names, resolved_bonus_cols):
            clean_df[col_out] = pd.to_numeric(df[col_in], errors="coerce")

        valid_mask = pd.Series(True, index=clean_df.index)
        if has_valid_dates:
            valid_mask &= clean_df["draw_date"].notna()

        # Validation principale : non-NaN, entier strict, dans [main_min, main_max], sans doublon par ligne
        main_mat = clean_df[main_col_names].to_numpy(dtype=float)
        main_finite = np.all(np.isfinite(main_mat), axis=1)
        main_int = np.all(np.floor(main_mat) == main_mat, axis=1)
        main_bounds = np.all(
            (main_mat >= self.config.main_min) & (main_mat <= self.config.main_max), axis=1
        )
        if main_mat.shape[1] > 1:
            sorted_main = np.sort(main_mat, axis=1)
            main_unique = np.all(np.diff(sorted_main, axis=1) > 0, axis=1)
        else:
            main_unique = np.ones(raw_rows, dtype=bool)
        valid_mask &= main_finite & main_int & main_bounds & main_unique

        # Validation bonus (si présents)
        if bonus_col_names:
            bonus_mat = clean_df[bonus_col_names].to_numpy(dtype=float)
            bonus_finite = np.all(np.isfinite(bonus_mat), axis=1)
            bonus_int = np.all(np.floor(bonus_mat) == bonus_mat, axis=1)
            bonus_bounds = np.all(
                (bonus_mat >= self.config.bonus_min) & (bonus_mat <= self.config.bonus_max), axis=1
            )
            if bonus_mat.shape[1] > 1:
                sorted_bonus = np.sort(bonus_mat, axis=1)
                bonus_unique = np.all(np.diff(sorted_bonus, axis=1) > 0, axis=1)
            else:
                bonus_unique = np.ones(raw_rows, dtype=bool)
            valid_mask &= bonus_finite & bonus_int & bonus_bounds & bonus_unique

        clean_df = clean_df.loc[valid_mask].copy()
        dropped = raw_rows - len(clean_df)
        if dropped > 0:
            logger.warning(
                "%d ligne(s) ignorée(s) lors du chargement (valeurs manquantes, hors bornes, doublons ou dates invalides).",
                dropped,
            )

        for col in main_col_names + bonus_col_names:
            clean_df[col] = clean_df[col].astype(int)

        # Tri chronologique croissant stable (préserve l'ordre en cas de tirages le même jour)
        clean_df = clean_df.sort_values(by="draw_date", ascending=True, kind="mergesort").reset_index(drop=True)

        self.last_report = LoadReport(
            raw_rows=raw_rows,
            valid_rows=len(clean_df),
            dropped_rows=dropped,
            has_date_col=has_valid_dates,
            has_bonus_cols=bool(bonus_col_names),
        )

        if len(clean_df) < self.min_draws:
            raise ValueError(
                f"Historique insuffisant ({len(clean_df)} tirage(s) valide(s) trouvé(s), minimum requis : {self.min_draws})."
            )

        return clean_df


# =====================================================================
# 3. ANALYSE STATISTIQUE APPROFONDIE (POO)
# =====================================================================

@dataclass(frozen=True)
class NumberStats:
    """Statistiques unitaires pour un numéro."""
    number: int
    frequency: int
    frequency_rate: float
    current_delay: int      # Nombre de tirages consécutifs sans sortie depuis le dernier tirage
    max_delay: int          # Retard historique maximum observé
    last_draw_index: int    # Index du tirage de sa dernière apparition (0 = plus ancien, -1 = jamais)


@dataclass(frozen=True)
class ChiSquareResult:
    """Résultat du test d'uniformité du Chi-2 (corrigé pour tirage sans remise)."""
    statistic: float
    degrees_of_freedom: int
    p_value: float
    expected_frequency: float
    is_uniform_at_5pct: bool


@dataclass(frozen=True)
class HistoricalDistributionStats:
    """Statistiques descriptives globales des tirages historiques."""
    observed_mean_sum: float
    theoretical_mean_sum: float
    observed_std_sum: float
    theoretical_std_sum: float
    min_sum: int
    max_sum: int
    parity_distribution: Dict[Tuple[int, int], float]   # (pairs, impairs) -> % des tirages
    low_high_distribution: Dict[Tuple[int, int], float] # (bas, hauts) -> % des tirages


class LotteryAnalyzer:
    """Moteur vectorisé de calculs statistiques et combinatoires sur l'historique."""

    def __init__(self, data: pd.DataFrame, config: GameConfig):
        expected_main = [f"num_{i}" for i in range(1, config.main_count + 1)]
        if not all(col in data.columns for col in expected_main):
            loader = LotteryDataLoader(config)
            self.data = loader.normalize_dataframe(data)
        else:
            self.data = data.copy().reset_index(drop=True)

        self.config = config
        self.total_draws = len(self.data)
        if self.total_draws == 0:
            raise ValueError("Impossible d'analyser un historique vide.")

        self.main_cols = expected_main
        expected_bonus = [f"bonus_{i}" for i in range(1, config.bonus_count + 1)]
        self.bonus_cols = expected_bonus if (expected_bonus and all(c in self.data.columns for c in expected_bonus)) else []

        self.main_stats: Dict[int, NumberStats] = {}
        self.bonus_stats: Dict[int, NumberStats] = {}

        self._compute_all_stats()

    @property
    def has_bonus_data(self) -> bool:
        """Indique si des données bonus exploitables sont présentes dans l'historique."""
        return bool(self.bonus_cols and self.bonus_stats)

    def _compute_number_stats(self, cols: Sequence[str], num_min: int, num_max: int) -> Dict[int, NumberStats]:
        """Calcule fréquences, retards actuels et retards max de façon vectorisée (NumPy)."""
        total = self.total_draws
        span = num_max - num_min + 1
        values = self.data[list(cols)].to_numpy(dtype=int)

        # Matrice booléenne vectorisée (total_draws, span)
        presence = np.zeros((total, span), dtype=bool)
        row_idx = np.broadcast_to(np.arange(total)[:, None], values.shape)
        valid = (values >= num_min) & (values <= num_max)
        presence[row_idx[valid], values[valid] - num_min] = True

        stats: Dict[int, NumberStats] = {}
        for offset in range(span):
            num = num_min + offset
            appearances = np.flatnonzero(presence[:, offset])
            freq = int(appearances.size)
            freq_rate = freq / total

            if freq > 0:
                last_idx = int(appearances[-1])
                current_delay = (total - 1) - last_idx
                # Écarts : avant 1re sortie, entre deux sorties, après dernière sortie
                max_gap = max(int(appearances[0]), current_delay)
                if freq > 1:
                    internal_max = int(np.max(np.diff(appearances) - 1))
                    if internal_max > max_gap:
                        max_gap = internal_max
                max_delay = max_gap
            else:
                last_idx = -1
                current_delay = total
                max_delay = total

            stats[num] = NumberStats(
                number=num,
                frequency=freq,
                frequency_rate=freq_rate,
                current_delay=current_delay,
                max_delay=max_delay,
                last_draw_index=last_idx,
            )
        return stats

    def _compute_all_stats(self) -> None:
        self.main_stats = self._compute_number_stats(self.main_cols, self.config.main_min, self.config.main_max)
        if self.bonus_cols:
            self.bonus_stats = self._compute_number_stats(self.bonus_cols, self.config.bonus_min, self.config.bonus_max)

    # --- Accesseurs d'analyse ---

    def _select_stats(self, bonus: bool) -> Dict[int, NumberStats]:
        return self.bonus_stats if bonus else self.main_stats

    def get_hot_numbers(self, top_n: int = 5, bonus: bool = False) -> List[NumberStats]:
        """Retourne les numéros les plus fréquemment tirés (tri déterministe en cas d'ex-aequo)."""
        stats = self._select_stats(bonus)
        return sorted(stats.values(), key=lambda s: (-s.frequency, s.current_delay, s.number))[:top_n]

    def get_cold_numbers(self, top_n: int = 5, bonus: bool = False) -> List[NumberStats]:
        """Retourne les numéros les moins fréquemment tirés (tri déterministe)."""
        stats = self._select_stats(bonus)
        return sorted(stats.values(), key=lambda s: (s.frequency, -s.current_delay, s.number))[:top_n]

    def get_max_delay_numbers(self, top_n: int = 5, bonus: bool = False) -> List[NumberStats]:
        """Retourne les numéros avec le plus grand retard actuel (tri déterministe)."""
        stats = self._select_stats(bonus)
        return sorted(stats.values(), key=lambda s: (-s.current_delay, s.frequency, s.number))[:top_n]

    def find_frequent_tuples(self, tuple_size: int = 2, top_n: int = 10) -> List[Tuple[Tuple[int, ...], int, float]]:
        """
        Détecte les paires (tuple_size=2) ou triplets (tuple_size=3) les plus fréquents.
        Retourne une liste de triplets : (combinaison, occurrences, pourcentage).
        """
        if tuple_size < 1 or tuple_size > len(self.main_cols):
            raise ValueError(
                f"tuple_size ({tuple_size}) doit être compris entre 1 et {len(self.main_cols)}."
            )
        if top_n < 1:
            return []

        counter: Counter[Tuple[int, ...]] = Counter()
        sorted_draws = np.sort(self.data[self.main_cols].to_numpy(dtype=int), axis=1)
        for row in sorted_draws.tolist():
            counter.update(itertools.combinations(row, tuple_size))

        # Tri déterministe : occurrences décroissantes puis ordre lexicographique
        ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top_n]
        return [(combo, count, (count / self.total_draws) * 100.0) for combo, count in ranked]

    def compute_uniformity_test(self, bonus: bool = False) -> ChiSquareResult:
        """
        Test d'adéquation du Chi-2 d'uniformité des fréquences de sortie.
        Applique la correction exacte de population finie (N - 1) / (N - k)
        propre aux tirages sans remise :
            chi2 = ((N - 1) / (N - k)) * sum((O_i - E)^2 / E) ~ Chi2(df = N - 1)
        """
        if bonus:
            if not self.has_bonus_data:
                raise ValueError("Aucune donnée bonus disponible pour effectuer le test d'uniformité.")
            stats = self.bonus_stats
            n_pool = self.config.bonus_pool_size
            k = self.config.bonus_count
        else:
            stats = self.main_stats
            n_pool = self.config.main_pool_size
            k = self.config.main_count

        expected = self.total_draws * (k / n_pool)
        df = n_pool - 1
        if df <= 0 or k >= n_pool or expected <= 0.0:
            return ChiSquareResult(0.0, max(df, 0), 1.0, expected, True)

        observed = np.array([stats[num].frequency for num in sorted(stats)], dtype=float)
        pearson_chi2 = float(np.sum(((observed - expected) ** 2) / expected))
        fpc_correction = (n_pool - 1.0) / (n_pool - k)
        corrected_chi2 = pearson_chi2 * fpc_correction
        p_val = _chi2_survival_function(corrected_chi2, df)

        return ChiSquareResult(
            statistic=corrected_chi2,
            degrees_of_freedom=df,
            p_value=p_val,
            expected_frequency=expected,
            is_uniform_at_5pct=(p_val >= 0.05),
        )

    def get_distribution_stats(self) -> HistoricalDistributionStats:
        """Calcule les statistiques empiriques globales (sommes, parité, bas/haut)."""
        mat = self.data[self.main_cols].to_numpy(dtype=int)
        sums = mat.sum(axis=1)
        evens = np.sum(mat % 2 == 0, axis=1)
        lows = np.sum(mat <= self.config.low_threshold, axis=1)
        k = self.config.main_count

        parity_counts = Counter((int(e), k - int(e)) for e in evens)
        low_high_counts = Counter((int(l), k - int(l)) for l in lows)

        parity_dist = {
            pair: (cnt / self.total_draws) * 100.0
            for pair, cnt in sorted(parity_counts.items(), key=lambda x: -x[1])
        }
        low_high_dist = {
            pair: (cnt / self.total_draws) * 100.0
            for pair, cnt in sorted(low_high_counts.items(), key=lambda x: -x[1])
        }

        return HistoricalDistributionStats(
            observed_mean_sum=float(np.mean(sums)),
            theoretical_mean_sum=self.config.theoretical_expected_sum,
            observed_std_sum=float(np.std(sums, ddof=1)) if self.total_draws > 1 else 0.0,
            theoretical_std_sum=self.config.theoretical_std_sum,
            min_sum=int(np.min(sums)),
            max_sum=int(np.max(sums)),
            parity_distribution=parity_dist,
            low_high_distribution=low_high_dist,
        )

    def compute_bayesian_probabilities(self, alpha: float = 1.0, bonus: bool = False) -> Dict[int, float]:
        """
        Estime la probabilité postérieure de chaque numéro via un lissage Bayésien
        (modèle Dirichlet-Multinomial avec prior uniforme `alpha`), évitant le
        surapprentissage sur les petits historiques.
        """
        if alpha <= 0:
            raise ValueError("alpha doit être strictement positif.")
        stats_dict = self._select_stats(bonus)
        if not stats_dict:
            return {}
        total_pseudo = sum(s.frequency + alpha for s in stats_dict.values())
        return {num: (s.frequency + alpha) / total_pseudo for num, s in stats_dict.items()}

    def compute_ewma_scores(self, half_life: float = 30.0, bonus: bool = False) -> Dict[int, float]:
        """
        Calcule la fréquence pondérée exponentiellement (EWMA) donnant plus de poids
        aux tirages récents (demi-vie `half_life` en nombre de tirages).
        Retourne un taux de sortie pondéré par tirage dans [0, 1].
        """
        if half_life <= 0:
            raise ValueError("half_life doit être strictement positif.")

        if bonus:
            if not self.has_bonus_data:
                return {}
            cols = self.bonus_cols
            num_min, num_max = self.config.bonus_min, self.config.bonus_max
        else:
            cols = self.main_cols
            num_min, num_max = self.config.main_min, self.config.main_max

        total = self.total_draws
        span = num_max - num_min + 1
        values = self.data[list(cols)].to_numpy(dtype=int)

        ages = np.arange(total - 1, -1, -1, dtype=float)
        decay_weights = np.exp(-math.log(2.0) * ages / half_life)
        weight_sum = float(decay_weights.sum())

        presence = np.zeros((total, span), dtype=float)
        row_idx = np.broadcast_to(np.arange(total)[:, None], values.shape)
        valid = (values >= num_min) & (values <= num_max)
        presence[row_idx[valid], values[valid] - num_min] = 1.0

        weighted_counts = decay_weights @ presence
        return {
            num_min + offset: float(weighted_counts[offset] / weight_sum)
            for offset in range(span)
        }

    def compute_delay_survival_scores(self, bonus: bool = False) -> Dict[int, float]:
        """
        Calcule pour chaque numéro le score de survie géométrique 1 - (1 - p)^d
        (probabilité théorique qu'un numéro soit déjà sorti au moins une fois
        en `d` tirages sous tirage indépendant de probabilité p = k / N).
        """
        stats_dict = self._select_stats(bonus)
        if not stats_dict:
            return {}
        k = self.config.bonus_count if bonus else self.config.main_count
        pool_size = self.config.bonus_pool_size if bonus else self.config.main_pool_size
        p = min(max(k / pool_size, 1e-9), 1.0 - 1e-9)
        return {
            num: 1.0 - ((1.0 - p) ** s.current_delay)
            for num, s in stats_dict.items()
        }

    def compute_pmi_matrix(self, smoothing: float = 0.5) -> Tuple[np.ndarray, Dict[int, int]]:
        """
        Calcule la matrice vectorisée d'Information Mutuelle Ponctuelle (PMI) entre
        paires de numéros principaux :
            PMI(i, j) = log2( P(i, j) / (P(i) * P(j)) )
        avec lissage de Laplace pour stabiliser les faibles effectifs.
        """
        if smoothing <= 0:
            raise ValueError("smoothing doit être strictement positif.")

        num_min, num_max = self.config.main_min, self.config.main_max
        span = num_max - num_min + 1
        values = self.data[self.main_cols].to_numpy(dtype=int)

        presence = np.zeros((self.total_draws, span), dtype=float)
        row_idx = np.broadcast_to(np.arange(self.total_draws)[:, None], values.shape)
        valid = (values >= num_min) & (values <= num_max)
        presence[row_idx[valid], values[valid] - num_min] = 1.0

        cooc = presence.T @ presence  # (span, span)
        marginal = presence.sum(axis=0)  # (span,)

        denom_total = self.total_draws + 2.0 * smoothing
        p_i = (marginal + smoothing) / denom_total
        p_ij = (cooc + smoothing) / (self.total_draws + smoothing * span)

        expected_indep = np.outer(p_i, p_i)
        pmi = np.log2(np.maximum(p_ij / np.maximum(expected_indep, 1e-12), 1e-12))
        np.fill_diagonal(pmi, 0.0)

        index_map = {num_min + idx: idx for idx in range(span)}
        return pmi, index_map

    def get_top_pmi_pairs(
        self,
        top_n: int = 5,
        min_cooccurrences: int = 2,
    ) -> List[Tuple[Tuple[int, int], float, int]]:
        """
        Retourne les paires présentant la plus forte affinité PMI positive
        (avec filtre sur le nombre minimal de co-occurrences).
        """
        if top_n < 1 or self.config.main_count < 2:
            return []

        pmi, _ = self.compute_pmi_matrix()
        num_min, num_max = self.config.main_min, self.config.main_max
        span = num_max - num_min + 1
        values = self.data[self.main_cols].to_numpy(dtype=int)

        presence = np.zeros((self.total_draws, span), dtype=int)
        row_idx = np.broadcast_to(np.arange(self.total_draws)[:, None], values.shape)
        valid = (values >= num_min) & (values <= num_max)
        presence[row_idx[valid], values[valid] - num_min] = 1
        cooc = presence.T @ presence

        results: List[Tuple[Tuple[int, int], float, int]] = []
        for i in range(span):
            for j in range(i + 1, span):
                cnt = int(cooc[i, j])
                if cnt >= min_cooccurrences:
                    results.append(((num_min + i, num_min + j), float(pmi[i, j]), cnt))

        results.sort(key=lambda item: (-item[1], -item[2], item[0]))
        return results[:top_n]

    def compute_pmi_centrality(self) -> Dict[int, float]:
        """Calcule l'affinité PMI positive moyenne de chaque numéro principal."""
        pmi, index_map = self.compute_pmi_matrix()
        pos_pmi = np.maximum(pmi, 0.0)
        span = pmi.shape[0]
        denom = max(span - 1, 1)
        centrality = pos_pmi.sum(axis=1) / denom
        return {num: float(centrality[idx]) for num, idx in index_map.items()}

    def get_historical_main_set(self) -> set[Tuple[int, ...]]:
        """Retourne l'ensemble de toutes les combinaisons principales déjà sorties."""
        sorted_draws = np.sort(self.data[self.main_cols].to_numpy(dtype=int), axis=1)
        return {tuple(row) for row in sorted_draws.tolist()}

    def get_last_draw(self) -> Tuple[Optional[pd.Timestamp], List[int], List[int]]:
        """Retourne (date, boules_principales_triées, bonus_triés) du tirage le plus récent."""
        last_row = self.data.iloc[-1]
        draw_date: Optional[pd.Timestamp] = None
        if "draw_date" in self.data.columns and pd.notna(last_row["draw_date"]):
            draw_date = pd.Timestamp(last_row["draw_date"])
        main_nums = sorted(int(last_row[c]) for c in self.main_cols)
        bonus_nums = sorted(int(last_row[c]) for c in self.bonus_cols) if self.bonus_cols else []
        return draw_date, main_nums, bonus_nums

    def compute_markov_transition_scores(self, smoothing: float = 0.5) -> Dict[int, float]:
        """
        Modèle de Markov d'ordre 1 : estime la probabilité conditionnelle
            P(j au tirage t | i présent au tirage t-1)
        avec lissage de Laplace, puis calcule le score de transition de chaque numéro
        conditionnellement au tout dernier tirage observé.
        """
        if smoothing <= 0:
            raise ValueError("smoothing doit être strictement positif.")

        num_min, num_max = self.config.main_min, self.config.main_max
        span = num_max - num_min + 1
        if self.total_draws < 2:
            return {num_min + offset: 1.0 / span for offset in range(span)}

        values = self.data[self.main_cols].to_numpy(dtype=int)
        presence = np.zeros((self.total_draws, span), dtype=float)
        row_idx = np.broadcast_to(np.arange(self.total_draws)[:, None], values.shape)
        valid = (values >= num_min) & (values <= num_max)
        presence[row_idx[valid], values[valid] - num_min] = 1.0

        # Matrice de transition vectorisée : transitions[i, j] = nb de fois où i en t-1 est suivi de j en t
        prev_mat = presence[:-1]  # (T-1, span)
        next_mat = presence[1:]   # (T-1, span)
        transitions = prev_mat.T @ next_mat  # (span, span)
        prev_counts = prev_mat.sum(axis=0, keepdims=True).T  # (span, 1)

        # Probabilités conditionnelles lissées P(j | i)
        cond_probs = (transitions + smoothing) / (prev_counts + smoothing * span)

        # Conditionnement sur le tout dernier tirage observé
        last_indices = np.flatnonzero(presence[-1] > 0)
        if last_indices.size == 0:
            avg_probs = np.full(span, 1.0 / span)
        else:
            avg_probs = cond_probs[last_indices].mean(axis=0)

        return {num_min + offset: float(avg_probs[offset]) for offset in range(span)}

    def get_summary_dataframe(self, bonus: bool = False) -> pd.DataFrame:
        """Exporte un résumé statistique complet par numéro sous forme de DataFrame pandas."""
        stats_dict = self._select_stats(bonus)
        if not stats_dict:
            return pd.DataFrame(
                columns=[
                    "Numero", "Frequence", "Frequence_Attendue",
                    "Taux_Sortie_%", "Ecart_Relatif_%", "Retard_Actuel", "Retard_Max_Histo",
                    "Prob_Bayesienne_%", "Score_EWMA_%",
                ]
            )

        k = self.config.bonus_count if bonus else self.config.main_count
        pool_size = self.config.bonus_pool_size if bonus else self.config.main_pool_size
        expected_freq = self.total_draws * (k / pool_size)
        bayes = self.compute_bayesian_probabilities(bonus=bonus)
        ewma = self.compute_ewma_scores(bonus=bonus)

        rows = [
            {
                "Numero": s.number,
                "Frequence": s.frequency,
                "Frequence_Attendue": round(expected_freq, 2),
                "Taux_Sortie_%": round(s.frequency_rate * 100.0, 2),
                "Ecart_Relatif_%": round(((s.frequency - expected_freq) / expected_freq) * 100.0, 2)
                if expected_freq > 0 else 0.0,
                "Retard_Actuel": s.current_delay,
                "Retard_Max_Histo": s.max_delay,
                "Prob_Bayesienne_%": round(bayes.get(s.number, 0.0) * 100.0, 3),
                "Score_EWMA_%": round(ewma.get(s.number, 0.0) * 100.0, 2),
            }
            for s in sorted(stats_dict.values(), key=lambda x: x.number)
        ]
        return pd.DataFrame(rows)


# =====================================================================
# 4. SCORING ANTI-PARTAGE & GÉNÉRATEURS DE COMBINAISONS MULTI-STRATÉGIES
# =====================================================================

def compute_ac_value(numbers: Sequence[int]) -> int:
    """
    Calcule l'indice de Complexité Arithmétique (AC Value) d'une combinaison :
        AC = nombre de différences positives distinctes |x_j - x_i| (i < j) - (k - 1).
    Pour k = 5 boules, AC varie de 0 (suite arithmétique parfaite) à 6 (toutes
    les différences distinctes). Plus de 80 % des tirages réels ont AC >= 4.
    """
    nums = sorted(int(n) for n in numbers)
    k = len(nums)
    if k < 2:
        return 0
    diffs = {nums[j] - nums[i] for i in range(k) for j in range(i + 1, k)}
    return max(0, len(diffs) - (k - 1))


def compute_anti_popularity_score(numbers: Sequence[int], config: GameConfig) -> float:
    """
    Évalue un score Anti-Partage dans [0, 100] (plus élevé = combinaison moins
    susceptible d'être jouée par d'autres joueurs humains, donc jackpot moins partagé).

    Critères pénalisés (biais cognitifs documentés chez les joueurs de loterie) :
    - Excès de numéros "dates de naissance" (1..31 et surtout 1..12).
    - Progressions arithmétiques régulières & faible complexité arithmétique (AC Value).
    - Chaînes de numéros consécutifs.
    - Excès de multiples de 5 ou de 7.
    - Concentration excessive dans une même dizaine ou sur une même terminaison.
    - Dispersion (span = max - min) anormalement faible.
    """
    nums = sorted(int(n) for n in numbers)
    k = len(nums)
    if k == 0:
        return 0.0

    score = 100.0

    # 1. Biais des dates de naissance (pertinent si la plage dépasse 31)
    if config.main_max > 31 and k >= 3:
        above_31 = sum(1 for n in nums if n > 31)
        months_1_12 = sum(1 for n in nums if 1 <= n <= 12)
        if above_31 == 0:
            score -= 28.0
        elif above_31 == 1:
            score -= 10.0
        elif above_31 >= 3:
            score += 4.0  # bonus légèrement plafonné à 100

        if months_1_12 >= max(3, math.ceil(k * 0.6)):
            score -= 12.0

    # 2. Progressions arithmétiques, différences constantes & Complexité AC
    if k >= 3:
        diffs = [nums[i + 1] - nums[i] for i in range(k - 1)]
        unique_diffs = len(set(diffs))
        if unique_diffs == 1:
            score -= 40.0  # Suite arithmétique parfaite (ex: 5-10-15-20-25)
        elif unique_diffs == 2 and k >= 5:
            score -= 12.0

        if k >= 5:
            ac = compute_ac_value(nums)
            if ac <= 2:
                score -= 14.0
            elif ac == 3:
                score -= 5.0

        # Consécutifs
        consec_pairs = sum(1 for d in diffs if d == 1)
        if consec_pairs >= 2:
            score -= 15.0 * (consec_pairs - 1)
        elif consec_pairs == 1:
            score -= 4.0

    # 3. Excès de multiples de 5 ou de 7
    if k >= 4:
        mult_5 = sum(1 for n in nums if n % 5 == 0)
        mult_7 = sum(1 for n in nums if n % 7 == 0)
        if mult_5 >= max(3, k - 1):
            score -= 16.0
        if mult_7 >= max(3, k - 1):
            score -= 14.0

    # 4. Concentration par dizaines et par terminaisons (chiffre des unités)
    if k >= 4:
        decade_counts = Counter(n // 10 for n in nums)
        max_decade = max(decade_counts.values())
        if max_decade >= 4:
            score -= 20.0
        elif max_decade == 3:
            score -= 8.0

        last_digit_counts = Counter(n % 10 for n in nums)
        max_last = max(last_digit_counts.values())
        if max_last >= 3:
            score -= 12.0 * (max_last - 2)

    # 5. Dispersion (span = max - min)
    if k >= 3:
        span = nums[-1] - nums[0]
        min_healthy_span = int(config.main_pool_size * 0.42)
        if span < min_healthy_span:
            score -= min(18.0, (min_healthy_span - span) * 1.2)

    return round(max(0.0, min(100.0, score)), 1)


@dataclass(frozen=True)
class GeneratedGrid:
    """Représente une combinaison générée avec ses métriques structurelles."""
    strategy: str
    main_numbers: List[int]
    bonus_numbers: List[int]
    total_sum: int
    even_count: int
    odd_count: int
    low_count: int = 0
    high_count: int = 0
    constraints_relaxed: bool = False
    anti_popularity_score: Optional[float] = None
    composite_score: Optional[float] = None
    ac_value: Optional[int] = None

    @property
    def key(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Clé hashable unique représentant la combinaison."""
        return (tuple(self.main_numbers), tuple(self.bonus_numbers))

    def __str__(self) -> str:
        main_str = " - ".join(f"{n:02d}" for n in sorted(self.main_numbers))
        bonus_str = ""
        if self.bonus_numbers:
            bonus_str = " | Bonus: " + ", ".join(f"{b:02d}" for b in sorted(self.bonus_numbers))
        extras: List[str] = []
        if self.ac_value is not None:
            extras.append(f"AC={self.ac_value}")
        if self.anti_popularity_score is not None:
            extras.append(f"Anti-Partage={self.anti_popularity_score:4.1f}/100")
        if self.composite_score is not None:
            extras.append(f"Score={self.composite_score:4.1f}")
        extra_str = (", " + ", ".join(extras)) if extras else ""
        relaxed_tag = " [contraintes relâchées]" if self.constraints_relaxed else ""
        return (
            f"[{self.strategy:<16}] {main_str}{bonus_str} "
            f"(Somme={self.total_sum:3d}, P/I={self.even_count}/{self.odd_count}, "
            f"B/H={self.low_count}/{self.high_count}{extra_str}){relaxed_tag}"
        )


class GridGenerator:
    """
    Moteur de génération de grilles selon 6 approches distinctes :
    1. Fréquentielle (pondération proportionnelle aux sorties historiques)
    2. Retard / Écart (pondération proportionnelle au temps d'absence)
    3. Équilibrée (Monte-Carlo : score hybride + contraintes de parité, bas/haut & somme)
    4. Aléatoire Cryptographique (secrets / CSPRNG)
    5. Élite Ensemble (Bayésien + EWMA + Survie Retard + PMI + Filtres avancés + Couverture MMR)
    6. Anti-Partage EV (CSPRNG équiprobable filtré pour maximiser l'espérance de gain net)
    """

    def __init__(self, analyzer: LotteryAnalyzer, seed: Optional[int] = None):
        self.analyzer = analyzer
        self.config = analyzer.config
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.crypto_rand = secrets.SystemRandom()

    def _sample_weighted_without_replacement(
        self,
        population: Sequence[int],
        weights: Sequence[float],
        k: int,
    ) -> List[int]:
        """Tirage vectorisé de k éléments sans remise selon des poids positifs."""
        if k == 0:
            return []
        if k < 0 or k > len(population):
            raise ValueError(f"Impossible de tirer {k} éléments parmi {len(population)}.")

        pop_arr = np.asarray(population, dtype=int)
        w_arr = np.maximum(np.asarray(weights, dtype=float), 1e-9)
        probs = w_arr / w_arr.sum()
        chosen = self.rng.choice(pop_arr, size=k, replace=False, p=probs)
        return sorted(int(x) for x in chosen)

    def _build_grid(
        self,
        strategy_name: str,
        main_nums: Sequence[int],
        bonus_nums: Sequence[int],
        constraints_relaxed: bool = False,
        anti_popularity_score: Optional[float] = None,
        composite_score: Optional[float] = None,
        ac_value: Optional[int] = None,
    ) -> GeneratedGrid:
        sorted_main = sorted(int(n) for n in main_nums)
        sorted_bonus = sorted(int(b) for b in bonus_nums)
        evens = sum(1 for n in sorted_main if n % 2 == 0)
        lows = sum(1 for n in sorted_main if n <= self.config.low_threshold)
        k = len(sorted_main)
        return GeneratedGrid(
            strategy=strategy_name,
            main_numbers=sorted_main,
            bonus_numbers=sorted_bonus,
            total_sum=sum(sorted_main),
            even_count=evens,
            odd_count=k - evens,
            low_count=lows,
            high_count=k - lows,
            constraints_relaxed=constraints_relaxed,
            anti_popularity_score=anti_popularity_score,
            composite_score=composite_score,
            ac_value=ac_value,
        )

    def _get_bonus_population_and_weights(
        self,
        weight_fn: Callable[[NumberStats], float],
    ) -> Tuple[List[int], List[float]]:
        """Retourne la population bonus et ses poids (repli uniforme si bonus absent du CSV)."""
        if self.config.bonus_count == 0:
            return [], []
        bonus_pop = list(self.config.bonus_range)
        if self.analyzer.has_bonus_data:
            bonus_weights = [weight_fn(self.analyzer.bonus_stats[b]) for b in bonus_pop]
        else:
            logger.warning(
                "Absence d'historique pour '%s' : tirage uniforme utilisé pour les numéros bonus.",
                self.config.bonus_label,
            )
            bonus_weights = [1.0] * len(bonus_pop)
        return bonus_pop, bonus_weights

    def _generate_with_optional_dedup(
        self,
        count: int,
        draw_one: Callable[[], GeneratedGrid],
        unique: bool = True,
        max_dedup_retries: int = 200,
    ) -> List[GeneratedGrid]:
        """Exécute `draw_one` `count` fois avec déduplication optionnelle des grilles."""
        if count < 0:
            raise ValueError(f"count ({count}) doit être >= 0.")
        if count == 0:
            return []

        grids: List[GeneratedGrid] = []
        seen: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
        for _ in range(count):
            grid = draw_one()
            if unique:
                retries = 0
                while grid.key in seen and retries < max_dedup_retries:
                    grid = draw_one()
                    retries += 1
                if grid.key in seen:
                    logger.warning(
                        "Impossible de garantir l'unicité après %d essais ; doublon accepté.",
                        max_dedup_retries,
                    )
                seen.add(grid.key)
            grids.append(grid)
        return grids

    # -------------------------------------------------------------
    # Stratégie 1 : Fréquentielle (Favorise les numéros les plus sortis)
    # -------------------------------------------------------------
    def generate_frequent(
        self,
        count: int = 1,
        exponent: float = 1.5,
        unique: bool = True,
    ) -> List[GeneratedGrid]:
        """
        Génère des grilles par tirage pondéré proportionnel aux fréquences passées :
        p(i) ~ max(freq(i), epsilon)^exponent.
        """
        if exponent < 0:
            raise ValueError("exponent doit être >= 0.")
        main_pop = list(self.config.main_range)
        main_weights = [self.analyzer.main_stats[n].frequency ** exponent for n in main_pop]
        bonus_pop, bonus_weights = self._get_bonus_population_and_weights(
            lambda s: s.frequency ** exponent
        )

        def _draw() -> GeneratedGrid:
            m_nums = self._sample_weighted_without_replacement(main_pop, main_weights, self.config.main_count)
            b_nums = self._sample_weighted_without_replacement(bonus_pop, bonus_weights, self.config.bonus_count)
            return self._build_grid("Fréquentielle", m_nums, b_nums)

        return self._generate_with_optional_dedup(count, _draw, unique=unique)

    # -------------------------------------------------------------
    # Stratégie 2 : Retard / Écart (Favorise les numéros en longue absence)
    # -------------------------------------------------------------
    def generate_delay(
        self,
        count: int = 1,
        exponent: float = 1.5,
        unique: bool = True,
    ) -> List[GeneratedGrid]:
        """
        Génère des grilles en favorisant les numéros affichant les retards actuels
        les plus élevés : p(i) ~ (retard(i) + 1)^exponent.
        """
        if exponent < 0:
            raise ValueError("exponent doit être >= 0.")
        main_pop = list(self.config.main_range)
        main_weights = [(self.analyzer.main_stats[n].current_delay + 1) ** exponent for n in main_pop]
        bonus_pop, bonus_weights = self._get_bonus_population_and_weights(
            lambda s: (s.current_delay + 1) ** exponent
        )

        def _draw() -> GeneratedGrid:
            m_nums = self._sample_weighted_without_replacement(main_pop, main_weights, self.config.main_count)
            b_nums = self._sample_weighted_without_replacement(bonus_pop, bonus_weights, self.config.bonus_count)
            return self._build_grid("Écart/Retard", m_nums, b_nums)

        return self._generate_with_optional_dedup(count, _draw, unique=unique)

    # -------------------------------------------------------------
    # Stratégie 3 : Équilibrée (Pondération Hybride + Monte-Carlo Filtré)
    # -------------------------------------------------------------
    def generate_balanced(
        self,
        count: int = 1,
        freq_weight: float = 0.5,
        delay_weight: float = 0.5,
        sum_std_factor: float = 1.5,
        check_low_high: bool = True,
        avoid_consecutive_triplets: bool = True,
        unique: bool = True,
        max_attempts: int = 10_000,
    ) -> List[GeneratedGrid]:
        """
        Génération par rejet Monte-Carlo (Filtrage structurel) :
        - Score hybride combinant fréquence normalisée et retard normalisé.
        - Filtre de somme : dans [mu - sum_std_factor * sigma, mu + sum_std_factor * sigma]
          (pour Loto 5/49 avec facteur 1.5 : [79, 170], concentrant ~86% des tirages).
        - Filtre de parité : répartition équilibrée pairs/impairs (2/3 ou 3/2 pour 5 boules).
        - Filtre bas/haut (optionnel) : répartition équilibrée numéros bas/hauts.
        - Filtre de consécutivité (optionnel) : évite les triplets consécutifs (ex: 12-13-14).
        """
        if count < 0:
            raise ValueError(f"count ({count}) doit être >= 0.")
        if freq_weight < 0 or delay_weight < 0 or (freq_weight + delay_weight) <= 0:
            raise ValueError("freq_weight et delay_weight doivent être >= 0 avec une somme > 0.")
        if sum_std_factor <= 0:
            raise ValueError("sum_std_factor doit être > 0.")
        if count == 0:
            return []

        main_pop = list(self.config.main_range)
        max_f = max(s.frequency for s in self.analyzer.main_stats.values()) or 1
        max_d = max(s.current_delay for s in self.analyzer.main_stats.values()) or 1

        hybrid_weights = [
            (freq_weight * (self.analyzer.main_stats[n].frequency / max_f))
            + (delay_weight * (self.analyzer.main_stats[n].current_delay / max_d))
            + 0.1
            for n in main_pop
        ]

        if self.analyzer.has_bonus_data:
            max_bf = max(s.frequency for s in self.analyzer.bonus_stats.values()) or 1
            max_bd = max(s.current_delay for s in self.analyzer.bonus_stats.values()) or 1
            bonus_pop, bonus_weights = self._get_bonus_population_and_weights(
                lambda s: (freq_weight * (s.frequency / max_bf)) + (delay_weight * (s.current_delay / max_bd)) + 0.1
            )
        else:
            bonus_pop, bonus_weights = self._get_bonus_population_and_weights(lambda _s: 1.0)

        mu = self.config.theoretical_expected_sum
        sigma = self.config.theoretical_std_sum
        min_sum = math.floor(mu - sum_std_factor * sigma)
        max_sum = math.ceil(mu + sum_std_factor * sigma)

        k = self.config.main_count
        target_split = {k // 2, math.ceil(k / 2)}
        low_thresh = self.config.low_threshold

        grids: List[GeneratedGrid] = []
        seen: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()

        for _ in range(count):
            accepted_grid: Optional[GeneratedGrid] = None
            for _attempt in range(max_attempts):
                candidate = self._sample_weighted_without_replacement(main_pop, hybrid_weights, k)

                # Critère 1 : Somme dans la bande centrale
                c_sum = sum(candidate)
                if not (min_sum <= c_sum <= max_sum):
                    continue

                # Critère 2 : Répartition pairs / impairs (applicable si k >= 2)
                if k >= 2:
                    c_even = sum(1 for x in candidate if x % 2 == 0)
                    if c_even not in target_split:
                        continue

                # Critère 3 : Répartition bas / hauts (applicable si k >= 2)
                if check_low_high and k >= 2:
                    c_low = sum(1 for x in candidate if x <= low_thresh)
                    if c_low not in target_split:
                        continue

                # Critère 4 : Pas de triplet consécutif (candidate est déjà trié)
                if avoid_consecutive_triplets and k >= 3:
                    if any(
                        candidate[i] + 1 == candidate[i + 1] and candidate[i + 1] + 1 == candidate[i + 2]
                        for i in range(k - 2)
                    ):
                        continue

                b_nums = self._sample_weighted_without_replacement(bonus_pop, bonus_weights, self.config.bonus_count)
                grid = self._build_grid("Équilibrée MC", candidate, b_nums, constraints_relaxed=False)
                if unique and grid.key in seen:
                    continue

                accepted_grid = grid
                break

            if accepted_grid is None:
                logger.warning(
                    "Contraintes Monte-Carlo non satisfaites après %d essais ; repli sur un tirage pondéré simple.",
                    max_attempts,
                )
                candidate = self._sample_weighted_without_replacement(main_pop, hybrid_weights, k)
                b_nums = self._sample_weighted_without_replacement(bonus_pop, bonus_weights, self.config.bonus_count)
                accepted_grid = self._build_grid("Équilibrée MC", candidate, b_nums, constraints_relaxed=True)

            seen.add(accepted_grid.key)
            grids.append(accepted_grid)

        return grids

    # -------------------------------------------------------------
    # Stratégie 4 : Purement Aléatoire Cryptographique (CSPRNG)
    # -------------------------------------------------------------
    def generate_random_crypto(self, count: int = 1, unique: bool = True) -> List[GeneratedGrid]:
        """
        Génère des grilles par tirage purement aléatoire équiprobable de niveau
        cryptographique (secrets.SystemRandom / CSPRNG du système d'exploitation).
        """
        main_pop = list(self.config.main_range)
        bonus_pop = list(self.config.bonus_range) if self.config.bonus_count > 0 else []

        def _draw() -> GeneratedGrid:
            m_nums = self.crypto_rand.sample(main_pop, self.config.main_count)
            b_nums = self.crypto_rand.sample(bonus_pop, self.config.bonus_count) if bonus_pop else []
            return self._build_grid("Aléatoire CSPRNG", m_nums, b_nums)

        return self._generate_with_optional_dedup(count, _draw, unique=unique)

    # -------------------------------------------------------------
    # Helpers pour stratégies avancées (Normalisation, Structure, Couverture MMR)
    # -------------------------------------------------------------
    @staticmethod
    def _min_max_normalize(mapping: Dict[int, float]) -> Dict[int, float]:
        """Normalise un dictionnaire de scores dans [0.0, 1.0]."""
        if not mapping:
            return {}
        vals = list(mapping.values())
        v_min, v_max = min(vals), max(vals)
        if math.isclose(v_min, v_max):
            return {k: 0.5 for k in mapping}
        span = v_max - v_min
        return {k: (v - v_min) / span for k, v in mapping.items()}

    def _passes_advanced_structure(
        self,
        candidate: Sequence[int],
        min_sum: int,
        max_sum: int,
        target_split: set[int],
    ) -> bool:
        """
        Vérifie les contraintes structurelles avancées sur une grille triée :
        - Somme dans la bande centrale [min_sum, max_sum]
        - Parité équilibrée & Bas/Hauts équilibrés
        - Absence de triplet consécutif
        - Répartition par dizaines (>= 3 dizaines si k >= 5 et plage >= 30)
        - Pas plus de 2 numéros de même terminaison (chiffre des unités) si k >= 4
        - Dispersion (span = max - min) minimale réaliste
        - Complexité arithmétique AC >= 4 (pour k >= 5 et plage >= 30)
        """
        k = len(candidate)
        c_sum = sum(candidate)
        if not (min_sum <= c_sum <= max_sum):
            return False

        if k >= 2:
            c_even = sum(1 for x in candidate if x % 2 == 0)
            if c_even not in target_split:
                return False
            c_low = sum(1 for x in candidate if x <= self.config.low_threshold)
            if c_low not in target_split:
                return False

        if k >= 3:
            if any(
                candidate[i] + 1 == candidate[i + 1] and candidate[i + 1] + 1 == candidate[i + 2]
                for i in range(k - 2)
            ):
                return False
            min_span = max(k, int(self.config.main_pool_size * 0.42))
            if (candidate[-1] - candidate[0]) < min_span:
                return False

        if k >= 4:
            last_digits = Counter(x % 10 for x in candidate)
            if max(last_digits.values()) > 2:
                return False

        if k >= 5 and self.config.main_pool_size >= 30:
            decades = {x // 10 for x in candidate}
            if len(decades) < 3:
                return False
            if compute_ac_value(candidate) < 4:
                return False

        return True

    def _sample_diverse_bonuses(
        self,
        count: int,
        bonus_pop: Sequence[int],
        bonus_weights: Optional[Sequence[float]] = None,
        use_crypto: bool = False,
    ) -> List[List[int]]:
        """
        Tire `count` lots de numéros bonus en évitant les répétitions entre grilles
        tant que le pool de numéros bonus disponibles le permet (couverture Chance/Étoiles).
        """
        b_k = self.config.bonus_count
        if b_k == 0 or not bonus_pop or count <= 0:
            return [[] for _ in range(count)]

        results: List[List[int]] = []
        used_pool: set[int] = set()

        for _ in range(count):
            available_idx = [i for i, b in enumerate(bonus_pop) if b not in used_pool]
            if len(available_idx) < b_k:
                used_pool.clear()
                available_idx = list(range(len(bonus_pop)))

            avail_pop = [bonus_pop[i] for i in available_idx]
            if use_crypto or bonus_weights is None:
                chosen = sorted(self.crypto_rand.sample(avail_pop, b_k))
            else:
                avail_w = [bonus_weights[i] for i in available_idx]
                chosen = self._sample_weighted_without_replacement(avail_pop, avail_w, b_k)

            used_pool.update(chosen)
            results.append(chosen)

        return results

    @staticmethod
    def _select_diverse_candidates(
        candidates: List[Tuple[List[int], float, float]],
        count: int,
        diversity_weight: float = 0.35,
    ) -> List[Tuple[List[int], float, float]]:
        """
        Sélection gloutonne par Maximal Marginal Relevance (MMR / Max-Min Hamming) :
        maximise simultanément le score composite de chaque grille et sa distance
        combinatoire (couverture de nouveaux numéros) par rapport aux grilles déjà choisies.
        """
        if not candidates or count <= 0:
            return []

        remaining = list(candidates)
        # Normalisation des scores dans [0, 1] pour équilibrer avec la distance [0, 1]
        scores = [c[1] for c in remaining]
        s_min, s_max = min(scores), max(scores)
        s_span = (s_max - s_min) if not math.isclose(s_min, s_max) else 1.0

        selected: List[Tuple[List[int], float, float]] = []
        selected_sets: List[set[int]] = []

        # 1re grille : la meilleure selon le score composite
        best_idx = max(range(len(remaining)), key=lambda i: remaining[i][1])
        first = remaining.pop(best_idx)
        selected.append(first)
        selected_sets.append(set(first[0]))

        while len(selected) < count and remaining:
            best_mmr = -float("inf")
            best_pos = 0
            for idx, (nums, comp_score, _anti) in enumerate(remaining):
                norm_score = (comp_score - s_min) / s_span
                num_set = set(nums)
                k = max(len(num_set), 1)
                # Distance minimale normalisée (proportion de numéros non partagés)
                min_dist = min(1.0 - (len(num_set & s) / k) for s in selected_sets)
                mmr = (1.0 - diversity_weight) * norm_score + diversity_weight * min_dist
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_pos = idx

            chosen = remaining.pop(best_pos)
            selected.append(chosen)
            selected_sets.append(set(chosen[0]))

        return selected

    # -------------------------------------------------------------
    # Stratégie 5 : Élite Ensemble (5 Signaux + AC + 1-opt + Couverture MMR)
    # -------------------------------------------------------------
    def generate_smart_ensemble(
        self,
        count: int = 1,
        bayesian_weight: float = 0.25,
        ewma_weight: float = 0.22,
        delay_weight: float = 0.23,
        pmi_weight: float = 0.15,
        markov_weight: float = 0.15,
        anti_popularity_weight: float = 0.30,
        diversity_weight: float = 0.35,
        half_life: float = 30.0,
        sum_std_factor: float = 1.5,
        avoid_historical: bool = True,
        local_search_refine: bool = True,
        unique: bool = True,
        pool_size: Optional[int] = None,
    ) -> List[GeneratedGrid]:
        """
        Stratégie avancée Multi-Critères (Ensemble 5-Signaux + Recherche Locale + MMR) :
        1. Combine 5 signaux normalisés par numéro : probabilité Bayésienne (Dirichlet),
           momentum EWMA récent, survie géométrique du retard, centralité PMI et
           transitions de Markov d'ordre 1 conditionnées sur le dernier tirage réel.
        2. Filtre un large pool de grilles candidates sur des contraintes structurelles
           avancées (somme, parité, bas/hauts, dizaines, terminaisons, span, AC >= 4,
           consécutifs, et combinaison jamais sortie dans l'historique).
        3. Évalue chaque grille sur : qualité individuelle + cohésion PMI interne +
           score Anti-Partage (Expected Value).
        4. Sélectionne le lot final par couverture combinatoire MMR (Max-Min Hamming),
           puis raffine chaque grille par recherche locale 1-opt sans dégrader la couverture,
           et attribue des numéros bonus diversifiés sans répétition entre grilles.
        """
        if count < 0:
            raise ValueError(f"count ({count}) doit être >= 0.")
        if count == 0:
            return []
        if not (0.0 <= diversity_weight <= 1.0):
            raise ValueError("diversity_weight doit être dans [0, 1].")

        main_pop = list(self.config.main_range)
        k = self.config.main_count

        bayes_n = self._min_max_normalize(self.analyzer.compute_bayesian_probabilities(bonus=False))
        ewma_n = self._min_max_normalize(self.analyzer.compute_ewma_scores(half_life=half_life, bonus=False))
        delay_n = self._min_max_normalize(self.analyzer.compute_delay_survival_scores(bonus=False))
        pmi_c_n = self._min_max_normalize(self.analyzer.compute_pmi_centrality())
        markov_n = self._min_max_normalize(self.analyzer.compute_markov_transition_scores())

        total_w = max(bayesian_weight + ewma_weight + delay_weight + pmi_weight + markov_weight, 1e-9)
        num_scores: Dict[int, float] = {}
        for n in main_pop:
            s = (
                bayesian_weight * bayes_n[n]
                + ewma_weight * ewma_n[n]
                + delay_weight * delay_n[n]
                + pmi_weight * pmi_c_n[n]
                + markov_weight * markov_n[n]
            ) / total_w
            num_scores[n] = s

        # Poids de tirage légèrement lissés pour explorer un pool riche
        sample_weights = [0.25 + num_scores[n] for n in main_pop]

        # Poids bonus hybrides (Bayésien + EWMA + Survie Retard)
        if self.analyzer.has_bonus_data:
            b_bayes = self._min_max_normalize(self.analyzer.compute_bayesian_probabilities(bonus=True))
            b_ewma = self._min_max_normalize(self.analyzer.compute_ewma_scores(half_life=half_life, bonus=True))
            b_delay = self._min_max_normalize(self.analyzer.compute_delay_survival_scores(bonus=True))
            bonus_pop = list(self.config.bonus_range)
            bonus_weights = [0.25 + 0.4 * b_bayes[b] + 0.3 * b_ewma[b] + 0.3 * b_delay[b] for b in bonus_pop]
        else:
            bonus_pop, bonus_weights = self._get_bonus_population_and_weights(lambda _s: 1.0)

        historical_set = self.analyzer.get_historical_main_set() if avoid_historical else set()
        pmi_matrix, pmi_idx = self.analyzer.compute_pmi_matrix()
        mu = self.config.theoretical_expected_sum
        sigma = self.config.theoretical_std_sum
        min_sum = math.floor(mu - sum_std_factor * sigma)
        max_sum = math.ceil(mu + sum_std_factor * sigma)
        target_split = {k // 2, math.ceil(k / 2)}

        target_pool = pool_size if pool_size is not None else max(450, count * 130)
        max_trials = target_pool * 14

        candidates: List[Tuple[List[int], float, float]] = []
        seen_main: set[Tuple[int, ...]] = set()

        def _score_candidate(nums: List[int]) -> Tuple[float, float]:
            ind_score = sum(num_scores[n] for n in nums) / k  # dans [0, 1]
            if k >= 2:
                pair_pmis = [
                    float(pmi_matrix[pmi_idx[a], pmi_idx[b]])
                    for a, b in itertools.combinations(nums, 2)
                ]
                mean_pmi = sum(pair_pmis) / len(pair_pmis)
                pmi_cohesion = 1.0 / (1.0 + math.exp(-mean_pmi))
            else:
                pmi_cohesion = 0.5

            anti_pop = compute_anti_popularity_score(nums, self.config)
            anti_norm = anti_pop / 100.0
            stat_part = 0.72 * ind_score + 0.28 * pmi_cohesion
            composite = 100.0 * (
                (1.0 - anti_popularity_weight) * stat_part
                + anti_popularity_weight * anti_norm
            )
            return round(composite, 1), anti_pop

        for _ in range(max_trials):
            if len(candidates) >= target_pool:
                break
            cand = self._sample_weighted_without_replacement(main_pop, sample_weights, k)
            key = tuple(cand)
            if (unique and key in seen_main) or (key in historical_set):
                continue
            if not self._passes_advanced_structure(cand, min_sum, max_sum, target_split):
                continue
            seen_main.add(key)
            comp, anti = _score_candidate(cand)
            candidates.append((cand, comp, anti))

        relaxed = False
        if len(candidates) < count:
            relaxed = True
            for _ in range(max(count * 20, 100)):
                if len(candidates) >= count:
                    break
                cand = self._sample_weighted_without_replacement(main_pop, sample_weights, k)
                key = tuple(cand)
                if unique and key in seen_main:
                    continue
                seen_main.add(key)
                comp, anti = _score_candidate(cand)
                candidates.append((cand, comp, anti))

        chosen = self._select_diverse_candidates(candidates, count, diversity_weight=diversity_weight)

        # Raffinage par recherche locale 1-opt (améliore le score sans réduire la couverture globale)
        if local_search_refine and not relaxed and chosen:
            used_globally: set[int] = {n for nums, _, _ in chosen for n in nums}
            refined: List[Tuple[List[int], float, float]] = []
            seen_refined: set[Tuple[int, ...]] = set()
            # Candidats de remplacement triés par score décroissant (top 18 pour rapidité)
            top_replacements = sorted(main_pop, key=lambda x: -num_scores[x])[:min(18, len(main_pop))]

            for nums, comp, anti in chosen:
                best_nums, best_comp, best_anti = list(nums), comp, anti
                for pos in range(k):
                    old_val = best_nums[pos]
                    for repl in top_replacements:
                        if repl in best_nums or repl in used_globally:
                            continue
                        trial = sorted(best_nums[:pos] + [repl] + best_nums[pos + 1:])
                        t_key = tuple(trial)
                        if t_key in historical_set or t_key in seen_refined:
                            continue
                        if not self._passes_advanced_structure(trial, min_sum, max_sum, target_split):
                            continue
                        t_comp, t_anti = _score_candidate(trial)
                        if t_comp > best_comp + 0.05:
                            used_globally.discard(old_val)
                            used_globally.add(repl)
                            best_nums, best_comp, best_anti = trial, t_comp, t_anti
                            old_val = repl
                seen_refined.add(tuple(best_nums))
                refined.append((best_nums, best_comp, best_anti))
            chosen = refined

        diverse_bonuses = self._sample_diverse_bonuses(
            len(chosen), bonus_pop, bonus_weights, use_crypto=False
        )

        grids: List[GeneratedGrid] = []
        for (nums, comp, anti), b_nums in zip(chosen, diverse_bonuses):
            grids.append(
                self._build_grid(
                    "Élite Ensemble",
                    nums,
                    b_nums,
                    constraints_relaxed=relaxed,
                    anti_popularity_score=anti,
                    composite_score=comp,
                    ac_value=compute_ac_value(nums),
                )
            )
        return grids

    # -------------------------------------------------------------
    # Stratégie 6 : Anti-Partage EV (CSPRNG Équiprobable + Anti-Popularité)
    # -------------------------------------------------------------
    def generate_anti_popularity(
        self,
        count: int = 1,
        min_anti_score: float = 80.0,
        diversity_weight: float = 0.40,
        avoid_historical: bool = True,
        unique: bool = True,
        pool_size: Optional[int] = None,
    ) -> List[GeneratedGrid]:
        """
        Stratégie mathématiquement la plus défendable pour l'espérance de gain net :
        - Tirage purement équiprobable CSPRNG (préserve strictement l'absence de biais).
        - Sélectionne des grilles à très haut score Anti-Partage (évite les dates 1-31,
          les suites arithmétiques, faible AC, motifs humains, combinaisons déjà sorties)
          afin de réduire le risque de partager le jackpot avec d'autres gagnants.
        - Optimise la couverture entre grilles via sélection diversifiée MMR et bonus distincts.
        """
        if count < 0:
            raise ValueError(f"count ({count}) doit être >= 0.")
        if count == 0:
            return []

        main_pop = list(self.config.main_range)
        bonus_pop = list(self.config.bonus_range) if self.config.bonus_count > 0 else []
        k = self.config.main_count
        historical_set = self.analyzer.get_historical_main_set() if avoid_historical else set()

        target_pool = pool_size if pool_size is not None else max(300, count * 100)
        max_trials = target_pool * 8

        candidates: List[Tuple[List[int], float, float]] = []
        seen_main: set[Tuple[int, ...]] = set()

        for _ in range(max_trials):
            if len(candidates) >= target_pool:
                break
            cand = sorted(self.crypto_rand.sample(main_pop, k))
            key = tuple(cand)
            if (unique and key in seen_main) or (key in historical_set):
                continue
            anti = compute_anti_popularity_score(cand, self.config)
            if anti < min_anti_score:
                continue
            seen_main.add(key)
            candidates.append((cand, anti, anti))

        relaxed = False
        if len(candidates) < count:
            relaxed = True
            for _ in range(max(count * 25, 100)):
                if len(candidates) >= count:
                    break
                cand = sorted(self.crypto_rand.sample(main_pop, k))
                key = tuple(cand)
                if unique and key in seen_main:
                    continue
                seen_main.add(key)
                anti = compute_anti_popularity_score(cand, self.config)
                candidates.append((cand, anti, anti))

        chosen = self._select_diverse_candidates(candidates, count, diversity_weight=diversity_weight)
        diverse_bonuses = self._sample_diverse_bonuses(
            len(chosen), bonus_pop, bonus_weights=None, use_crypto=True
        )

        grids: List[GeneratedGrid] = []
        for (nums, _comp, anti), b_nums in zip(chosen, diverse_bonuses):
            grids.append(
                self._build_grid(
                    "Anti-Partage EV",
                    nums,
                    b_nums,
                    constraints_relaxed=relaxed,
                    anti_popularity_score=anti,
                    ac_value=compute_ac_value(nums),
                )
            )
        return grids


# =====================================================================
# 4b. BACKTESTING WALK-FORWARD (VALIDATION HISTORIQUE SANS FUITE)
# =====================================================================

@dataclass(frozen=True)
class BacktestResult:
    """Résultat agrégé du backtesting walk-forward pour une stratégie."""
    strategy: str
    draws_tested: int
    grids_per_draw: int
    mean_main_hits: float
    theoretical_random_hits: float
    hit_2plus_rate: float
    max_main_hits: int
    bonus_hit_rate: Optional[float] = None


class StrategyBacktester:
    """
    Évalue objectivement les stratégies par validation Walk-Forward (fenêtre glissante
    stricte sans fuite de données du futur : à l'instant t, le modèle ne voit que 0..t-1).
    """

    def __init__(self, data: pd.DataFrame, config: GameConfig, seed: Optional[int] = 42):
        self.data = data.reset_index(drop=True)
        self.config = config
        self.seed = seed
        self.main_cols = [f"num_{i}" for i in range(1, config.main_count + 1)]
        expected_bonus = [f"bonus_{i}" for i in range(1, config.bonus_count + 1)]
        self.bonus_cols = expected_bonus if (expected_bonus and all(c in self.data.columns for c in expected_bonus)) else []

    def run(
        self,
        window: int = 30,
        grids_per_draw: int = 1,
        strategies: Optional[Sequence[str]] = None,
    ) -> List[BacktestResult]:
        """Exécute le backtest sur les `window` derniers tirages disponibles."""
        if window < 1:
            raise ValueError("window doit être >= 1.")
        if grids_per_draw < 1:
            raise ValueError("grids_per_draw doit être >= 1.")

        total = len(self.data)
        min_train = max(10, min(30, total // 2))
        if total <= min_train:
            raise ValueError(
                f"Historique insuffisant pour le backtesting ({total} tirages ; minimum requis > {min_train})."
            )

        effective_window = min(window, total - min_train)
        start_idx = total - effective_window

        selected = list(strategies) if strategies else [
            "frequent", "delay", "balanced", "smart", "anti_pop", "crypto"
        ]
        labels = {
            "frequent": "Fréquentielle",
            "delay": "Écart/Retard",
            "balanced": "Équilibrée MC",
            "smart": "Élite Ensemble",
            "anti_pop": "Anti-Partage EV",
            "crypto": "Aléatoire CSPRNG",
        }

        hits_by_strat: Dict[str, List[int]] = {s: [] for s in selected}
        bonus_hits_by_strat: Dict[str, List[int]] = {s: [] for s in selected}

        for step, t in enumerate(range(start_idx, total)):
            train_df = self.data.iloc[:t]
            actual_main = set(int(self.data.iloc[t][c]) for c in self.main_cols)
            actual_bonus = set(int(self.data.iloc[t][c]) for c in self.bonus_cols) if self.bonus_cols else set()

            step_analyzer = LotteryAnalyzer(train_df, self.config)
            step_seed = (self.seed + step) if self.seed is not None else None
            step_gen = GridGenerator(step_analyzer, seed=step_seed)

            for s in selected:
                if s == "frequent":
                    grids = step_gen.generate_frequent(count=grids_per_draw)
                elif s == "delay":
                    grids = step_gen.generate_delay(count=grids_per_draw)
                elif s == "balanced":
                    grids = step_gen.generate_balanced(count=grids_per_draw, max_attempts=2000)
                elif s == "smart":
                    grids = step_gen.generate_smart_ensemble(count=grids_per_draw, pool_size=max(80, grids_per_draw * 40))
                elif s == "anti_pop":
                    grids = step_gen.generate_anti_popularity(count=grids_per_draw, pool_size=max(60, grids_per_draw * 30))
                elif s == "crypto":
                    grids = step_gen.generate_random_crypto(count=grids_per_draw)
                else:
                    raise ValueError(f"Stratégie inconnue pour le backtest : '{s}'.")

                for g in grids:
                    hits_by_strat[s].append(len(set(g.main_numbers) & actual_main))
                    if self.bonus_cols:
                        bonus_hits_by_strat[s].append(len(set(g.bonus_numbers) & actual_bonus))

        theoretical = (self.config.main_count ** 2) / self.config.main_pool_size
        results: List[BacktestResult] = []
        for s in selected:
            h_list = hits_by_strat[s]
            n_eval = max(len(h_list), 1)
            b_rate: Optional[float] = None
            if self.bonus_cols and bonus_hits_by_strat[s]:
                b_rate = (sum(1 for b in bonus_hits_by_strat[s] if b > 0) / len(bonus_hits_by_strat[s])) * 100.0
            results.append(
                BacktestResult(
                    strategy=labels.get(s, s),
                    draws_tested=effective_window,
                    grids_per_draw=grids_per_draw,
                    mean_main_hits=sum(h_list) / n_eval,
                    theoretical_random_hits=theoretical,
                    hit_2plus_rate=(sum(1 for h in h_list if h >= 2) / n_eval) * 100.0,
                    max_main_hits=max(h_list) if h_list else 0,
                    bonus_hit_rate=b_rate,
                )
            )
        return results


# =====================================================================
# 5. UTILITAIRE DE GÉNÉRATION D'UN CSV FACTICE DE DÉMONSTRATION
# =====================================================================

def generate_synthetic_history(filepath: str | Path, config: GameConfig, num_draws: int = 300) -> Path:
    """Génère un fichier CSV d'historique réaliste (format FDJ) pour tester l'application."""
    if num_draws < 1:
        raise ValueError("num_draws doit être >= 1.")

    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)

    rng = secrets.SystemRandom()
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=num_draws, freq="3D")

    rows = []
    for d in dates:
        main_draw = sorted(rng.sample(list(config.main_range), config.main_count))
        row: Dict[str, object] = {"date_de_tirage": d.strftime("%d/%m/%Y")}
        for idx, n in enumerate(main_draw, start=1):
            row[f"boule_{idx}"] = n

        if config.bonus_count > 0:
            bonus_draw = sorted(rng.sample(list(config.bonus_range), config.bonus_count))
            for b_idx, b in enumerate(bonus_draw, start=1):
                col_name = "numero_chance" if config.bonus_count == 1 else f"etoile_{b_idx}"
                row[col_name] = b
        rows.append(row)

    pd.DataFrame(rows).to_csv(target, sep=";", index=False, encoding="utf-8-sig")
    return target


# =====================================================================
# 5b. RÉCUPÉRATION EN LIGNE DE L'HISTORIQUE LOTO (AKROWEB)
# =====================================================================

AKROWEB_LOTO_URL = "http://loto.akroweb.fr/loto-historique-tirages/"

_FRENCH_MONTHS: Dict[str, int] = {
    "janvier": 1,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
}

_FRENCH_DATE_RE = re.compile(r"^(\d{1,2})(?:er)?\s+([a-zA-Zéèêëàâîïôöùûüç]+)\s+(\d{4})$")


def _parse_french_date(raw: str) -> Optional[str]:
    """Convertit une date française ('28 novembre 2026', '1er janvier 2025') en 'DD/MM/YYYY'."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    m = _FRENCH_DATE_RE.match(cleaned)
    if not m:
        return None
    day = int(m.group(1))
    month_key = _strip_accents_lower(m.group(2))
    year = int(m.group(3))
    month = _FRENCH_MONTHS.get(month_key)
    if month is None or not (1 <= day <= 31):
        return None
    return f"{day:02d}/{month:02d}/{year:04d}"


class _AkrowebTableParser(HTMLParser):
    """Parseur HTML léger (stdlib) extrayant les lignes <tr>/<td> de la table Akroweb."""

    def __init__(self) -> None:
        super().__init__()
        self._in_tr = False
        self._in_td = False
        self._current_row: List[str] = []
        self._current_cell: List[str] = []
        self.rows: List[List[str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._current_row = []
        elif t in ("td", "th") and self._in_tr:
            self._in_td = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_td:
            self._in_td = False
            self._current_row.append("".join(self._current_cell).strip())
        elif t == "tr" and self._in_tr:
            self._in_tr = False
            if self._current_row:
                self.rows.append(self._current_row)

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._current_cell.append(data)


def parse_akroweb_loto_html(html: str) -> pd.DataFrame:
    """
    Extrait les tirages officiels du Loto depuis le HTML de la page Akroweb
    (`http://loto.akroweb.fr/loto-historique-tirages/`) au format FDJ standard :
    `date_de_tirage`, `boule_1`..`boule_5`, `numero_chance`.
    """
    parser = _AkrowebTableParser()
    parser.feed(html)

    records: List[Dict[str, object]] = []
    for cells in parser.rows:
        date_str: Optional[str] = None
        nums: List[int] = []
        for cell in cells:
            text = cell.strip()
            if not text:
                continue
            if date_str is None:
                parsed_date = _parse_french_date(text)
                if parsed_date is not None:
                    date_str = parsed_date
                    continue
            if text.isdigit():
                nums.append(int(text))

        if date_str is not None and len(nums) >= 6:
            main_balls = nums[:5]
            chance_ball = nums[5]
            records.append({
                "date_de_tirage": date_str,
                "boule_1": main_balls[0],
                "boule_2": main_balls[1],
                "boule_3": main_balls[2],
                "boule_4": main_balls[3],
                "boule_5": main_balls[4],
                "numero_chance": chance_ball,
            })

    if not records:
        raise ValueError(
            "Aucun tirage Loto valide n'a pu être extrait du HTML Akroweb "
            "(la structure de la page a peut-être changé)."
        )

    return pd.DataFrame(records)


def fetch_akroweb_loto_history(
    url: str = AKROWEB_LOTO_URL,
    save_csv: Optional[str | Path] = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Télécharge l'historique réel des tirages du Loto depuis Akroweb, le parse
    et le valide via `LotteryDataLoader`. Sauvegarde optionnellement en CSV.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "LotoAnalyzer/2.0 (+https://github.com/Jeanrenet/Loto_IA)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"

    html = raw_bytes.decode(charset, errors="replace")
    raw_df = parse_akroweb_loto_html(html)

    if save_csv is not None:
        target = Path(save_csv)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(target, sep=";", index=False, encoding="utf-8-sig")

    loader = LotteryDataLoader(PRESET_GAMES["loto"])
    return loader.normalize_dataframe(raw_df)


# =====================================================================
# 6. INTERFACE LIGNE DE COMMANDE (CLI) & AFFICHAGE
# =====================================================================

def display_dashboard(analyzer: LotteryAnalyzer, top_k: int = 5) -> None:
    """Affiche un tableau de bord statistique complet dans la console."""
    cfg = analyzer.config
    print("\n" + "=" * 84)
    print(f" TABLEAU DE BORD STATISTIQUE : {cfg.name.upper()} ({_pluralize(analyzer.total_draws, 'tirage analysé', 'tirages analysés')})")
    last_date, last_main, last_bonus = analyzer.get_last_draw()
    last_main_str = " - ".join(f"{n:02d}" for n in last_main)
    last_bonus_str = (" | Bonus: " + ", ".join(f"{b:02d}" for b in last_bonus)) if last_bonus else ""
    date_label = last_date.strftime("%d/%m/%Y") if last_date is not None else "date inconnue"
    print(f" DERNIER TIRAGE ({date_label}) : {last_main_str}{last_bonus_str}")
    print("=" * 84)

    # 1. Qualité, distribution et test d'uniformité du Chi-2
    dist = analyzer.get_distribution_stats()
    chi2_main = analyzer.compute_uniformity_test(bonus=False)
    verdict = "compatible avec un tirage uniforme (p >= 0.05)" if chi2_main.is_uniform_at_5pct else "écart significatif à l'uniformité (p < 0.05)"
    top_parity = next(iter(dist.parity_distribution.items()))
    top_lh = next(iter(dist.low_high_distribution.items()))

    print("\n--- SYNTHÈSE & TEST D'UNIFORMITÉ (CHI-2 CORRIGÉ) ---")
    print(
        f"  • Somme des boules : Moyenne={dist.observed_mean_sum:.1f} (théorique: {dist.theoretical_mean_sum:.1f}) | "
        f"Écart-type={dist.observed_std_sum:.1f} (théorique: {dist.theoretical_std_sum:.1f}) | "
        f"Min/Max={dist.min_sum}/{dist.max_sum}"
    )
    print(
        f"  • Profil dominant  : Pairs/Impairs {top_parity[0][0]}/{top_parity[0][1]} ({top_parity[1]:.1f}%) | "
        f"Bas/Hauts (seuil <= {cfg.low_threshold}) {top_lh[0][0]}/{top_lh[0][1]} ({top_lh[1]:.1f}%)"
    )
    print(
        f"  • Test Chi-2       : χ²={chi2_main.statistic:.2f} (ddl={chi2_main.degrees_of_freedom}, "
        f"p-value={chi2_main.p_value:.4f}) -> {verdict}"
    )

    # 2. Numéros chauds, froids et retards
    hot_main = analyzer.get_hot_numbers(top_k)
    cold_main = analyzer.get_cold_numbers(top_k)
    max_delay_main = analyzer.get_max_delay_numbers(top_k)

    print(f"\n--- NUMÉROS PRINCIPAUX ({cfg.main_min} à {cfg.main_max}) ---")
    print(f"  • Top {top_k} CHAUDS (les plus fréquents) :")
    for s in hot_main:
        print(
            f"      Numéro {s.number:02d} -> {s.frequency:3d} {_pluralize(s.frequency, 'sortie').split(' ', 1)[1]:<7} "
            f"({s.frequency_rate * 100:4.1f}%) | Retard actuel: {_pluralize(s.current_delay, 'tirage')}"
        )

    print(f"\n  • Top {top_k} FROIDS (les moins fréquents) :")
    for s in cold_main:
        print(
            f"      Numéro {s.number:02d} -> {s.frequency:3d} {_pluralize(s.frequency, 'sortie').split(' ', 1)[1]:<7} "
            f"({s.frequency_rate * 100:4.1f}%) | Retard actuel: {_pluralize(s.current_delay, 'tirage')}"
        )

    print(f"\n  • Top {top_k} PLUS FORTS RETARDS ACTUELS :")
    for s in max_delay_main:
        print(
            f"      Numéro {s.number:02d} -> Absent depuis {_pluralize(s.current_delay, 'tirage'):<10} "
            f"(Record histo: {s.max_delay:2d}) | Sorties: {s.frequency}"
        )

    ewma_scores = analyzer.compute_ewma_scores(half_life=30.0, bonus=False)
    top_ewma = sorted(ewma_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
    print(f"\n  • Top {top_k} MOMENTUM RÉCENT (EWMA demi-vie 30 tirages) :")
    print("      " + ", ".join(f"{num:02d} ({val * 100:.1f}%)" for num, val in top_ewma))

    markov_scores = analyzer.compute_markov_transition_scores()
    top_markov = sorted(markov_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
    print(f"\n  • Top {top_k} TRANSITIONS DE MARKOV (après le tirage du {date_label}) :")
    print("      " + ", ".join(f"{num:02d} ({val * 100:.1f}%)" for num, val in top_markov))

    # 3. Paires, Triplets fréquents & Affinité PMI
    print("\n--- COMBINAISONS FRÉQUENTES & AFFINITÉ PMI ---")
    if cfg.main_count >= 2:
        pairs = analyzer.find_frequent_tuples(tuple_size=2, top_n=top_k)
        print(f"  • Top {top_k} Paires les plus fréquentes :")
        for combo, count, pct in pairs:
            print(f"      ({combo[0]:02d}, {combo[1]:02d}) -> {count:3d} apparitions ({pct:.1f}% des tirages)")

        pmi_pairs = analyzer.get_top_pmi_pairs(top_n=top_k, min_cooccurrences=2)
        if pmi_pairs:
            print(f"\n  • Top {top_k} Paires à plus forte affinité PMI (au-delà du hasard) :")
            for combo, pmi_val, cnt in pmi_pairs:
                print(f"      ({combo[0]:02d}, {combo[1]:02d}) -> PMI={pmi_val:+.2f} bits ({cnt} co-occurrences)")

    if cfg.main_count >= 3:
        triplets = analyzer.find_frequent_tuples(tuple_size=3, top_n=top_k)
        print(f"\n  • Top {top_k} Triplets les plus fréquents :")
        for combo, count, pct in triplets:
            print(f"      ({combo[0]:02d}, {combo[1]:02d}, {combo[2]:02d}) -> {count:3d} apparitions ({pct:.1f}% des tirages)")

    # 4. Bonus / Chance / Étoiles
    if cfg.bonus_count > 0:
        print(f"\n--- {cfg.bonus_label.upper()}S ({cfg.bonus_min} à {cfg.bonus_max}) ---")
        if analyzer.has_bonus_data:
            hot_b = analyzer.get_hot_numbers(top_k, bonus=True)
            max_del_b = analyzer.get_max_delay_numbers(top_k, bonus=True)
            chi2_b = analyzer.compute_uniformity_test(bonus=True)
            print("  • Plus fréquent(e)s   : " + ", ".join(f"{s.number:02d} ({s.frequency}x)" for s in hot_b))
            print("  • Plus forts retards  : " + ", ".join(f"{s.number:02d} ({s.current_delay}t)" for s in max_del_b))
            print(f"  • Test Chi-2 bonus    : χ²={chi2_b.statistic:.2f} (ddl={chi2_b.degrees_of_freedom}, p-value={chi2_b.p_value:.4f})")
        else:
            print(f"  [Info] Aucune colonne '{cfg.bonus_label}' présente dans le fichier CSV.")


def display_backtest_report(results: Sequence[BacktestResult]) -> None:
    """Affiche le rapport comparatif du backtesting walk-forward."""
    if not results:
        return
    ref = results[0]
    print("\n" + "=" * 84)
    print(
        f" BACKTESTING WALK-FORWARD ({_pluralize(ref.draws_tested, 'tirage testé', 'tirages testés')}, "
        f"{_pluralize(ref.grids_per_draw, 'grille')}/tirage | Réf. aléatoire théorique = {ref.theoretical_random_hits:.3f})"
    )
    print("=" * 84)
    header = f"  {'Stratégie':<18} | {'Moy. Bons':>9} | {'Écart Réf.':>10} | {'≥2 Bons':>8} | {'Max':>3}"
    if ref.bonus_hit_rate is not None:
        header += f" | {'Bonus %':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in results:
        delta = r.mean_main_hits - r.theoretical_random_hits
        line = (
            f"  {r.strategy:<18} | {r.mean_main_hits:9.3f} | {delta:+10.3f} | "
            f"{r.hit_2plus_rate:7.1f}% | {r.max_main_hits:3d}"
        )
        if r.bonus_hit_rate is not None:
            line += f" | {r.bonus_hit_rate:7.1f}%"
        print(line)


def _positive_int(value: str) -> int:
    """Validateur argparse garantissant un entier strictement positif."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{value}' n'est pas un entier valide.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"La valeur doit être un entier >= 1 (reçu : {parsed}).")
    return parsed


def _parse_csv_col_list(raw: Optional[str]) -> Optional[List[str]]:
    """Convertit une chaîne 'col1,col2,...' en liste de noms de colonnes."""
    if not raw:
        return None
    cols = [c.strip() for c in raw.split(",") if c.strip()]
    return cols or None


def build_arg_parser() -> argparse.ArgumentParser:
    """Construit le parseur CLI argparse."""
    parser = argparse.ArgumentParser(
        description="Analyseur statistique de tirages de loterie et générateur de grilles mathématiques.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=MATHEMATICAL_DISCLAIMER,
    )

    parser.add_argument(
        "-f", "--file",
        type=str,
        default=None,
        help="Chemin vers le fichier CSV d'historique (défaut : sample_<game>_history.csv).",
    )
    parser.add_argument(
        "-g", "--game",
        type=str,
        choices=[*PRESET_GAMES.keys(), "custom"],
        default="loto",
        help="Type de jeu : loto, euromillions, mini_loto ou custom (défaut : loto).",
    )
    parser.add_argument(
        "-s", "--strategy",
        type=str,
        choices=["frequent", "delay", "balanced", "crypto", "smart", "anti_pop", "all"],
        default="all",
        help="Stratégie de génération : frequent, delay, balanced, crypto, smart, anti_pop, all (défaut : all).",
    )
    parser.add_argument(
        "-n", "--grids",
        type=_positive_int,
        default=3,
        help="Nombre de grilles à générer par stratégie (entier >= 1, défaut : 3).",
    )
    parser.add_argument(
        "--top",
        type=_positive_int,
        default=5,
        help="Nombre d'éléments affichés dans les classements (entier >= 1, défaut : 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine optionnelle pour rendre reproductibles les stratégies pondérées.",
    )
    parser.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Autorise les doublons parmi les grilles générées d'une même stratégie.",
    )
    parser.add_argument(
        "--backtest",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Lance un backtesting walk-forward sans fuite sur les N derniers tirages.",
    )
    parser.add_argument(
        "--akroweb",
        action="store_true",
        help=f"Télécharge automatiquement l'historique réel du Loto depuis {AKROWEB_LOTO_URL}.",
    )
    parser.add_argument(
        "--akroweb-url",
        type=str,
        default=AKROWEB_LOTO_URL,
        help="URL personnalisée pour la source HTML Akroweb.",
    )
    parser.add_argument(
        "--save-history",
        type=str,
        default=None,
        help="Sauvegarde l'historique téléchargé (--akroweb) dans ce fichier CSV.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Génère un fichier CSV d'exemple réaliste pour le jeu sélectionné puis quitte.",
    )
    parser.add_argument(
        "--sample-draws",
        type=_positive_int,
        default=300,
        help="Nombre de tirages synthétiques à générer avec --generate-sample (défaut : 300).",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default=None,
        help="Chemin optionnel pour exporter les grilles générées en CSV.",
    )
    parser.add_argument(
        "--export-stats",
        type=str,
        default=None,
        help="Chemin optionnel pour exporter le tableau complet des statistiques par numéro en CSV.",
    )
    parser.add_argument(
        "--main-cols",
        type=str,
        default=None,
        help="Noms explicites des colonnes principales séparés par des virgules (ex: 'B1,B2,B3,B4,B5').",
    )
    parser.add_argument(
        "--bonus-cols",
        type=str,
        default=None,
        help="Noms explicites des colonnes bonus séparés par des virgules (ex: 'E1,E2').",
    )
    parser.add_argument(
        "--date-col",
        type=str,
        default=None,
        help="Nom explicite de la colonne de date dans le CSV.",
    )
    parser.add_argument(
        "--no-disclaimer",
        action="store_true",
        help="Masque l'avertissement mathématique sur l'indépendance des tirages.",
    )

    # Options pour --game custom
    custom_group = parser.add_argument_group("Options pour un jeu personnalisé (--game custom)")
    custom_group.add_argument("--main-count", type=_positive_int, default=5, help="Nombre de boules principales (défaut : 5).")
    custom_group.add_argument("--main-min", type=int, default=1, help="Numéro principal minimum (défaut : 1).")
    custom_group.add_argument("--main-max", type=int, default=49, help="Numéro principal maximum (défaut : 49).")
    custom_group.add_argument("--bonus-count", type=int, default=0, help="Nombre de numéros bonus (défaut : 0).")
    custom_group.add_argument("--bonus-min", type=int, default=1, help="Numéro bonus minimum (défaut : 1).")
    custom_group.add_argument("--bonus-max", type=int, default=10, help="Numéro bonus maximum (défaut : 10).")

    return parser


def _resolve_game_config(args: argparse.Namespace) -> GameConfig:
    """Résout la configuration du jeu depuis les arguments CLI."""
    if args.game == "custom":
        return GameConfig(
            name=f"Jeu Personnalisé ({args.main_count}/{args.main_max})",
            main_count=args.main_count,
            main_min=args.main_min,
            main_max=args.main_max,
            bonus_count=args.bonus_count,
            bonus_min=args.bonus_min,
            bonus_max=args.bonus_max,
            bonus_label="Bonus",
        )
    return PRESET_GAMES[args.game]


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    """Point d'entrée de la CLI. Retourne le code de sortie (0 = succès, 1 = erreur)."""
    _configure_console_utf8()
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.no_disclaimer:
        print(MATHEMATICAL_DISCLAIMER)

    try:
        config = _resolve_game_config(args)
    except ValueError as exc:
        print(f"\n[ERREUR] Configuration de jeu invalide : {exc}", file=sys.stderr)
        return 1

    using_default_file = args.file is None
    csv_path = Path(f"sample_{args.game}_history.csv") if using_default_file else Path(args.file)

    # Commande utilitaire : génération de données synthétiques
    if args.generate_sample:
        try:
            generated = generate_synthetic_history(csv_path, config, num_draws=args.sample_draws)
            print(f"[OK] Fichier de démonstration généré : {generated.resolve()} ({args.sample_draws} tirages)")
            return 0
        except OSError as exc:
            print(f"\n[ERREUR] Impossible d'écrire le fichier d'exemple : {exc}", file=sys.stderr)
            return 1

    # 1. Chargement et validation (en ligne via Akroweb ou depuis un CSV local)
    if args.akroweb:
        if args.game != "loto":
            logger.warning("L'option --akroweb concerne le Loto Français (FDJ) ; jeu basculé sur 'loto'.")
            config = PRESET_GAMES["loto"]
        print(f"[INFO] Téléchargement de l'historique réel Loto depuis {args.akroweb_url}...")
        try:
            data = fetch_akroweb_loto_history(url=args.akroweb_url, save_csv=args.save_history)
            first_date = data["draw_date"].iloc[0].strftime("%d/%m/%Y")
            last_date = data["draw_date"].iloc[-1].strftime("%d/%m/%Y")
            print(f"[OK] {len(data)} tirages réels chargés (du {first_date} au {last_date}).")
            if args.save_history:
                print(f"[OK] Historique sauvegardé dans : {Path(args.save_history).resolve()}")
        except Exception as exc:
            print(f"\n[ERREUR FATALE] Impossible de récupérer l'historique Akroweb : {exc}", file=sys.stderr)
            return 1
    else:
        # Auto-génération si l'utilisateur n'a spécifié aucun fichier et que le fichier de démo n'existe pas
        if using_default_file and not csv_path.exists():
            print(f"[INFO] Aucun fichier spécifié et '{csv_path.name}' absent. Création d'un historique de démonstration...")
            try:
                generated = generate_synthetic_history(csv_path, config, num_draws=350)
                print(f"[OK] Historique de démonstration créé : {generated.resolve()} (350 tirages)")
            except OSError as exc:
                print(f"\n[ERREUR] Impossible de créer le fichier de démonstration : {exc}", file=sys.stderr)
                return 1

        loader = LotteryDataLoader(config)
        try:
            data = loader.load_csv(
                csv_path,
                main_cols=_parse_csv_col_list(args.main_cols),
                bonus_cols=_parse_csv_col_list(args.bonus_cols),
                date_col=args.date_col,
            )
        except Exception as exc:
            print(f"\n[ERREUR FATALE] Impossible de charger le fichier CSV : {exc}", file=sys.stderr)
            return 1

    # 2. Analyse statistique
    analyzer = LotteryAnalyzer(data, config)
    display_dashboard(analyzer, top_k=args.top)

    # Backtesting walk-forward optionnel
    if args.backtest is not None:
        try:
            backtester = StrategyBacktester(data, config, seed=args.seed if args.seed is not None else 42)
            bt_strats = None if args.strategy == "all" else [args.strategy]
            bt_results = backtester.run(window=args.backtest, grids_per_draw=1, strategies=bt_strats)
            display_backtest_report(bt_results)
        except ValueError as exc:
            print(f"\n[AVERTISSEMENT] Backtesting ignoré : {exc}", file=sys.stderr)

    # Export optionnel des statistiques complètes
    if args.export_stats:
        try:
            stats_path = Path(args.export_stats)
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            analyzer.get_summary_dataframe(bonus=False).to_csv(stats_path, index=False, sep=";", encoding="utf-8-sig")
            print(f"\n[OK] Statistiques exportées dans : {stats_path.resolve()}")
        except OSError as exc:
            print(f"\n[ERREUR] Impossible d'exporter les statistiques : {exc}", file=sys.stderr)
            return 1

    # 3. Génération des grilles
    generator = GridGenerator(analyzer, seed=args.seed)
    unique = not args.allow_duplicates
    print("\n" + "=" * 84)
    print(f" GÉNÉRATION DE GRILLES MATHÉMATIQUES ({_pluralize(args.grids, 'grille')} par stratégie)")
    print("=" * 84)

    all_generated: List[GeneratedGrid] = []
    strategies_to_run: List[Tuple[str, Callable[[], List[GeneratedGrid]]]] = []

    if args.strategy in ("frequent", "all"):
        strategies_to_run.append((
            "1. STRATÉGIE FRÉQUENTIELLE (Numéros chauds pondérés)",
            lambda: generator.generate_frequent(count=args.grids, unique=unique),
        ))
    if args.strategy in ("delay", "all"):
        strategies_to_run.append((
            "2. STRATÉGIE D'ÉCART / RETARD (Numéros absents pondérés)",
            lambda: generator.generate_delay(count=args.grids, unique=unique),
        ))
    if args.strategy in ("balanced", "all"):
        strategies_to_run.append((
            "3. STRATÉGIE ÉQUILIBRÉE MONTE-CARLO (Hybride + Parité + Bas/Hauts + Somme)",
            lambda: generator.generate_balanced(count=args.grids, unique=unique),
        ))
    if args.strategy in ("crypto", "all"):
        strategies_to_run.append((
            "4. STRATÉGIE ALÉATOIRE SÉCURISÉE (CSPRNG secrets)",
            lambda: generator.generate_random_crypto(count=args.grids, unique=unique),
        ))
    if args.strategy in ("smart", "all"):
        strategies_to_run.append((
            "5. STRATÉGIE ÉLITE ENSEMBLE (5 Signaux + Markov + AC + 1-opt + Couverture MMR)",
            lambda: generator.generate_smart_ensemble(count=args.grids, unique=unique),
        ))
    if args.strategy in ("anti_pop", "all"):
        strategies_to_run.append((
            "6. STRATÉGIE ANTI-PARTAGE EV (CSPRNG Équiprobable + AC + Anti-Popularité + MMR)",
            lambda: generator.generate_anti_popularity(count=args.grids, unique=unique),
        ))

    for title, gen_func in strategies_to_run:
        print(f"\n--- {title} ---")
        grids = gen_func()
        for g in grids:
            print(f"  {g}")
            all_generated.append(g)
        if len(grids) >= 2:
            distinct_main = len({n for g in grids for n in g.main_numbers})
            max_main_slots = len(grids) * config.main_count
            cov_msg = f"  -> Couverture du lot : {distinct_main}/{max_main_slots} boules distinctes"
            if config.bonus_count > 0:
                distinct_bonus = len({b for g in grids for b in g.bonus_numbers})
                max_bonus_slots = min(len(grids) * config.bonus_count, config.bonus_pool_size)
                cov_msg += f" | {distinct_bonus}/{max_bonus_slots} {config.bonus_label.lower()}(s) distinct(s)"
            print(cov_msg)

    # 4. Export CSV optionnel des grilles
    if args.export_csv:
        try:
            export_path = Path(args.export_csv)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for g in all_generated:
                row_dict: Dict[str, object] = {
                    "strategie": g.strategy,
                    "somme": g.total_sum,
                    "pairs": g.even_count,
                    "impairs": g.odd_count,
                    "bas": g.low_count,
                    "hauts": g.high_count,
                    "ac_value": g.ac_value,
                    "score_anti_partage": g.anti_popularity_score,
                    "score_composite": g.composite_score,
                    "contraintes_relachees": g.constraints_relaxed,
                }
                for i, num in enumerate(g.main_numbers, start=1):
                    row_dict[f"num_{i}"] = num
                for i, bonus in enumerate(g.bonus_numbers, start=1):
                    row_dict[f"bonus_{i}"] = bonus
                rows.append(row_dict)

            pd.DataFrame(rows).to_csv(export_path, index=False, sep=";", encoding="utf-8-sig")
            print(f"\n[OK] Grilles exportées avec succès dans : {export_path.resolve()}")
        except OSError as exc:
            print(f"\n[ERREUR] Impossible d'exporter les grilles : {exc}", file=sys.stderr)
            return 1

    print("\n" + "=" * 84)
    print(" Fin de l'analyse. Jouez de manière responsable. Bons tirages !")
    print("=" * 84 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
