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
import secrets
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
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

    def get_summary_dataframe(self, bonus: bool = False) -> pd.DataFrame:
        """Exporte un résumé statistique complet par numéro sous forme de DataFrame pandas."""
        stats_dict = self._select_stats(bonus)
        if not stats_dict:
            return pd.DataFrame(
                columns=[
                    "Numero", "Frequence", "Frequence_Attendue",
                    "Taux_Sortie_%", "Ecart_Relatif_%", "Retard_Actuel", "Retard_Max_Histo",
                ]
            )

        k = self.config.bonus_count if bonus else self.config.main_count
        pool_size = self.config.bonus_pool_size if bonus else self.config.main_pool_size
        expected_freq = self.total_draws * (k / pool_size)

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
            }
            for s in sorted(stats_dict.values(), key=lambda x: x.number)
        ]
        return pd.DataFrame(rows)


# =====================================================================
# 4. GÉNÉRATEURS DE COMBINAISONS MULTI-STRATÉGIES (POO)
# =====================================================================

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

    @property
    def key(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Clé hashable unique représentant la combinaison."""
        return (tuple(self.main_numbers), tuple(self.bonus_numbers))

    def __str__(self) -> str:
        main_str = " - ".join(f"{n:02d}" for n in sorted(self.main_numbers))
        bonus_str = ""
        if self.bonus_numbers:
            bonus_str = " | Bonus: " + ", ".join(f"{b:02d}" for b in sorted(self.bonus_numbers))
        relaxed_tag = " [contraintes relâchées]" if self.constraints_relaxed else ""
        return (
            f"[{self.strategy:<16}] {main_str}{bonus_str} "
            f"(Somme={self.total_sum:3d}, P/I={self.even_count}/{self.odd_count}, "
            f"B/H={self.low_count}/{self.high_count}){relaxed_tag}"
        )


class GridGenerator:
    """
    Moteur de génération de grilles selon 4 approches distinctes :
    1. Fréquentielle (pondération proportionnelle aux sorties historiques)
    2. Retard / Écart (pondération proportionnelle au temps d'absence)
    3. Équilibrée (Monte-Carlo : score hybride + contraintes de parité, bas/haut & somme)
    4. Aléatoire Cryptographique (secrets / CSPRNG)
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
# 6. INTERFACE LIGNE DE COMMANDE (CLI) & AFFICHAGE
# =====================================================================

def display_dashboard(analyzer: LotteryAnalyzer, top_k: int = 5) -> None:
    """Affiche un tableau de bord statistique complet dans la console."""
    cfg = analyzer.config
    print("\n" + "=" * 84)
    print(f" TABLEAU DE BORD STATISTIQUE : {cfg.name.upper()} ({_pluralize(analyzer.total_draws, 'tirage analysé', 'tirages analysés')})")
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

    # 3. Paires et Triplets fréquents
    print("\n--- COMBINAISONS FRÉQUENTES ---")
    if cfg.main_count >= 2:
        pairs = analyzer.find_frequent_tuples(tuple_size=2, top_n=top_k)
        print(f"  • Top {top_k} Paires les plus fréquentes :")
        for combo, count, pct in pairs:
            print(f"      ({combo[0]:02d}, {combo[1]:02d}) -> {count:3d} apparitions ({pct:.1f}% des tirages)")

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
        choices=["frequent", "delay", "balanced", "crypto", "all"],
        default="all",
        help="Stratégie de génération : frequent, delay, balanced, crypto, all (défaut : all).",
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
        help="Graine optionnelle pour rendre reproductibles les stratégies pondérées (1, 2, 3).",
    )
    parser.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Autorise les doublons parmi les grilles générées d'une même stratégie.",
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

    # Auto-génération si l'utilisateur n'a spécifié aucun fichier et que le fichier de démo n'existe pas
    if using_default_file and not csv_path.exists():
        print(f"[INFO] Aucun fichier spécifié et '{csv_path.name}' absent. Création d'un historique de démonstration...")
        try:
            generated = generate_synthetic_history(csv_path, config, num_draws=350)
            print(f"[OK] Historique de démonstration créé : {generated.resolve()} (350 tirages)")
        except OSError as exc:
            print(f"\n[ERREUR] Impossible de créer le fichier de démonstration : {exc}", file=sys.stderr)
            return 1

    # 1. Chargement et validation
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

    for title, gen_func in strategies_to_run:
        print(f"\n--- {title} ---")
        grids = gen_func()
        for g in grids:
            print(f"  {g}")
            all_generated.append(g)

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
