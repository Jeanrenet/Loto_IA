"""
Suite de tests unitaires complète pour le module lottery_analyzer.
Couvre : configuration, parsing/validation CSV, statistiques, test du Chi-2,
générateurs de grilles (contraintes, reproductibilité, unicité) et CLI.
"""

import io
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pandas as pd

from lottery_analyzer import (
    PRESET_GAMES,
    GameConfig,
    GridGenerator,
    LotteryAnalyzer,
    LotteryDataLoader,
    StrategyBacktester,
    _chi2_survival_function,
    _parse_french_date,
    compute_ac_value,
    compute_anti_popularity_score,
    generate_synthetic_history,
    parse_akroweb_loto_html,
    run_cli,
)


class TestGameConfig(unittest.TestCase):
    def test_loto_theoretical_stats(self):
        cfg = PRESET_GAMES["loto"]
        # Loto 5/49 : mu = 5 * 25 = 125 ; var = 5 * ((49^2 - 1)/12) * (44/48) = 916.6667
        self.assertEqual(cfg.theoretical_expected_sum, 125.0)
        self.assertAlmostEqual(cfg.theoretical_std_sum, math.sqrt(5 * 200 * (44 / 48)), places=8)
        self.assertEqual(cfg.low_threshold, 25)
        self.assertEqual(cfg.main_pool_size, 49)
        self.assertEqual(cfg.bonus_pool_size, 10)

    def test_zero_bonus_game(self):
        cfg = GameConfig(name="Sans Bonus", main_count=6, main_min=1, main_max=45, bonus_count=0)
        self.assertEqual(list(cfg.bonus_range), [])
        self.assertEqual(cfg.bonus_pool_size, 0)

    def test_invalid_configs_raise(self):
        with self.assertRaises(ValueError):
            GameConfig(name="", main_count=5, main_min=1, main_max=49)
        with self.assertRaises(ValueError):
            GameConfig(name="BadRange", main_count=5, main_min=50, main_max=10)
        with self.assertRaises(ValueError):
            GameConfig(name="TooMany", main_count=10, main_min=1, main_max=5)
        with self.assertRaises(ValueError):
            GameConfig(name="NegBonus", main_count=5, main_min=1, main_max=49, bonus_count=-1)
        with self.assertRaises(ValueError):
            GameConfig(name="BadBonusCount", main_count=5, main_min=1, main_max=49, bonus_count=5, bonus_min=1, bonus_max=3)


class TestChi2Math(unittest.TestCase):
    def test_known_survival_values(self):
        # df=1, chi2=3.8414588 -> p ≈ 0.05
        self.assertAlmostEqual(_chi2_survival_function(3.8414588, 1), 0.05, places=4)
        # df=2 -> loi exponentielle Exp(1/2) : P(X >= x) = exp(-x/2)
        self.assertAlmostEqual(_chi2_survival_function(2.0, 2), math.exp(-1.0), places=10)
        self.assertAlmostEqual(_chi2_survival_function(6.0, 2), math.exp(-3.0), places=10)
        # df=10, chi2=18.307038 -> p ≈ 0.05 (branche série : x=9.15 > a+1=6 -> Lentz)
        self.assertAlmostEqual(_chi2_survival_function(18.307038, 10), 0.05, places=4)
        # Branche série : x < a + 1 (df=48 -> a=24, chi2=30 -> x=15 < 25)
        p_small = _chi2_survival_function(30.0, 48)
        self.assertGreater(p_small, 0.95)
        self.assertLess(p_small, 1.0)
        # Cas limites
        self.assertEqual(_chi2_survival_function(0.0, 10), 1.0)
        self.assertEqual(_chi2_survival_function(5.0, 0), 1.0)


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        self.config = PRESET_GAMES["loto"]

    def _make_valid_rows(self, n: int = 8) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "date_de_tirage": f"{i + 1:02d}/01/2026",
                "boule_1": 1, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 5 + i,
                "numero_chance": (i % 10) + 1,
            }
            for i in range(n)
        ])

    def test_fdj_yyyymmdd_integer_dates_and_sorting(self):
        # Les CSV FDJ contiennent parfois des dates entières YYYYMMDD en ordre décroissant
        rows = []
        for idx, ymd in enumerate([20260110, 20260105, 20260101, 20260108, 20260103, 20260112]):
            rows.append({
                "date_de_tirage": ymd,
                "boule_1": 1, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 10 + idx,
                "numero_chance": 5,
            })
        df = pd.DataFrame(rows)
        loader = LotteryDataLoader(self.config)
        clean = loader.normalize_dataframe(df)

        self.assertEqual(clean["draw_date"].iloc[0], pd.Timestamp("2026-01-01"))
        self.assertEqual(clean["draw_date"].iloc[-1], pd.Timestamp("2026-01-12"))
        # Le tirage 20260101 (idx=2 -> boule_5=12) doit être en premier
        self.assertEqual(clean["num_5"].iloc[0], 12)
        # Le tirage 20260112 (idx=5 -> boule_5=15) doit être en dernier
        self.assertEqual(clean["num_5"].iloc[-1], 15)

    def test_iso_dates_and_accented_columns(self):
        rows = [
            {
                "Date": f"2026-02-{i + 1:02d}",
                "boule_1": 1, "boule_2": 10, "boule_3": 20, "boule_4": 30, "boule_5": 40 + i,
                "Numéro_Chance": (i % 10) + 1,
            }
            for i in range(6)
        ]
        loader = LotteryDataLoader(self.config)
        clean = loader.normalize_dataframe(pd.DataFrame(rows))
        self.assertEqual(len(clean), 6)
        self.assertIn("bonus_1", clean.columns)
        self.assertEqual(clean["draw_date"].iloc[0], pd.Timestamp("2026-02-01"))

    def test_invalid_rows_filtered_out(self):
        df = self._make_valid_rows(6)
        bad_rows = pd.DataFrame([
            # Hors bornes (boule 50 pour Loto max 49)
            {"date_de_tirage": "20/01/2026", "boule_1": 1, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 50, "numero_chance": 1},
            # Doublon sur la même ligne (boule 2 en double)
            {"date_de_tirage": "21/01/2026", "boule_1": 2, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 5, "numero_chance": 1},
            # Bonus hors bornes (chance 11 > 10)
            {"date_de_tirage": "22/01/2026", "boule_1": 1, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 5, "numero_chance": 11},
            # Float non entier
            {"date_de_tirage": "23/01/2026", "boule_1": 1.5, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 5, "numero_chance": 1},
            # Date invalide
            {"date_de_tirage": "pas-une-date", "boule_1": 1, "boule_2": 2, "boule_3": 3, "boule_4": 4, "boule_5": 5, "numero_chance": 1},
        ])
        combined = pd.concat([df, bad_rows], ignore_index=True)

        loader = LotteryDataLoader(self.config)
        clean = loader.normalize_dataframe(combined)
        self.assertEqual(len(clean), 6)
        self.assertIsNotNone(loader.last_report)
        self.assertEqual(loader.last_report.dropped_rows, 5)
        self.assertEqual(loader.last_report.valid_rows, 6)

    def test_missing_file_and_empty_csv_errors(self):
        loader = LotteryDataLoader(self.config)
        with self.assertRaises(FileNotFoundError):
            loader.load_csv("fichier_qui_nexiste_pas_12345.csv")

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.csv"
            empty_path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                loader.load_csv(empty_path)

    def test_wrong_explicit_column_counts_raise(self):
        df = self._make_valid_rows(6)
        loader = LotteryDataLoader(self.config)
        with self.assertRaises(ValueError):
            loader.normalize_dataframe(df, main_cols=["boule_1", "boule_2"])
        with self.assertRaises(KeyError):
            loader.normalize_dataframe(df, main_cols=["boule_1", "boule_2", "boule_3", "boule_4", "inexistante"])

    def test_csv_without_bonus_column_does_not_crash_pipeline(self):
        df = self._make_valid_rows(10).drop(columns=["numero_chance"])
        loader = LotteryDataLoader(self.config)
        clean = loader.normalize_dataframe(df)
        self.assertNotIn("bonus_1", clean.columns)

        analyzer = LotteryAnalyzer(clean, self.config)
        self.assertFalse(analyzer.has_bonus_data)
        self.assertEqual(analyzer.bonus_stats, {})

        # Les 6 stratégies doivent fonctionner sans KeyError même si bonus absent du CSV
        gen = GridGenerator(analyzer, seed=42)
        for fn in (
            gen.generate_frequent,
            gen.generate_delay,
            gen.generate_balanced,
            gen.generate_random_crypto,
            gen.generate_smart_ensemble,
            gen.generate_anti_popularity,
        ):
            grids = fn(count=2)
            self.assertEqual(len(grids), 2)
            for g in grids:
                self.assertEqual(len(g.bonus_numbers), 1)
                self.assertIn(g.bonus_numbers[0], self.config.bonus_range)


class TestAnalyzerAndGenerator(unittest.TestCase):
    def setUp(self):
        self.config = PRESET_GAMES["loto"]
        # Dataset contrôlé de 10 tirages (indices 0..9) :
        # - Numéro 7 : apparaît aux indices 0, 4, 9 -> freq=3, current_delay=0, gaps=[0, 3, 4, 0] -> max_delay=4
        # - Numéro 1 : apparaît à l'indice 1 seulement -> freq=1, current_delay=8, gaps=[1, 8] -> max_delay=8
        # - Numéro 49 : 0 sorties -> freq=0, current_delay=10, max_delay=10
        draws = []
        for i in range(10):
            main_nums = [2, 3, 4, 5, 6]
            if i in (0, 4, 9):
                main_nums[0] = 7
            if i == 1:
                main_nums[1] = 1
            draws.append({
                "date_de_tirage": f"{i + 1:02d}/01/2026",
                "boule_1": main_nums[0],
                "boule_2": main_nums[1],
                "boule_3": main_nums[2],
                "boule_4": main_nums[3],
                "boule_5": main_nums[4],
                "numero_chance": (i % 10) + 1,
            })
        self.df = pd.DataFrame(draws)

    def test_analyzer_frequencies_delays_and_max_delay(self):
        analyzer = LotteryAnalyzer(self.df, self.config)

        stat_7 = analyzer.main_stats[7]
        self.assertEqual(stat_7.frequency, 3)
        self.assertEqual(stat_7.current_delay, 0)
        self.assertEqual(stat_7.max_delay, 4)
        self.assertEqual(stat_7.last_draw_index, 9)

        stat_1 = analyzer.main_stats[1]
        self.assertEqual(stat_1.frequency, 1)
        self.assertEqual(stat_1.current_delay, 8)
        self.assertEqual(stat_1.max_delay, 8)

        stat_49 = analyzer.main_stats[49]
        self.assertEqual(stat_49.frequency, 0)
        self.assertEqual(stat_49.current_delay, 10)
        self.assertEqual(stat_49.max_delay, 10)
        self.assertEqual(stat_49.last_draw_index, -1)

    def test_frequent_tuples_and_validation(self):
        analyzer = LotteryAnalyzer(self.df, self.config)
        pairs = analyzer.find_frequent_tuples(tuple_size=2, top_n=5)
        self.assertGreater(len(pairs), 0)
        # (4, 5), (4, 6), (5, 6) apparaissent dans les 10 tirages (100%)
        top_pair, count, pct = pairs[0]
        self.assertEqual(top_pair, (4, 5))
        self.assertEqual(count, 10)
        self.assertAlmostEqual(pct, 100.0)

        with self.assertRaises(ValueError):
            analyzer.find_frequent_tuples(tuple_size=0)
        with self.assertRaises(ValueError):
            analyzer.find_frequent_tuples(tuple_size=6)

    def test_uniformity_chi2_and_distribution_stats(self):
        # Dataset très biaisé -> Chi-2 doit rejeter l'uniformité (p < 0.05)
        analyzer = LotteryAnalyzer(self.df, self.config)
        chi2_biased = analyzer.compute_uniformity_test(bonus=False)
        self.assertFalse(chi2_biased.is_uniform_at_5pct)
        self.assertLess(chi2_biased.p_value, 0.001)

        # Bonus dans setUp : chaque numéro 1..10 sort exactement 1 fois -> Chi-2 == 0, p == 1.0
        chi2_bonus = analyzer.compute_uniformity_test(bonus=True)
        self.assertAlmostEqual(chi2_bonus.statistic, 0.0, places=10)
        self.assertAlmostEqual(chi2_bonus.p_value, 1.0, places=10)
        self.assertTrue(chi2_bonus.is_uniform_at_5pct)

        dist = analyzer.get_distribution_stats()
        self.assertEqual(dist.theoretical_mean_sum, 125.0)
        self.assertGreater(dist.max_sum, dist.min_sum)

        summary = analyzer.get_summary_dataframe()
        self.assertEqual(len(summary), 49)
        self.assertIn("Frequence_Attendue", summary.columns)
        self.assertIn("Ecart_Relatif_%", summary.columns)

    def test_generators_validity_seed_reproducibility_and_uniqueness(self):
        analyzer = LotteryAnalyzer(self.df, self.config)
        gen1 = GridGenerator(analyzer, seed=12345)
        gen2 = GridGenerator(analyzer, seed=12345)

        # Reproductibilité stricte des stratégies pondérées avec même graine
        for method_name in ("generate_frequent", "generate_delay", "generate_balanced"):
            g1 = getattr(gen1, method_name)(count=5)
            g2 = getattr(gen2, method_name)(count=5)
            self.assertEqual([g.key for g in g1], [g.key for g in g2])
            # Unicité garantie dans le lot
            self.assertEqual(len({g.key for g in g1}), 5)

        # Vérification stricte des contraintes de la stratégie équilibrée
        balanced = gen1.generate_balanced(count=10, sum_std_factor=1.5, check_low_high=True)
        mu = self.config.theoretical_expected_sum
        sigma = self.config.theoretical_std_sum
        min_s, max_s = math.floor(mu - 1.5 * sigma), math.ceil(mu + 1.5 * sigma)

        for g in balanced:
            self.assertFalse(g.constraints_relaxed)
            self.assertEqual(len(g.main_numbers), self.config.main_count)
            self.assertEqual(len(set(g.main_numbers)), self.config.main_count)
            self.assertGreaterEqual(g.total_sum, min_s)
            self.assertLessEqual(g.total_sum, max_s)
            self.assertIn(g.even_count, (2, 3))
            self.assertIn(g.low_count, (2, 3))
            self.assertEqual(g.low_count + g.high_count, 5)
            # Aucun triplet consécutif
            nums = g.main_numbers
            self.assertFalse(any(nums[i] + 1 == nums[i + 1] and nums[i + 1] + 1 == nums[i + 2] for i in range(3)))

        # Stratégie cryptographique
        crypto_grids = gen1.generate_random_crypto(count=5)
        self.assertEqual(len(crypto_grids), 5)
        for g in crypto_grids:
            self.assertEqual(len(set(g.main_numbers)), 5)
            self.assertEqual(len(g.bonus_numbers), 1)

    def test_euromillions_and_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            euro_csv = tmp / "euro.csv"
            out_grids = tmp / "sub" / "grids.csv"
            out_stats = tmp / "sub" / "stats.csv"

            generate_synthetic_history(euro_csv, PRESET_GAMES["euromillions"], num_draws=80)

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                rc = run_cli([
                    "-f", str(euro_csv),
                    "-g", "euromillions",
                    "-s", "all",
                    "-n", "2",
                    "--seed", "99",
                    "--export-csv", str(out_grids),
                    "--export-stats", str(out_stats),
                    "--no-disclaimer",
                ])

            self.assertEqual(rc, 0, msg=stderr_buf.getvalue())
            self.assertTrue(out_grids.is_file())
            self.assertTrue(out_stats.is_file())

            grids_df = pd.read_csv(out_grids, sep=";")
            self.assertEqual(len(grids_df), 12)  # 6 stratégies * 2 grilles
            self.assertIn("bonus_2", grids_df.columns)
            self.assertIn("bas", grids_df.columns)
            self.assertIn("score_anti_partage", grids_df.columns)

            stats_df = pd.read_csv(out_stats, sep=";")
            self.assertEqual(len(stats_df), 50)
            self.assertIn("Prob_Bayesienne_%", stats_df.columns)
            self.assertIn("Score_EWMA_%", stats_df.columns)

    def test_advanced_analytics_and_anti_popularity(self):
        analyzer = LotteryAnalyzer(self.df, self.config)

        # Probabilités Bayésiennes somment à 1 et sont strictement positives même pour freq=0
        bayes = analyzer.compute_bayesian_probabilities(alpha=1.0)
        self.assertAlmostEqual(sum(bayes.values()), 1.0, places=8)
        self.assertGreater(bayes[49], 0.0)
        self.assertGreater(bayes[7], bayes[49])

        # EWMA dans [0, 1] et reflète la présence récente (7 sorti au dernier tirage)
        ewma = analyzer.compute_ewma_scores(half_life=5.0)
        self.assertGreater(ewma[7], ewma[1])
        self.assertAlmostEqual(ewma[49], 0.0, places=8)

        # Survie géométrique du retard croît avec le retard
        surv = analyzer.compute_delay_survival_scores()
        self.assertEqual(surv[7], 0.0)  # retard = 0
        self.assertGreater(surv[49], surv[1])

        # Matrice PMI symétrique et diagonale nulle
        pmi, idx = analyzer.compute_pmi_matrix()
        self.assertEqual(pmi.shape, (49, 49))
        self.assertEqual(pmi[idx[7], idx[7]], 0.0)
        self.assertAlmostEqual(pmi[idx[4], idx[5]], pmi[idx[5], idx[4]], places=10)

        top_pmi = analyzer.get_top_pmi_pairs(top_n=3, min_cooccurrences=2)
        self.assertGreater(len(top_pmi), 0)

        # Anti-Partage : une grille bien répartie avec numéros > 31 bat largement une suite dates
        good_grid = [4, 17, 29, 38, 46]
        birthday_arith = [5, 10, 15, 20, 25]
        consec_low = [1, 2, 3, 4, 5]
        self.assertGreater(compute_anti_popularity_score(good_grid, self.config), 85.0)
        self.assertLess(compute_anti_popularity_score(birthday_arith, self.config), 30.0)
        self.assertLess(compute_anti_popularity_score(consec_low, self.config), 20.0)

    def test_smart_ensemble_anti_popularity_and_backtester(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "loto_bt.csv"
            generate_synthetic_history(csv_path, self.config, num_draws=60)
            loader = LotteryDataLoader(self.config)
            df = loader.load_csv(csv_path)
            analyzer = LotteryAnalyzer(df, self.config)

            # Reproductibilité stricte de Smart Ensemble avec même graine
            gen1 = GridGenerator(analyzer, seed=77)
            gen2 = GridGenerator(analyzer, seed=77)
            s1 = gen1.generate_smart_ensemble(count=3)
            s2 = gen2.generate_smart_ensemble(count=3)
            self.assertEqual([g.key for g in s1], [g.key for g in s2])
            self.assertEqual(len({g.key for g in s1}), 3)
            for g in s1:
                self.assertEqual(len(set(g.main_numbers)), 5)
                self.assertIsNotNone(g.anti_popularity_score)
                self.assertIsNotNone(g.composite_score)

            # Anti-Partage EV
            ap = gen1.generate_anti_popularity(count=3, min_anti_score=80.0)
            self.assertEqual(len(ap), 3)
            for g in ap:
                self.assertGreaterEqual(g.anti_popularity_score, 80.0)

            # Backtester walk-forward + CLI --backtest
            bt = StrategyBacktester(df, self.config, seed=42)
            results = bt.run(window=10, grids_per_draw=1, strategies=["smart", "anti_pop", "crypto"])
            self.assertEqual(len(results), 3)
            for r in results:
                self.assertEqual(r.draws_tested, 10)
                self.assertAlmostEqual(r.theoretical_random_hits, 25.0 / 49.0, places=6)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_bt = run_cli([
                    "-f", str(csv_path),
                    "-g", "loto",
                    "-s", "smart",
                    "-n", "2",
                    "--backtest", "10",
                    "--seed", "42",
                    "--no-disclaimer",
                ])
            self.assertEqual(rc_bt, 0)

    def test_cli_custom_game_and_error_return_code(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            custom_csv = tmp / "custom.csv"
            cfg = GameConfig(name="Custom 4/20", main_count=4, main_min=1, main_max=20, bonus_count=0)
            generate_synthetic_history(custom_csv, cfg, num_draws=40)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_ok = run_cli([
                    "-f", str(custom_csv),
                    "-g", "custom",
                    "--main-count", "4",
                    "--main-min", "1",
                    "--main-max", "20",
                    "--bonus-count", "0",
                    "-n", "2",
                    "--no-disclaimer",
                ])
                rc_err = run_cli(["-f", str(tmp / "missing.csv"), "--no-disclaimer"])

            self.assertEqual(rc_ok, 0)
            self.assertEqual(rc_err, 1)

    def test_akroweb_html_parser_and_french_dates(self):
        self.assertEqual(_parse_french_date("28 novembre 2026"), "28/11/2026")
        self.assertEqual(_parse_french_date("1er février 2025"), "01/02/2025")
        self.assertEqual(_parse_french_date("15 août 2024"), "15/08/2024")
        self.assertIsNone(_parse_french_date("Samedi"))

        sample_html = """
        <table>
          <tr class="fonce"><td width="30"></td> <!--<td width="70">L</td> <td width="200">0</td>-->
            <td>Samedi</td><td>28 novembre 2026</td><td></td>
            <td>15</td><td>24</td><td>32</td><td>41</td><td>49</td><td class="font-blue">3</td></tr>
          <tr class="blanc"><td width="30"></td>
            <td>Mercredi</td><td>25 novembre 2026</td><td></td>
            <td>9</td><td>15</td><td>20</td><td>35</td><td>42</td><td class="font-blue">8</td></tr>
          <tr class="fonce"><td width="30"></td>
            <td>Lundi</td><td>23 novembre 2026</td><td></td>
            <td>2</td><td>10</td><td>24</td><td>30</td><td>45</td><td class="font-blue">1</td></tr>
          <tr class="blanc"><td width="30"></td>
            <td>Samedi</td><td>21 novembre 2026</td><td></td>
            <td>7</td><td>12</td><td>25</td><td>40</td><td>44</td><td class="font-blue">5</td></tr>
          <tr class="fonce"><td width="30"></td>
            <td>Mercredi</td><td>18 novembre 2026</td><td></td>
            <td>3</td><td>11</td><td>19</td><td>27</td><td>38</td><td class="font-blue">9</td></tr>
        </table>
        """
        raw_df = parse_akroweb_loto_html(sample_html)
        self.assertEqual(len(raw_df), 5)
        loader = LotteryDataLoader(self.config)
        clean = loader.normalize_dataframe(raw_df)
        self.assertEqual(len(clean), 5)
        # Tri chronologique : 18/11/2026 en premier, 28/11/2026 en dernier
        self.assertEqual(clean["draw_date"].iloc[0], pd.Timestamp("2026-11-18"))
        self.assertEqual(clean["draw_date"].iloc[-1], pd.Timestamp("2026-11-28"))
        self.assertEqual(list(clean.iloc[-1][["num_1", "num_2", "num_3", "num_4", "num_5"]]), [15, 24, 32, 41, 49])
        self.assertEqual(int(clean.iloc[-1]["bonus_1"]), 3)

    def test_markov_ac_value_and_diverse_bonus_coverage(self):
        # Complexité arithmétique AC : suite arithmétique -> 0 ; grille complexe -> 6
        self.assertEqual(compute_ac_value([5, 10, 15, 20, 25]), 0)
        self.assertEqual(compute_ac_value([1, 2, 3, 4, 5]), 0)
        self.assertEqual(compute_ac_value([3, 11, 24, 38, 47]), 6)

        analyzer = LotteryAnalyzer(self.df, self.config)
        markov = analyzer.compute_markov_transition_scores()
        self.assertEqual(len(markov), 49)
        self.assertTrue(all(0.0 < v < 1.0 for v in markov.values()))
        # Les numéros 4, 5, 6 sortent à chaque tirage -> forte probabilité de transition
        self.assertGreater(markov[4], markov[49])

        last_date, last_main, last_bonus = analyzer.get_last_draw()
        self.assertEqual(last_date, pd.Timestamp("2026-01-10"))
        self.assertEqual(last_main, [3, 4, 5, 6, 7])
        self.assertEqual(last_bonus, [10])

        # Couverture bonus diversifiée : 5 grilles -> 5 numéros Chance distincts
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "loto_cov.csv"
            generate_synthetic_history(csv_path, self.config, num_draws=50)
            df = LotteryDataLoader(self.config).load_csv(csv_path)
            az = LotteryAnalyzer(df, self.config)
            hist_set = az.get_historical_main_set()
            gen = GridGenerator(az, seed=2026)

            smart_grids = gen.generate_smart_ensemble(count=5)
            self.assertEqual(len({g.bonus_numbers[0] for g in smart_grids}), 5)
            for g in smart_grids:
                self.assertGreaterEqual(g.ac_value, 4)
                self.assertNotIn(tuple(g.main_numbers), hist_set)

            ap_grids = gen.generate_anti_popularity(count=5)
            self.assertEqual(len({g.bonus_numbers[0] for g in ap_grids}), 5)
            for g in ap_grids:
                self.assertNotIn(tuple(g.main_numbers), hist_set)


if __name__ == "__main__":
    unittest.main()
