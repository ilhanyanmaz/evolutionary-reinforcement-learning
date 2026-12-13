"""
Birim Testleri (AIMA Proje 08 Python ERL)
========================================
Çalıştırmak için:
    python -m unittest discover -s tests -v
"""

import random
import unittest

from config import GENE_BOUNDS, MAPS
from environment import GridWorldEnv
from genetic_algorithm import GeneticAlgorithmRunner
from q_learning import (
    BASELINE_CHROMOSOME,
    Chromosome,
    compute_potential,
    create_q_table,
    run_episode,
    select_action,
)


class TestErlCore(unittest.TestCase):
    def test_all_maps_are_solvable(self) -> None:
        """Tüm haritaların tuzaklara basmadan BFS ile çözülebildiğini doğrular."""
        for map_key in MAPS:
            env = GridWorldEnv(map_key)
            self.assertGreater(env.shortest_path_len, 0)

    def test_terminal_states_have_zero_potential(self) -> None:
        """Ng ve ark. (1999) teoremi gereği G ve X karelerinde Phi(s) = 0 olmalıdır."""
        env = GridWorldEnv("train_maze")
        chrom = Chromosome(alpha=0.5, eps_decay=0.95, w_goal=9.0, w_trap=6.0, w_open=2.0)

        goal_state = env.state_index(*env.goal)  # type: ignore[misc]
        self.assertEqual(compute_potential(env, goal_state, chrom), 0.0)

        for trap in env.traps:
            trap_state = env.state_index(*trap)
            self.assertEqual(compute_potential(env, trap_state, chrom), 0.0)

    def test_shaping_does_not_leak_into_original_return(self) -> None:
        """İçsel pusula ödül verse bile original_return sadece ortam ödülünü saymalıdır."""
        env = GridWorldEnv("train_maze", slip_prob=0.0, max_steps=15)
        chrom = Chromosome(alpha=0.5, eps_decay=0.95, w_goal=10.0, w_trap=8.0, w_open=4.0)
        q_table = create_q_table(env.num_states)
        res = run_episode(env, q_table, chrom, epsilon=1.0, rng=random.Random(42))

        self.assertNotEqual(res.total_shaping, 0.0)
        if res.reached_goal:
            expected_return = 100.0 - (res.steps - 1)
        elif res.hit_trap:
            expected_return = -35.0 - (res.steps - 1)
        else:
            expected_return = -float(res.steps)
        self.assertAlmostEqual(res.original_return, expected_return, places=6)

    def test_select_action_is_greedy_when_epsilon_zero(self) -> None:
        """epsilon=0.0 iken ajan istisnasız en yüksek Q değerli aksiyonu seçer."""
        q_row = [1.0, 7.5, -2.0, 3.0]
        rng = random.Random(123)
        for _ in range(20):
            self.assertEqual(select_action(q_row, epsilon=0.0, rng=rng), 1)

    def test_ga_elitism_bounds_zero_shaping_and_determinism(self) -> None:
        """GA sınırları korur, zero_shaping=True iken w_*=0 tutar ve aynı seed ile deterministiktir."""
        train_envs = [GridWorldEnv("train_maze"), GridWorldEnv("train_gauntlet")]

        r1 = GeneticAlgorithmRunner(train_envs, pop_size=6, generations=3, eval_episodes=20, seed=99)
        r2 = GeneticAlgorithmRunner(train_envs, pop_size=6, generations=3, eval_episodes=20, seed=99)
        while not r1.done:
            r1.step_generation()
            r2.step_generation()

        assert r1.best_overall is not None and r2.best_overall is not None
        self.assertEqual(r1.best_overall.chromosome.to_dict(), r2.best_overall.chromosome.to_dict())

        for key, val in r1.best_overall.chromosome.to_dict().items():
            min_v, max_v, _ = GENE_BOUNDS[key]
            self.assertGreaterEqual(val, min_v)
            self.assertLessEqual(val, max_v)

        abl = GeneticAlgorithmRunner(
            train_envs, pop_size=5, generations=2, eval_episodes=15, zero_shaping=True, seed=55
        )
        while not abl.done:
            abl.step_generation()
        assert abl.best_overall is not None
        self.assertEqual(abl.best_overall.chromosome.w_goal, 0.0)
        self.assertEqual(abl.best_overall.chromosome.w_trap, 0.0)
        self.assertEqual(abl.best_overall.chromosome.w_open, 0.0)

        # Baseline sabitinin değişmediğini doğrula
        self.assertEqual(BASELINE_CHROMOSOME.w_goal, 0.0)


if __name__ == "__main__":
    unittest.main()
