"""
Modül 3: Genetik Algoritma (GA) ve Eşit Bütçeli Rastgele Arama Kontrolü
=======================================================================

Bu modül evrimsel sistemin "Dış Döngüsünü" yürütür:
Doğrudan robotun adımlarını ezberlemek yerine, Q-Learning ajanının NASIL öğreneceğini
belirleyen 5 genlik kromozomu (alpha, eps_decay, w_goal, w_trap, w_open) evrimleştirir.

Evrim Adımları:
1. Popülasyon Başlatma: 12 rastgele kromozom üretilir.
2. Fitness Değerlendirmesi: Her aday 2 eğitim haritasında 50'şer bölüm eğitilir.
   Kriter: SADECE orijinal ödül üzerinden `0.55 * mean_return + 0.45 * last20_return`.
   Böylece hem hızlı öğrenen hem sonda yüksek puan tutan DNA seçilir.
3. Elitizm: En iyi 2 birey hiç bozulmadan sonraki nesle kopyalanır.
4. Turnuva Seçimi + Blend Crossover + Gauss Mutasyonu: Kalan 10 birey üretilir.
5. Bu döngü 8 nesil (toplam 12 * 8 = 96 aday değerlendirmesi) sürer.
"""

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Sequence

from config import (
    CROSSOVER_RATE,
    ELITISM_COUNT,
    GA_EVAL_EPISODES,
    GENE_BOUNDS,
    GENERATIONS,
    MUTATION_RATE,
    MUTATION_SIGMA_RATIO,
    POPULATION_SIZE,
    TOURNAMENT_SIZE,
)
from environment import GridWorldEnv
from q_learning import Chromosome, train_agent

GENE_KEYS: List[str] = list(GENE_BOUNDS.keys())


@dataclass
class Individual:
    """Popülasyondaki tek bir adayı ve aldığı uygunluk puanını temsil eder."""

    chromosome: Chromosome
    fitness: float = float("-inf")
    mean_return: float = float("-inf")
    success_rate: float = 0.0


@dataclass
class GenerationRecord:
    """Bir neslin istatistik özeti (grafik ve kalıcı nesil tablosu için)."""

    generation: int
    best_fitness: float
    mean_fitness: float
    best_success_rate: float
    best_chromosome: Chromosome


@dataclass
class EvolutionResult:
    """Tamamlanmış GA evriminin çıktısı."""

    best_chromosome: Chromosome
    best_fitness: float
    best_generation: int
    history: List[GenerationRecord]
    evaluations: int
    total_episodes: int = 0


def clamp_gene(gene_key: str, value: float) -> float:
    """Mutasyon/çaprazlama sonrası gen değerinin izin verilen sınırlar içinde kalmasını sağlar."""
    min_val, max_val, _ = GENE_BOUNDS[gene_key]
    return max(min_val, min(max_val, value))


def random_chromosome(rng: random.Random, zero_shaping: bool = False) -> Chromosome:
    """
    Belirlenen alt-üst sınırlar içinde rastgele bir kromozom üretir.
    `zero_shaping=True` olduğunda Ablation testi için pusula genleri (w_*) 0 sabitlenir.
    """
    values: Dict[str, float] = {}
    for key in GENE_KEYS:
        if zero_shaping and key in ("w_goal", "w_trap", "w_open"):
            values[key] = 0.0
        else:
            min_val, max_val, _ = GENE_BOUNDS[key]
            values[key] = rng.uniform(min_val, max_val)
    return Chromosome.from_dict(values)


def evaluate_chromosome(
    chromosome: Chromosome,
    train_envs: Sequence[GridWorldEnv],
    eval_episodes: int,
    eval_seeds: Sequence[int],
) -> Dict[str, float]:
    """
    Bir adayın uygunluk puanını (fitness) hesaplar.

    NEDEN `0.55 * mean_return + 0.45 * last20_return`?
    - Sadece son 20 bölüme baksaydık çok geç öğrenen ama sonda tutanlar ödüllendirilirdi.
    - Sadece ortalamaya baksaydık erken parlayıp sonda kararsızlaşanlar öne çıkabilirdi.
    İkisinin ağırlıklı ortalaması hem HIZLI hem KARARLI öğrenmeyi ödüllendirir.
    """
    score_sum = 0.0
    mean_return_sum = 0.0
    tail_return_sum = 0.0
    success_sum = 0.0
    count = 0

    for env in train_envs:
        for seed in eval_seeds:
            rng = random.Random(seed)
            res = train_agent(env, chromosome, eval_episodes, rng)
            combined = 0.55 * res.mean_return + 0.45 * res.last20_return
            score_sum += combined
            mean_return_sum += res.mean_return
            tail_return_sum += res.last20_return
            success_sum += res.success_rate
            count += 1

    return {
        "fitness": score_sum / count,
        "mean_return": mean_return_sum / count,
        "tail_return": tail_return_sum / count,
        "success_rate": success_sum / count,
    }


def tournament_select(
    population: Sequence[Individual],
    tournament_size: int,
    rng: random.Random,
) -> Individual:
    """Rastgele seçilen `tournament_size` aday arasından en yüksek fitnesslı olanı seçer."""
    best: Optional[Individual] = None
    for _ in range(tournament_size):
        candidate = rng.choice(population)
        if best is None or candidate.fitness > best.fitness:
            best = candidate
    assert best is not None
    return best


def blend_crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    rng: random.Random,
    zero_shaping: bool = False,
) -> Chromosome:
    """BLX-alpha karışım çaprazlaması: İki ebeveynin genlerini ağırlıklı karıştırır."""
    p1_dict = parent1.to_dict()
    p2_dict = parent2.to_dict()
    blend = rng.uniform(-0.1, 1.1)

    child: Dict[str, float] = {}
    for key in GENE_KEYS:
        if zero_shaping and key in ("w_goal", "w_trap", "w_open"):
            child[key] = 0.0
        else:
            raw_val = blend * p1_dict[key] + (1.0 - blend) * p2_dict[key]
            child[key] = clamp_gene(key, raw_val)
    return Chromosome.from_dict(child)


def mutate_chromosome(
    chromosome: Chromosome,
    mutation_rate: float,
    rng: random.Random,
    zero_shaping: bool = False,
) -> Chromosome:
    """Her gene `mutation_rate` olasılıkla Gauss gürültüsü ekleyip sınırlar içinde tutar."""
    values = chromosome.to_dict()
    for key in GENE_KEYS:
        if zero_shaping and key in ("w_goal", "w_trap", "w_open"):
            values[key] = 0.0
            continue
        if rng.random() < mutation_rate:
            min_val, max_val, _ = GENE_BOUNDS[key]
            span = max_val - min_val
            values[key] = clamp_gene(key, values[key] + rng.gauss(0.0, MUTATION_SIGMA_RATIO * span))
    return Chromosome.from_dict(values)


class GeneticAlgorithmRunner:
    """
    Genetik Algoritmayı hem toplu (`experiment.py`) hem adım adım (`server.py`)
    çalıştırabilen durum makineli evrim yürütücüsü.
    """

    def __init__(
        self,
        train_envs: Sequence[GridWorldEnv],
        pop_size: int = POPULATION_SIZE,
        generations: int = GENERATIONS,
        elitism: int = ELITISM_COUNT,
        crossover_rate: float = CROSSOVER_RATE,
        mutation_rate: float = MUTATION_RATE,
        eval_episodes: int = GA_EVAL_EPISODES,
        zero_shaping: bool = False,
        seed: int = 2026,
    ) -> None:
        self.train_envs = list(train_envs)
        self.pop_size = pop_size
        self.generations = generations
        self.elitism = elitism
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.eval_episodes = eval_episodes
        self.zero_shaping = zero_shaping
        self.rng = random.Random(seed)

        self.population: List[Individual] = [
            Individual(chromosome=random_chromosome(self.rng, zero_shaping=zero_shaping))
            for _ in range(pop_size)
        ]
        self.current_gen: int = 0
        self.evaluations: int = 0
        self.total_episodes: int = 0
        self.history: List[GenerationRecord] = []
        self.best_overall: Optional[Individual] = None
        self.best_generation: int = 1
        self.done: bool = False

    def step_generation(self) -> GenerationRecord:
        """Tek bir nesli değerlendirir, kayıt altına alır ve sonraki nesli üretir."""
        if self.done:
            return self.history[-1]

        gen = self.current_gen
        # Aynı nesil içindeki 12 adayı aynı kayma tohumlarıyla yarıştırarak adalet sağlar (paired seeds).
        eval_seeds = [1000 + gen * 31 + 1, 1000 + gen * 31 + 2]

        for ind in self.population:
            metrics = evaluate_chromosome(ind.chromosome, self.train_envs, self.eval_episodes, eval_seeds)
            ind.fitness = metrics["fitness"]
            ind.mean_return = metrics["mean_return"]
            ind.success_rate = metrics["success_rate"]
            self.evaluations += 1
            # Her aday: eğitim haritası sayısı x eval_seed sayısı x eval_episodes
            self.total_episodes += len(self.train_envs) * len(eval_seeds) * self.eval_episodes

        self.population.sort(key=lambda ind: ind.fitness, reverse=True)
        best_of_gen = self.population[0]
        mean_fitness = sum(ind.fitness for ind in self.population) / len(self.population)

        if self.best_overall is None or best_of_gen.fitness > self.best_overall.fitness:
            self.best_overall = Individual(
                chromosome=Chromosome.from_dict(best_of_gen.chromosome.to_dict()),
                fitness=best_of_gen.fitness,
                mean_return=best_of_gen.mean_return,
                success_rate=best_of_gen.success_rate,
            )
            self.best_generation = gen + 1

        record = GenerationRecord(
            generation=gen + 1,
            best_fitness=best_of_gen.fitness,
            mean_fitness=mean_fitness,
            best_success_rate=best_of_gen.success_rate,
            best_chromosome=Chromosome.from_dict(best_of_gen.chromosome.to_dict()),
        )
        self.history.append(record)

        if gen >= self.generations - 1:
            self.done = True
            return record

        # Elitizm: En başarılı `self.elitism` bireyi doğrudan koru.
        next_population: List[Individual] = [
            Individual(chromosome=Chromosome.from_dict(self.population[i].chromosome.to_dict()))
            for i in range(self.elitism)
        ]

        # Geri kalan boşlukları turnuva seçimi + çaprazlama + mutasyonla doldur.
        while len(next_population) < self.pop_size:
            parent1 = tournament_select(self.population, TOURNAMENT_SIZE, self.rng).chromosome
            parent2 = tournament_select(self.population, TOURNAMENT_SIZE, self.rng).chromosome
            if self.rng.random() < self.crossover_rate:
                child = blend_crossover(parent1, parent2, self.rng, zero_shaping=self.zero_shaping)
            else:
                child = Chromosome.from_dict(parent1.to_dict())
            child = mutate_chromosome(child, self.mutation_rate, self.rng, zero_shaping=self.zero_shaping)
            next_population.append(Individual(chromosome=child))

        self.population = next_population
        self.current_gen += 1
        return record


def run_genetic_evolution(
    train_envs: Sequence[GridWorldEnv],
    pop_size: int = POPULATION_SIZE,
    generations: int = GENERATIONS,
    elitism: int = ELITISM_COUNT,
    crossover_rate: float = CROSSOVER_RATE,
    mutation_rate: float = MUTATION_RATE,
    eval_episodes: int = GA_EVAL_EPISODES,
    zero_shaping: bool = False,
    seed: int = 101,
) -> EvolutionResult:
    """GA evrimini baştan sona çalıştırıp şampiyon kromozomu döndürür."""
    runner = GeneticAlgorithmRunner(
        train_envs=train_envs,
        pop_size=pop_size,
        generations=generations,
        elitism=elitism,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        eval_episodes=eval_episodes,
        zero_shaping=zero_shaping,
        seed=seed,
    )
    while not runner.done:
        runner.step_generation()

    assert runner.best_overall is not None
    return EvolutionResult(
        best_chromosome=runner.best_overall.chromosome,
        best_fitness=runner.best_overall.fitness,
        best_generation=runner.best_generation,
        history=runner.history,
        evaluations=runner.evaluations,
        total_episodes=runner.total_episodes,
    )


def run_random_search(
    train_envs: Sequence[GridWorldEnv],
    budget: int = POPULATION_SIZE * GENERATIONS,
    eval_episodes: int = GA_EVAL_EPISODES,
    seed: int = 202,
) -> Dict[str, object]:
    """
    Bilimsel kontrol grubu: Genetik Algoritma ile birebir AYNI değerlendirme
    bütçesini (varsayılan 96 aday) kullanarak evrim olmadan rastgele arama yapar.
    """
    rng = random.Random(seed)
    eval_seeds = [3001, 3002]
    best_chromosome: Optional[Chromosome] = None
    best_fitness = float("-inf")

    for _ in range(budget):
        cand = random_chromosome(rng, zero_shaping=False)
        metrics = evaluate_chromosome(cand, train_envs, eval_episodes, eval_seeds)
        if metrics["fitness"] > best_fitness:
            best_fitness = metrics["fitness"]
            best_chromosome = cand

    assert best_chromosome is not None
    total_episodes = budget * len(train_envs) * len(eval_seeds) * eval_episodes
    return {
        "best_chromosome": best_chromosome,
        "best_fitness": best_fitness,
        "evaluations": budget,
        "total_episodes": total_episodes,
    }
