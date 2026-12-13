"""
Modül 2: Tabular Q-Learning ve Potential-Based Reward Shaping (PBRS)
====================================================================

Bu modül evrimsel sistemin "İç Döngüsünü" (bireyin kendi hayatındaki öğrenmeyi) yürütür.

İçerdiği İki Ana Konsept:
1. Q-Learning (Bellman / TD Güncellemesi):
   Q(s, a) <- Q(s, a) + alpha * [ r_total + gamma * max_a' Q(s', a') - Q(s, a) ]

2. Potential-Based Reward Shaping (Ng, Harada & Russell, 1999):
   F(s, s') = gamma * Phi(s') - Phi(s)

   NEDEN SADECE '+ Phi(s')' DEĞİL DE 'gamma * Phi(s') - Phi(s)' KULLANIYORUZ?
   Eğer sadece '+ Phi(s')' ekleseydik ajan hedefe gitmek yerine yüksek Phi değerli iki
   kare arasında sürekli ileri-geri yürüyüp sonsuz puan toplayabilirdi (reward hacking).
   Fark formülü ise herhangi bir kapalı döngüde toplam katkıyı ~0 yapar ve optimal
   politikanın matematiksel olarak DEĞİŞMEMESİNİ (policy invariance) garanti eder.
"""

from dataclasses import asdict, dataclass
import random
from typing import Dict, List, Optional

from config import BASELINE_PARAMS, EPS_MIN, EPS_START, GAMMA
from environment import GridWorldEnv


@dataclass(frozen=True)
class Chromosome:
    """Genetik Algoritmanın evrimleştirdiği 5 genlik ajan DNA'sı."""

    alpha: float      # Öğrenme oranı (yeni bilginin eski bilgiyi ne hızla güncelleyeceği)
    eps_decay: float  # Keşif azalma katsayısı (bölüm başına epsilon çarpanı)
    w_goal: float     # İçsel pusulada hedefe yakınlık ağırlığı
    w_trap: float     # İçsel pusulada tuzaktan uzaklık ağırlığı
    w_open: float     # İçsel pusulada açık alan ağırlığı

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "Chromosome":
        return cls(
            alpha=float(data["alpha"]),
            eps_decay=float(data["eps_decay"]),
            w_goal=float(data["w_goal"]),
            w_trap=float(data["w_trap"]),
            w_open=float(data["w_open"]),
        )


BASELINE_CHROMOSOME = Chromosome.from_dict(BASELINE_PARAMS)


@dataclass
class EpisodeResult:
    """Tek bir bölümün (episode) performans çıktıları."""

    original_return: float  # Ödül şekillendirme EKLENMEMİŞ gerçek ortam puanı
    total_shaping: float    # Öğrenme sırasında verilen toplam içsel pusula sinyali
    steps: int
    reached_goal: bool
    hit_trap: bool
    trace: Optional[List[Dict[str, object]]] = None


@dataclass
class TrainingResult:
    """Bir ajanın çok bölümlük eğitim ve test özeti."""

    q_table: List[List[float]]
    returns: List[float]
    successes: List[int]
    steps: List[int]
    mean_return: float
    last20_return: float
    success_rate: float
    greedy_return: float
    greedy_success_rate: float
    first_goal_episode: int


def create_q_table(num_states: int, num_actions: int = 4) -> List[List[float]]:
    """Tüm durum-aksiyon çiftleri için 0.0 ile başlayan Q-tablosu oluşturur."""
    return [[0.0] * num_actions for _ in range(num_states)]


def compute_potential(env: GridWorldEnv, state: int, chromosome: Chromosome) -> float:
    """
    Potansiyel fonksiyonu Phi(s).
    Ng ve ark. (1999) teoremi gereği terminal durumlar (G, X) için Phi(s) = 0 olmalıdır.
    """
    row, col = env.coords(state)
    if env.is_terminal(row, col):
        return 0.0
    return (
        chromosome.w_goal * env.goal_prox[state]
        + chromosome.w_trap * env.trap_safety[state]
        + chromosome.w_open * env.openness[state]
    )


def select_action(q_row: List[float], epsilon: float, rng: random.Random) -> int:
    """
    Epsilon-greedy aksiyon seçimi:
    - epsilon olasılıkla rastgele keşif yapar (Exploration).
    - (1 - epsilon) olasılıkla en yüksek Q değerini seçer (Exploitation).
    Eşitlik durumunda (örneğin başta hepsi 0.0 iken) hep aynı yöne saplanmamak için
    eşit olan en iyi aksiyonlar arasından rastgele seçim yapar.
    """
    if rng.random() < epsilon:
        return rng.randrange(len(q_row))

    best_q = max(q_row)
    best_actions = [idx for idx, q_val in enumerate(q_row) if abs(q_val - best_q) <= 1e-12]
    return rng.choice(best_actions)


def run_episode(
    env: GridWorldEnv,
    q_table: List[List[float]],
    chromosome: Chromosome,
    epsilon: float,
    rng: random.Random,
    learn: bool = True,
    record_trace: bool = False,
    phi_table: Optional[List[float]] = None,
) -> EpisodeResult:
    """
    Tek bir bölüm boyunca ajanı haritada yürütür ve (learn=True ise) Q-tablosunu günceller.

    ÖNEMLİ ADALET KURALI:
    Q-tablosu öğrenirken `(reward + shaping)` kullanılır; ancak değerlendirme metriği olan
    `original_return` YALNIZCA `reward` üzerinden toplanır!
    """
    state = env.reset()
    original_return = 0.0
    total_shaping = 0.0
    steps = 0
    reached_goal = False
    hit_trap = False

    has_shaping = (
        chromosome.w_goal != 0.0 or chromosome.w_trap != 0.0 or chromosome.w_open != 0.0
    )

    if not record_trace:
        # Hızlı deney yolu: Transition nesnesi ve iz kaydı olmadan saf döngü.
        for _ in range(env.max_steps):
            action = select_action(q_table[state], epsilon, rng)
            next_state, reward, done, goal_hit, trap_hit = env.step_fast(state, action, rng)

            shaping = 0.0
            if has_shaping:
                if phi_table is not None:
                    phi_current = phi_table[state]
                    phi_next = 0.0 if done else phi_table[next_state]
                else:
                    phi_current = compute_potential(env, state, chromosome)
                    phi_next = 0.0 if done else compute_potential(env, next_state, chromosome)
                shaping = GAMMA * phi_next - phi_current

            if learn:
                max_next_q = 0.0 if done else max(q_table[next_state])
                td_target = (reward + shaping) + GAMMA * max_next_q
                q_row = q_table[state]
                q_row[action] += chromosome.alpha * (td_target - q_row[action])

            original_return += reward
            total_shaping += shaping
            steps += 1
            state = next_state

            if done:
                reached_goal = goal_hit
                hit_trap = trap_hit
                break

        return EpisodeResult(
            original_return=original_return,
            total_shaping=total_shaping,
            steps=steps,
            reached_goal=reached_goal,
            hit_trap=hit_trap,
            trace=None,
        )

    start_row, start_col = env.coords(state)
    trace: List[Dict[str, object]] = [
        {"row": start_row, "col": start_col, "reward": 0.0, "shaping": 0.0, "slipped": False}
    ]

    for _ in range(env.max_steps):
        action = select_action(q_table[state], epsilon, rng)
        transition = env.step(state, action, rng)

        shaping = 0.0
        if has_shaping:
            phi_current = (
                phi_table[state] if phi_table is not None else compute_potential(env, state, chromosome)
            )
            phi_next = (
                0.0
                if transition.done
                else (
                    phi_table[transition.next_state]
                    if phi_table is not None
                    else compute_potential(env, transition.next_state, chromosome)
                )
            )
            shaping = GAMMA * phi_next - phi_current

        if learn:
            max_next_q = 0.0 if transition.done else max(q_table[transition.next_state])
            td_target = (transition.reward + shaping) + GAMMA * max_next_q
            td_error = td_target - q_table[state][action]
            q_table[state][action] += chromosome.alpha * td_error

        original_return += transition.reward
        total_shaping += shaping
        steps += 1
        state = transition.next_state

        next_row, next_col = env.coords(state)
        trace.append(
            {
                "row": next_row,
                "col": next_col,
                "intended_action": transition.intended_action,
                "actual_action": transition.actual_action,
                "slipped": transition.slipped,
                "reward": transition.reward,
                "shaping": shaping,
            }
        )

        if transition.done:
            reached_goal = transition.reached_goal
            hit_trap = transition.hit_trap
            break

    return EpisodeResult(
        original_return=original_return,
        total_shaping=total_shaping,
        steps=steps,
        reached_goal=reached_goal,
        hit_trap=hit_trap,
        trace=trace,
    )


def train_agent(
    env: GridWorldEnv,
    chromosome: Chromosome,
    episodes: int,
    rng: random.Random,
    eps_start: float = EPS_START,
    eps_min: float = EPS_MIN,
) -> TrainingResult:
    """
    Verilen kromozomla ajanı sıfır Q-tablosundan başlatıp `episodes` bölüm boyunca eğitir.
    Eğitim sonunda ajanın öğrendiği saf politikayı ölçmek için 10 bölümlük greedy test (eps=0) yapar.
    """
    q_table = create_q_table(env.num_states, num_actions=4)
    has_shaping = (
        chromosome.w_goal != 0.0 or chromosome.w_trap != 0.0 or chromosome.w_open != 0.0
    )
    # Potansiyel Phi(s) harita boyunca sabit kaldığından tek seferde ön-hesaplanır:
    phi_table: Optional[List[float]] = (
        [compute_potential(env, s, chromosome) for s in range(env.num_states)]
        if has_shaping
        else None
    )

    returns: List[float] = []
    successes: List[int] = []
    steps_list: List[int] = []

    epsilon = eps_start
    first_goal_episode = -1

    for ep in range(episodes):
        res = run_episode(
            env, q_table, chromosome, epsilon, rng, learn=True, record_trace=False, phi_table=phi_table
        )
        returns.append(res.original_return)
        successes.append(1 if res.reached_goal else 0)
        steps_list.append(res.steps)

        if res.reached_goal and first_goal_episode == -1:
            first_goal_episode = ep + 1

        epsilon = max(eps_min, epsilon * chromosome.eps_decay)

    tail_count = min(20, episodes)
    mean_return = sum(returns) / episodes
    last20_return = sum(returns[-tail_count:]) / tail_count
    success_rate = sum(successes) / episodes

    # Nihai öğrenilen politikanın kalitesini ölçmek için keşfi ve öğrenmeyi kapatıp (eps=0) test et:
    greedy_wins = 0
    greedy_return_sum = 0.0
    for _ in range(10):
        eval_res = run_episode(
            env, q_table, chromosome, epsilon=0.0, rng=rng, learn=False, phi_table=phi_table
        )
        greedy_return_sum += eval_res.original_return
        if eval_res.reached_goal:
            greedy_wins += 1

    return TrainingResult(
        q_table=q_table,
        returns=returns,
        successes=successes,
        steps=steps_list,
        mean_return=mean_return,
        last20_return=last20_return,
        success_rate=success_rate,
        greedy_return=greedy_return_sum / 10.0,
        greedy_success_rate=greedy_wins / 10.0,
        first_goal_episode=(episodes + 1) if first_goal_episode == -1 else first_goal_episode,
    )
