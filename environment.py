"""
Modül 1: 9x9 GridWorld MDP (Markov Karar Süreci) Ortamı
=======================================================

AIMA Kitabı Bağlantısı: Bölüm 17 (MDP) ve Bölüm 22 (Reinforcement Learning).

Bu modül ajanın içinde yaşadığı dünyayı tanımlar:
- Durum Uzayı (State Space): 9 x 9 = 81 karelik ızgara.
- Aksiyon Uzayı (Action Space): Yukarı, Sağ, Aşağı, Sol (4 yön).
- Geçiş Modeli P(s'|s,a): %8 kayma olasılığı (slip_prob) nedeniyle stokastiktir.
- Ödül Fonksiyonu R(s,a,s'): Hedef +100, Tuzak -35, Normal adım -1.

ÖNEMLİ TASARIM DETAYI:
Evrimsel ajanın hiç görmediği bir haritada da çalışabilmesi (genelleme) için
burada ham (x, y) koordinatları yerine tüm haritalarda geçerli olan 3 normalize
özellik hesaplanır: `goal_prox`, `trap_safety` ve `openness`.
"""

from collections import deque
from dataclasses import dataclass
import random
from typing import Dict, List, Tuple

from config import (
    ACTIONS,
    GOAL_REWARD,
    MAPS,
    MAX_STEPS,
    SLIP_PROB,
    STEP_COST,
    TRAP_PENALTY,
)


@dataclass(frozen=True)
class Transition:
    """Ortamda atılan tek bir adımın sonucunu taşıyan veri yapısı."""

    next_state: int
    reward: float
    done: bool
    reached_goal: bool
    hit_trap: bool
    intended_action: int
    actual_action: int
    slipped: bool


class GridWorldEnv:
    """Stokastik (kaygan zeminli) 9x9 GridWorld MDP ortamı."""

    def __init__(
        self,
        map_key: str = "train_maze",
        slip_prob: float = SLIP_PROB,
        max_steps: int = MAX_STEPS,
        goal_reward: float = GOAL_REWARD,
        trap_penalty: float = TRAP_PENALTY,
        step_cost: float = STEP_COST,
    ) -> None:
        if map_key not in MAPS:
            raise ValueError(f"Bilinmeyen harita anahtarı: {map_key}")

        map_def = MAPS[map_key]
        self.map_key: str = map_key
        self.label: str = str(map_def["label"])
        self.description: str = str(map_def["description"])
        self.grid: List[str] = list(map_def["grid"])  # type: ignore[arg-type]

        self.rows: int = len(self.grid)
        self.cols: int = len(self.grid[0])
        self.num_states: int = self.rows * self.cols

        self.slip_prob: float = slip_prob
        self.max_steps: int = max_steps
        self.goal_reward: float = goal_reward
        self.trap_penalty: float = trap_penalty
        self.step_cost: float = step_cost

        self.start: Tuple[int, int] | None = None
        self.goal: Tuple[int, int] | None = None
        self.traps: List[Tuple[int, int]] = []

        for row in range(self.rows):
            for col in range(self.cols):
                cell_char = self.grid[row][col]
                if cell_char == "S":
                    self.start = (row, col)
                elif cell_char == "G":
                    self.goal = (row, col)
                elif cell_char == "X":
                    self.traps.append((row, col))

        if self.start is None or self.goal is None:
            raise ValueError(f"Haritada 'S' veya 'G' eksik: {map_key}")

        # Haritanın tuzaklara basmadan gerçekten çözülebilir olduğunu garantiler.
        self.shortest_path_len: int = self.compute_shortest_path_bfs()
        if self.shortest_path_len == -1:
            raise ValueError(f"Harita çözülebilir değil (S -> G yolu yok): {map_key}")

        # Reward Shaping (içsel pusula) için her karenin özelliklerini önceden hesapla.
        self.goal_prox: List[float] = [0.0] * self.num_states
        self.trap_safety: List[float] = [0.0] * self.num_states
        self.openness: List[float] = [0.0] * self.num_states
        self._precompute_state_features()

        # Performans optimizasyonu: Duvar/hedef/tuzak konumları sabit olduğu için
        # her (durum, gerçek_aksiyon) çiftinin sonucu tek seferde önceden hesaplanır.
        # Böylece milyonlarca RL adımında tekrar tekrar koordinat/duvar hesabı yapılmaz.
        self._move_table: List[List[Tuple[int, float, bool, bool, bool]]] = []
        self._precompute_transitions()

    def state_index(self, row: int, col: int) -> int:
        """(satır, sütun) bilgisini Q-tablosundaki tek boyutlu indekse çevirir."""
        return row * self.cols + col

    def coords(self, state: int) -> Tuple[int, int]:
        """Tek boyutlu durum indeksini (satır, sütun) koordinatına çevirir."""
        return state // self.cols, state % self.cols

    def cell_at(self, row: int, col: int) -> str:
        """Harita dışına taşan koordinatları duvar ('#') olarak döndürür."""
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return "#"
        return self.grid[row][col]

    def is_wall(self, row: int, col: int) -> bool:
        return self.cell_at(row, col) == "#"

    def is_terminal(self, row: int, col: int) -> bool:
        """Hedef (G) ve Tuzak (X) kareleri bölümü bitiren uç (terminal) durumlardır."""
        cell_char = self.cell_at(row, col)
        return cell_char in ("G", "X")

    def compute_shortest_path_bfs(self) -> int:
        """Tuzaklara basmadan başlangıçtan hedefe en kısa yolu BFS ile doğrular."""
        assert self.start is not None and self.goal is not None
        visited = {self.start}
        queue: deque[Tuple[int, int, int]] = deque([(self.start[0], self.start[1], 0)])

        while queue:
            row, col, dist = queue.popleft()
            if (row, col) == self.goal:
                return dist

            for action in ACTIONS:
                next_row = row + int(action["dr"])
                next_col = col + int(action["dc"])
                cell_char = self.cell_at(next_row, next_col)
                if cell_char in ("#", "X") or (next_row, next_col) in visited:
                    continue
                visited.add((next_row, next_col))
                queue.append((next_row, next_col, dist + 1))

        return -1

    def _precompute_state_features(self) -> None:
        """
        Her kare için haritadan bağımsız 3 normalize özellik [0.0, 1.0] üretir:
        1. goal_prox: Hedefe Manhattan mesafesi kısaldıkça 1.0'a yaklaşır.
        2. trap_safety: En yakın tuzağa 3+ adım uzaksa 1.0, hemen dibindeyse küçülür.
        3. openness: Komşudaki duvar/tuzak olmayan güvenli çıkış sayısının oranı.

        Neden koordinat (row, col) kullanmıyoruz?
        Çünkü koordinat kullanırsak ajan haritayı ezberler; bu 3 özellik sayesinde
        hiç görmediği 'test_heldout' haritasında bile pusulası doğru çalışır.
        """
        assert self.goal is not None
        max_manhattan = (self.rows - 1) + (self.cols - 1)

        for row in range(self.rows):
            for col in range(self.cols):
                state = self.state_index(row, col)
                cell_char = self.cell_at(row, col)

                # Duvar ve terminal durumlar (G, X) için özellikler 0 bırakılır.
                if cell_char in ("#", "G", "X"):
                    continue

                dist_goal = abs(row - self.goal[0]) + abs(col - self.goal[1])
                self.goal_prox[state] = 1.0 - (dist_goal / max_manhattan)

                min_trap_dist = 3
                for trap_row, trap_col in self.traps:
                    dist_trap = abs(row - trap_row) + abs(col - trap_col)
                    if dist_trap < min_trap_dist:
                        min_trap_dist = dist_trap
                self.trap_safety[state] = min(min_trap_dist, 3) / 3.0

                free_neighbors = 0
                for action in ACTIONS:
                    n_char = self.cell_at(row + int(action["dr"]), col + int(action["dc"]))
                    if n_char not in ("#", "X"):
                        free_neighbors += 1
                self.openness[state] = free_neighbors / 4.0

    def _precompute_transitions(self) -> None:
        """Her (durum, gerçek_aksiyon) geçişini önceden tabloya kaydeder."""
        self._move_table = []
        for state in range(self.num_states):
            row, col = self.coords(state)
            row_entries: List[Tuple[int, float, bool, bool, bool]] = []
            if self.is_terminal(row, col):
                cell_char = self.cell_at(row, col)
                entry = (state, 0.0, True, cell_char == "G", cell_char == "X")
                row_entries = [entry] * 4
            else:
                for move in ACTIONS:
                    next_row = row + int(move["dr"])
                    next_col = col + int(move["dc"])
                    if self.is_wall(next_row, next_col):
                        next_row, next_col = row, col
                    next_state = self.state_index(next_row, next_col)
                    next_cell = self.cell_at(next_row, next_col)
                    if next_cell == "G":
                        row_entries.append((next_state, self.goal_reward, True, True, False))
                    elif next_cell == "X":
                        row_entries.append((next_state, self.trap_penalty, True, False, True))
                    else:
                        row_entries.append((next_state, self.step_cost, False, False, False))
            self._move_table.append(row_entries)

    def reset(self) -> int:
        """Yeni bölüm başında ajanı başlangıç ('S') durumuna koyar."""
        assert self.start is not None
        return self.state_index(self.start[0], self.start[1])

    def step_fast(
        self, state: int, action: int, rng: random.Random
    ) -> Tuple[int, float, bool, bool, bool]:
        """
        Hızlı deney modu için nesne (Transition) oluşturmadan doğrudan geçiş demeti döndürür:
        (next_state, reward, done, reached_goal, hit_trap).
        """
        actual_action = action
        if self.slip_prob > 0.0 and rng.random() < self.slip_prob:
            actual_action = (action + 1) % 4 if rng.random() < 0.5 else (action + 3) % 4
        return self._move_table[state][actual_action]

    def step(self, state: int, action: int, rng: random.Random) -> Transition:
        """
        Verilen durumda seçilen aksiyonu uygular ve bir sonraki durumu döndürür.
        %8 kayma olasılığı (slip_prob) nedeniyle niyet edilen yön dik açılı yöne sapabilir.
        """
        row, col = self.coords(state)
        if self.is_terminal(row, col):
            next_state, reward, done, reached_goal, hit_trap = self._move_table[state][action]
            return Transition(next_state, reward, done, reached_goal, hit_trap, action, action, False)

        actual_action = action
        slipped = False
        if self.slip_prob > 0.0 and rng.random() < self.slip_prob:
            slipped = True
            # Saat yönünde (+1) veya saat yönünün tersinde (+3) dik açılı kayma:
            actual_action = (action + 1) % 4 if rng.random() < 0.5 else (action + 3) % 4

        next_state, reward, done, reached_goal, hit_trap = self._move_table[state][actual_action]
        return Transition(next_state, reward, done, reached_goal, hit_trap, action, actual_action, slipped)
