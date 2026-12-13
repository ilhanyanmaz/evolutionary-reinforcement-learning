"""
Modül 4b: Python Destekli Canlı Görsel Simülatör Sunucusu (Port 8000)
=====================================================================

Bu HTTP sunucusu hem `web/index.html` arayüzünü sunar hem de tüm RL/GA
hesaplamalarını doğrudan Python çekirdeğinde (`environment.py`, `q_learning.py`,
`genetic_algorithm.py`) çalıştırır.

NEDEN BÖYLE TASARLANDI?
Tarayıcı (HTML/JS) burada SADECE çizim (Canvas) ve buton görevini üstlenir;
hiçbir Q-Learning veya Genetik Algoritma formülü içermez. Böylece `config.py`
veya `q_learning.py` dosyasında yaptığınız her değişiklik anında canlı simülatöre
yansır (Single Source of Truth / Kod Tekrarı Yok).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import sys
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from config import (
    ACTIONS,
    EPS_MIN,
    EPS_START,
    GAMMA,
    GENE_BOUNDS,
    GENERATIONS,
    MAX_EPISODES,
    MAPS,
    MUTATION_RATE,
    POPULATION_SIZE,
    SLIP_PROB,
)
from environment import GridWorldEnv
from genetic_algorithm import GENE_KEYS, GeneticAlgorithmRunner
from q_learning import (
    BASELINE_CHROMOSOME,
    Chromosome,
    EpisodeResult,
    compute_potential,
    create_q_table,
    run_episode,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
PORT = int(os.environ.get("PORT", "8000"))


class AgentRuntime:
    """Canlı simülasyondaki tek bir yarışmacı ajanın (Standart veya ERL) anlık durumu."""

    def __init__(self, chromosome: Chromosome, env: GridWorldEnv, seed: int = 777) -> None:
        self.chromosome: Chromosome = chromosome
        self.q_table: List[List[float]] = create_q_table(env.num_states, num_actions=4)
        self.rng: random.Random = random.Random(seed)
        self.ep: int = 0
        self.wins: int = 0
        self.eps: float = EPS_START
        self.returns: List[float] = []
        self.last_res: Optional[EpisodeResult] = None
        start_row, start_col = env.coords(env.reset())
        self.trace: List[Dict[str, object]] = [{"row": start_row, "col": start_col, "slipped": False}]

    def step_episode(self, env: GridWorldEnv) -> EpisodeResult:
        res = run_episode(
            env=env,
            q_table=self.q_table,
            chromosome=self.chromosome,
            epsilon=self.eps,
            rng=self.rng,
            learn=True,
            record_trace=True,
        )
        self.ep += 1
        if res.reached_goal:
            self.wins += 1
        self.returns.append(res.original_return)
        self.last_res = res
        if res.trace is not None:
            self.trace = res.trace
        self.eps = max(EPS_MIN, self.eps * self.chromosome.eps_decay)
        return res

    def serialize(self, env: GridWorldEnv) -> Dict[str, object]:
        policy_arrows: List[str] = []
        max_q_values: List[float] = []
        potential_values: List[float] = []

        for state in range(env.num_states):
            row, col = env.coords(state)
            cell_char = env.cell_at(row, col)
            q_row = self.q_table[state]
            max_q = max(q_row)
            min_q = min(q_row)
            max_q_values.append(round(max_q, 3))
            potential_values.append(round(compute_potential(env, state, self.chromosome), 2))

            if cell_char in ("#", "G", "X") or abs(max_q - min_q) <= 1e-5:
                policy_arrows.append("")
            else:
                best_idx = q_row.index(max_q)
                policy_arrows.append(str(ACTIONS[best_idx]["symbol"]))

        badge = "Hazır"
        if self.last_res is not None:
            if self.last_res.reached_goal:
                badge = "Hedefe Ulaştı (+100)"
            elif self.last_res.hit_trap:
                badge = "Tuzağa Düştü (-35)"
            else:
                badge = "Süre Doldu"

        return {
            "ep": self.ep,
            "max_episodes": MAX_EPISODES,
            "wins": self.wins,
            "win_rate": round((self.wins / self.ep) * 100.0, 1) if self.ep > 0 else 0.0,
            "last_return": None if self.last_res is None else round(self.last_res.original_return, 1),
            "last_steps": None if self.last_res is None else self.last_res.steps,
            "eps": round(self.eps, 2),
            "badge": badge,
            "returns": [round(val, 2) for val in self.returns],
            "trace": self.trace,
            "policy_arrows": policy_arrows,
            "max_q_values": max_q_values,
            "potential_values": potential_values,
            "chromosome": self.chromosome.to_dict(),
        }


class SimulatorSession:
    """Tarayıcıdaki canlı simülasyonun Python tarafındaki oturum yöneticisi."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.train_envs: List[GridWorldEnv] = [
            GridWorldEnv("train_maze"),
            GridWorldEnv("train_gauntlet"),
        ]
        self.map_key: str = "train_maze"
        self.env: GridWorldEnv = GridWorldEnv(self.map_key)
        self.evolved_chromosome: Optional[Chromosome] = None
        self.ga_runner: Optional[GeneticAlgorithmRunner] = None
        self.ga_history: List[Dict[str, object]] = []
        self.best_generation: Optional[int] = None
        self.best_fitness: Optional[float] = None
        self.base_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)
        self.erl_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)

    def reset_race(self, map_key: Optional[str] = None, keep_evolution: bool = True) -> Dict[str, object]:
        with self.lock:
            if map_key is not None and map_key in MAPS:
                self.map_key = map_key
            self.env = GridWorldEnv(self.map_key)

            if not keep_evolution:
                self.evolved_chromosome = None
                self.ga_runner = None
                self.ga_history = []
                self.best_generation = None
                self.best_fitness = None

            erl_chrom = self.evolved_chromosome if self.evolved_chromosome is not None else BASELINE_CHROMOSOME
            self.base_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)
            self.erl_agent = AgentRuntime(erl_chrom, self.env, seed=777)
            return self._snapshot_unlocked()

    def init_evolution(self) -> Dict[str, object]:
        with self.lock:
            self.ga_runner = GeneticAlgorithmRunner(
                train_envs=self.train_envs,
                pop_size=POPULATION_SIZE,
                generations=GENERATIONS,
                seed=2026,
            )
            self.ga_history = []
            self.evolved_chromosome = None
            self.best_generation = None
            self.best_fitness = None
            self.base_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)
            self.erl_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)
            return self._snapshot_unlocked()

    def step_evolution(self) -> Dict[str, object]:
        with self.lock:
            if self.ga_runner is None:
                self.ga_runner = GeneticAlgorithmRunner(
                    train_envs=self.train_envs,
                    pop_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=2026,
                )

            rec = self.ga_runner.step_generation()
            self.ga_history = [
                {
                    "gen": item.generation,
                    "best": round(item.best_fitness, 1),
                    "mean": round(item.mean_fitness, 1),
                }
                for item in self.ga_runner.history
            ]
            if self.ga_runner.best_overall is not None:
                self.evolved_chromosome = self.ga_runner.best_overall.chromosome
                self.best_generation = self.ga_runner.best_generation
                self.best_fitness = round(self.ga_runner.best_overall.fitness, 1)
                self.erl_agent.chromosome = self.evolved_chromosome

            if self.ga_runner.done:
                self.base_agent = AgentRuntime(BASELINE_CHROMOSOME, self.env, seed=777)
                self.erl_agent = AgentRuntime(
                    self.evolved_chromosome or BASELINE_CHROMOSOME,
                    self.env,
                    seed=777,
                )

            snap = self._snapshot_unlocked()
            snap["evolution_done"] = self.ga_runner.done
            snap["last_generation"] = {
                "gen": rec.generation,
                "best": round(rec.best_fitness, 1),
                "mean": round(rec.mean_fitness, 1),
            }
            return snap

    def step_episodes(self, count: int = 1) -> Dict[str, object]:
        with self.lock:
            finished = False
            for _ in range(max(1, min(10, count))):
                if self.base_agent.ep >= MAX_EPISODES:
                    finished = True
                    break
                self.base_agent.step_episode(self.env)
                self.erl_agent.step_episode(self.env)
                if self.base_agent.ep >= MAX_EPISODES:
                    finished = True
                    break
            snap = self._snapshot_unlocked()
            snap["race_finished"] = finished
            return snap

    def get_state(self) -> Dict[str, object]:
        with self.lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> Dict[str, object]:
        gene_meta = [
            {
                "key": key,
                "min": GENE_BOUNDS[key][0],
                "max": GENE_BOUNDS[key][1],
                "label": GENE_BOUNDS[key][2],
            }
            for key in GENE_KEYS
        ]
        return {
            "map_key": self.map_key,
            "map_label": self.env.label,
            "grid": self.env.grid,
            "maps": [
                {"id": key, "label": str(val["label"])}
                for key, val in MAPS.items()
            ],
            "config_summary": {
                "gamma": GAMMA,
                "slip_prob": SLIP_PROB,
                "pop_size": POPULATION_SIZE,
                "generations": GENERATIONS,
                "mutation_rate": MUTATION_RATE,
                "max_episodes": MAX_EPISODES,
            },
            "gene_meta": gene_meta,
            "evolved_chromosome": (
                None if self.evolved_chromosome is None else self.evolved_chromosome.to_dict()
            ),
            "ga_history": self.ga_history,
            "best_generation": self.best_generation,
            "best_fitness": self.best_fitness,
            "base": self.base_agent.serialize(self.env),
            "erl": self.erl_agent.serialize(self.env),
        }


SESSION = SimulatorSession()


class ErlRequestHandler(BaseHTTPRequestHandler):
    """Web arayüzünü ve JSON API uç noktalarını sunan HTTP işleyicisi."""

    def log_message(self, format: str, *args: Any) -> None:
        # Konsol çıktısını temiz tutmak için rutin GET loglarını bastır.
        return

    def _send_json(self, payload: Dict[str, object], status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(SESSION.get_state())
            return

        if parsed.path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.exists():
                self.send_error(404, "index.html bulunamadi")
                return
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Bulunamadi")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        body = self._read_json_body()

        if parsed.path == "/api/evolve-init":
            self._send_json(SESSION.init_evolution())
            return
        if parsed.path == "/api/evolve-step":
            self._send_json(SESSION.step_evolution())
            return
        if parsed.path == "/api/reset":
            map_key = body.get("map_key")
            keep_evo = bool(body.get("keep_evolution", True))
            self._send_json(SESSION.reset_race(map_key=map_key, keep_evolution=keep_evo))
            return
        if parsed.path == "/api/step-episode":
            count = int(body.get("count", 1))
            self._send_json(SESSION.step_episodes(count=count))
            return

        self._send_json({"error": "Bilinmeyen uc nokta"}, status=404)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), ErlRequestHandler)
    print(f"Python ERL Canlı Simülatörü çalışıyor: http://127.0.0.1:{PORT}")
    print("Durdurmak için CTRL+C tuşlarına basın.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatılıyor...")
        server.server_close()


if __name__ == "__main__":
    main()
