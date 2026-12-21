"""
Modül 4a: Bilimsel Deney Düzeneği ve Grafik Üretici (10 Bağımsız Seed)
========================================================================

Bu betik, AIMA Proje 08 ödev şartnamesindeki tüm kıyaslamaları tek komutla yürütür:
1. Standart Q-Learning (Baseline: sabit alpha=0.15, eps_decay=0.99, Phi=0)
2. Rastgele Arama Kontrolü (Random Search: GA ile eşit 96 değerlendirme bütçesi)
3. Ablation (Parça Çıkarma): Sadece GA Hiperparametre (ödül şekillendirme kapalı, w=0)
4. Tam Evrimsel Q-Learning (Tam ERL: GA Hiperparametre + Potential-Based Reward Shaping)

Her yöntem 10 bağımsız seed üzerinde çalıştırılır; ortalama, standart sapma ve
%95 güven aralığı (CI95) hesaplanır. Sonuçlar `results/experiment_results.json`
dosyasına ve saf Python SVG öğrenme eğrilerine (`results/*.svg`) kaydedilir.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from config import (
    BASELINE_PARAMS,
    GA_EVAL_EPISODES,
    GENERATIONS,
    MAX_EPISODES,
    NUM_EXPERIMENT_SEEDS,
    POPULATION_SIZE,
)
from environment import GridWorldEnv
from genetic_algorithm import run_genetic_evolution, run_random_search
from q_learning import BASELINE_CHROMOSOME, Chromosome, TrainingResult, train_agent

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def summarize(values: Sequence[float]) -> Dict[str, float]:
    """Ölçümlerin ortalama, örneklem standart sapması ve %95 güven aralığını hesaplar."""
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / max(1, n - 1)
    std = math.sqrt(variance)
    ci95 = 1.96 * (std / math.sqrt(n))
    return {"mean": mean, "std": std, "ci95": ci95}


def format_stat(stat: Dict[str, float], digits: int = 1) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f} (CI95 ±{stat['ci95']:.{digits}f})"


def moving_average(series: Sequence[float], window: int = 10) -> List[float]:
    """Öğrenme eğrisindeki gürültüyü yumuşatmak için 10 bölümlük hareketli ortalama alır."""
    out: List[float] = []
    for idx in range(len(series)):
        start = max(0, idx - window + 1)
        chunk = series[start : idx + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def render_svg_learning_curves(
    output_path: Path,
    title: str,
    subtitle: str,
    series_map: Dict[str, List[List[float]]],
    methods_meta: Sequence[Dict[str, str]],
) -> None:
    """
    Harici kütüphane (matplotlib vb.) gerektirmeden saf Python ile
    rapor ve sunumlarda kullanılabilecek yüksek kaliteli SVG grafik üretir.
    """
    width, height = 820, 400
    pad_l, pad_r, pad_t, pad_b = 64, 24, 58, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def map_x(ep: int) -> float:
        return pad_l + (ep / MAX_EPISODES) * plot_w

    def map_y(val: float) -> float:
        clamped = max(-95.0, min(95.0, val))
        return pad_t + (1.0 - (clamped + 95.0) / 190.0) * plot_h

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0b1120" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#f8fafc" font-size="16" font-weight="700" font-family="system-ui, sans-serif">{title}</text>',
        f'<text x="{pad_l}" y="44" fill="#94a3b8" font-size="12" font-family="system-ui, sans-serif">{subtitle}</text>',
    ]

    for y_val in (-80, -40, 0, 40, 80):
        y = map_y(float(y_val))
        stroke_w = "1.5" if y_val == 0 else "0.8"
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#334155" stroke-width="{stroke_w}"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="monospace">{y_val}</text>')

    for x_val in (0, 35, 70, 105, 140):
        x = map_x(x_val)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" stroke="#1e293b" stroke-width="0.8"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - pad_b + 18}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="monospace">{x_val}</text>')

    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-family="system-ui, sans-serif">Bölüm (Episode)</text>')

    for method in methods_meta:
        key = method["key"]
        color = method["color"]
        runs = series_map[key]
        # Tüm seed'lerin ortalamasını alıp 10 bölümlük hareketli ortalama uygula:
        avg_per_ep = [sum(run[ep] for run in runs) / len(runs) for ep in range(MAX_EPISODES)]
        ma = moving_average(avg_per_ep, window=10)
        pts = " ".join(f"{map_x(idx + 1):.1f},{map_y(val):.1f}" for idx, val in enumerate(ma))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{pts}"/>')

    # Alt sol veya üst sağ gösterge (legend):
    legend_x = pad_l + 14
    legend_y = pad_t + 14
    lines.append(f'<rect x="{legend_x - 6}" y="{legend_y - 10}" width="265" height="{len(methods_meta) * 18 + 10}" rx="6" fill="#0f172a" fill-opacity="0.85" stroke="#334155"/>')
    for idx, method in enumerate(methods_meta):
        ly = legend_y + idx * 18
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{method["color"]}" stroke-width="3"/>')
        lines.append(f'<text x="{legend_x + 26}" y="{ly + 4}" fill="#f8fafc" font-size="11" font-family="system-ui, sans-serif">{method["name"]}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_single_seed(seed_index: int) -> Dict[str, Any]:
    """
    Tek bir bağımsız seed üzerinde 4 yöntemin tamamını çalıştırır.
    Üst düzey (top-level) fonksiyon olarak yazılmıştır ki Windows üzerinde
    ProcessPoolExecutor ile çoklu çekirdekte paralel çalışabilsin.
    """
    train_maze = GridWorldEnv("train_maze")
    train_gauntlet = GridWorldEnv("train_gauntlet")
    test_heldout = GridWorldEnv("test_heldout")
    search_maps = [train_maze, train_gauntlet]

    def search_cost(result: Any) -> int:
        # Eski GA sürümünde her aday her haritada iki seed ile denenir.
        fields = result if isinstance(result, dict) else vars(result)
        if "total_episodes" in fields:
            return int(fields["total_episodes"])
        return int(fields["evaluations"]) * len(search_maps) * 2 * GA_EVAL_EPISODES

    seed = 500 + seed_index * 37
    per_seed: Dict[str, Any] = {"seed_index": seed_index, "seed": seed, "methods": {}}

    def pack(train_res: TrainingResult, test_res: TrainingResult, search_ms: float, eval_ms: float, chrom: Chromosome, search_episodes: int) -> Dict[str, Any]:
        return {
            "train_mean_return": train_res.mean_return,
            "train_last20_return": train_res.last20_return,
            "train_success_rate": train_res.success_rate * 100.0,
            "train_greedy_return": train_res.greedy_return,
            "test_mean_return": test_res.mean_return,
            "test_last20_return": test_res.last20_return,
            "test_success_rate": test_res.success_rate * 100.0,
            "test_greedy_return": test_res.greedy_return,
            "train_first_goal_episode": train_res.first_goal_episode,
            "test_first_goal_episode": test_res.first_goal_episode,
            "search_episodes": search_episodes,
            "search_time_ms": search_ms,
            "eval_time_ms": eval_ms,
            "chromosome": chrom.to_dict(),
            "train_returns": train_res.returns,
            "test_returns": test_res.returns,
        }

    # 1. Standart Q-Learning
    t0 = time.perf_counter()
    base_train = train_agent(train_maze, BASELINE_CHROMOSOME, MAX_EPISODES, random.Random(seed))
    base_test = train_agent(test_heldout, BASELINE_CHROMOSOME, MAX_EPISODES, random.Random(seed + 10000))
    t1 = time.perf_counter()
    per_seed["methods"]["baseline"] = pack(base_train, base_test, 0.0, (t1 - t0) * 1000.0, BASELINE_CHROMOSOME, 0)

    # 2. Eşit Bütçeli Rastgele Arama (12 * 8 = 96 aday)
    t0 = time.perf_counter()
    rand_res = run_random_search(
        search_maps,
        budget=POPULATION_SIZE * GENERATIONS,
        eval_episodes=GA_EVAL_EPISODES,
        seed=seed + 1,
    )
    t1 = time.perf_counter()
    rand_chrom: Chromosome = rand_res["best_chromosome"]  # type: ignore[assignment]
    rand_train = train_agent(train_maze, rand_chrom, MAX_EPISODES, random.Random(seed))
    rand_test = train_agent(test_heldout, rand_chrom, MAX_EPISODES, random.Random(seed + 10000))
    t2 = time.perf_counter()
    per_seed["methods"]["random"] = pack(rand_train, rand_test, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, rand_chrom, search_cost(rand_res))

    # 3. Ablation: Sadece GA Hiperparametre (w_goal=w_trap=w_open=0)
    t0 = time.perf_counter()
    abl_res = run_genetic_evolution(
        search_maps,
        pop_size=POPULATION_SIZE,
        generations=GENERATIONS,
        eval_episodes=GA_EVAL_EPISODES,
        zero_shaping=True,
        seed=seed + 2,
    )
    t1 = time.perf_counter()
    abl_train = train_agent(train_maze, abl_res.best_chromosome, MAX_EPISODES, random.Random(seed))
    abl_test = train_agent(test_heldout, abl_res.best_chromosome, MAX_EPISODES, random.Random(seed + 10000))
    t2 = time.perf_counter()
    per_seed["methods"]["ablation_hp"] = pack(abl_train, abl_test, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, abl_res.best_chromosome, search_cost(abl_res))

    # 4. Tam ERL: GA Hiperparametre + Potential-Based Reward Shaping
    t0 = time.perf_counter()
    erl_res = run_genetic_evolution(
        search_maps,
        pop_size=POPULATION_SIZE,
        generations=GENERATIONS,
        eval_episodes=GA_EVAL_EPISODES,
        zero_shaping=False,
        seed=seed + 3,
    )
    t1 = time.perf_counter()
    erl_train = train_agent(train_maze, erl_res.best_chromosome, MAX_EPISODES, random.Random(seed))
    erl_test = train_agent(test_heldout, erl_res.best_chromosome, MAX_EPISODES, random.Random(seed + 10000))
    t2 = time.perf_counter()
    per_seed["methods"]["erl_full"] = pack(erl_train, erl_test, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, erl_res.best_chromosome, search_cost(erl_res))

    return per_seed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_maze = GridWorldEnv("train_maze")
    train_gauntlet = GridWorldEnv("train_gauntlet")
    test_heldout = GridWorldEnv("test_heldout")

    print("=== Harita Doğrulama (BFS En Kısa Yol) ===")
    for env in (train_maze, train_gauntlet, test_heldout):
        print(f"- {env.label}: en kısa güvenli yol = {env.shortest_path_len} adım")

    print(f"\nDeney Başlatılıyor ({NUM_EXPERIMENT_SEEDS} bağımsız seed, her koşum {MAX_EPISODES} bölüm)...\n", flush=True)

    methods = [
        {"key": "baseline",    "name": "1. Standart Q-Learning (Baseline)",         "color": "#38bdf8"},
        {"key": "random",      "name": "2. Random-Search Q-Learning (Kontrol)",     "color": "#f59e0b"},
        {"key": "ablation_hp", "name": "3. Ablation: GA Hiperparametre (w=0)",      "color": "#a855f7"},
        {"key": "erl_full",    "name": "4. Evrimsel Q-Learning (Tam ERL)",          "color": "#10b981"},
    ]

    records: Dict[str, Dict[str, List[object]]] = {
        m["key"]: {
            "train_mean_return": [],
            "train_last20_return": [],
            "train_success_rate": [],
            "train_greedy_return": [],
            "test_mean_return": [],
            "test_last20_return": [],
            "test_success_rate": [],
            "test_greedy_return": [],
            "train_first_goal_episode": [],
            "test_first_goal_episode": [],
            "search_episodes": [],
            "search_time_ms": [],
            "eval_time_ms": [],
            "chromosomes": [],
        }
        for m in methods
    }

    train_curves: Dict[str, List[List[float]]] = {m["key"]: [] for m in methods}
    test_curves: Dict[str, List[List[float]]] = {m["key"]: [] for m in methods}

    seed_results: List[Optional[Dict[str, Any]]] = [None] * NUM_EXPERIMENT_SEEDS
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(run_single_seed, idx): idx for idx in range(NUM_EXPERIMENT_SEEDS)}
        completed = 0
        for future in as_completed(futures):
            res = future.result()
            seed_results[res["seed_index"]] = res
            completed += 1
            print(f"  Tamamlanan seed: {completed}/{NUM_EXPERIMENT_SEEDS} (seed={res['seed']})", flush=True)

    for seed_res in seed_results:
        assert seed_res is not None
        for m in methods:
            key = m["key"]
            item = seed_res["methods"][key]
            r = records[key]
            for metric in (
                "train_mean_return",
                "train_last20_return",
                "train_success_rate",
                "train_greedy_return",
                "test_mean_return",
                "test_last20_return",
                "test_success_rate",
                "test_greedy_return",
                "train_first_goal_episode",
                "test_first_goal_episode",
                "search_episodes",
                "search_time_ms",
                "eval_time_ms",
            ):
                r[metric].append(item[metric])
            r["chromosomes"].append(item["chromosome"])
            train_curves[key].append(item["train_returns"])
            test_curves[key].append(item["test_returns"])

    print("", flush=True)

    summary: Dict[str, object] = {}
    for m in methods:
        key = m["key"]
        r = records[key]
        summary[key] = {
            "name": m["name"],
            "train_mean_return": summarize(r["train_mean_return"]),      # type: ignore[arg-type]
            "train_last20_return": summarize(r["train_last20_return"]),  # type: ignore[arg-type]
            "train_success_rate": summarize(r["train_success_rate"]),    # type: ignore[arg-type]
            "train_greedy_return": summarize(r["train_greedy_return"]),  # type: ignore[arg-type]
            "test_mean_return": summarize(r["test_mean_return"]),        # type: ignore[arg-type]
            "test_last20_return": summarize(r["test_last20_return"]),    # type: ignore[arg-type]
            "test_success_rate": summarize(r["test_success_rate"]),      # type: ignore[arg-type]
            "test_greedy_return": summarize(r["test_greedy_return"]),    # type: ignore[arg-type]
            "train_first_goal_episode": summarize(r["train_first_goal_episode"]),
            "test_first_goal_episode": summarize(r["test_first_goal_episode"]),
            "search_episodes": summarize(r["search_episodes"]),
            "search_time_ms": summarize(r["search_time_ms"]),            # type: ignore[arg-type]
            "eval_time_ms": summarize(r["eval_time_ms"]),                # type: ignore[arg-type]
            "sample_chromosome": r["chromosomes"][0],
        }

    print(f"İlk hedef ortalamasında hedefe ulaşamayan koşular {MAX_EPISODES + 1} sayılır.")
    print("=== EĞİTİM HARİTASI (Eğitim 1: Labirent) — 10 Seed Sonucu ===")
    for m in methods:
        s = summary[m["key"]]
        print(f"\n{m['name']}")
        print(f"  Ortalama Ödül   : {format_stat(s['train_mean_return'])}")      # type: ignore[index]
        print(f"  Son 20 Ödül     : {format_stat(s['train_last20_return'])}")    # type: ignore[index]
        print(f"  Başarı Oranı %  : {format_stat(s['train_success_rate'])}%")    # type: ignore[index]
        print(f"  Greedy Test     : {format_stat(s['train_greedy_return'])}")    # type: ignore[index]
        print(f"  İlk hedef bölümü: {format_stat(s['train_first_goal_episode'])}")
        print(f"  Arama maliyeti  : {s['search_episodes']['mean']:.0f} bölüm / {s['search_time_ms']['mean']:.0f} ms (seed başına)")

    print("\n=== GÖRÜLMEMİŞ TEST HARİTASI (Held-Out Generalization) — 10 Seed Sonucu ===")
    for m in methods:
        s = summary[m["key"]]
        print(f"\n{m['name']}")
        print(f"  Ortalama Ödül   : {format_stat(s['test_mean_return'])}")       # type: ignore[index]
        print(f"  Son 20 Ödül     : {format_stat(s['test_last20_return'])}")     # type: ignore[index]
        print(f"  Başarı Oranı %  : {format_stat(s['test_success_rate'])}%")     # type: ignore[index]
        print(f"  Greedy Test     : {format_stat(s['test_greedy_return'])}")     # type: ignore[index]
        print(f"  İlk hedef bölümü: {format_stat(s['test_first_goal_episode'])}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "num_seeds": NUM_EXPERIMENT_SEEDS,
            "episodes": MAX_EPISODES,
            "first_goal_if_unreached": MAX_EPISODES + 1,
            "pop_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "ga_eval_episodes": GA_EVAL_EPISODES,
            "baseline_params": BASELINE_PARAMS,
        },
        "summary": summary,
    }

    json_path = RESULTS_DIR / "experiment_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    train_svg = RESULTS_DIR / "learning_curves_train.svg"
    test_svg = RESULTS_DIR / "learning_curves_heldout.svg"

    render_svg_learning_curves(
        train_svg,
        "Öğrenme Eğrisi — Eğitim Haritası (train_maze)",
        f"{NUM_EXPERIMENT_SEEDS} Bağımsız Seed Ortalaması (Orijinal Ödül, 10-Bölüm Hareketli Ortalama)",
        train_curves,
        methods,
    )
    render_svg_learning_curves(
        test_svg,
        "Genelleme Eğrisi — Görülmemiş Harita (test_heldout)",
        f"{NUM_EXPERIMENT_SEEDS} Bağımsız Seed Ortalaması (Evrim Sırasında Hiç Görülmemiş Harita)",
        test_curves,
        methods,
    )

    print(f"\nSonuçlar kaydedildi: {json_path}")
    print(f"Grafikler oluşturuldu: {train_svg} | {test_svg}")


if __name__ == "__main__":
    main()
