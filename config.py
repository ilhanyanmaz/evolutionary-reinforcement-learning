"""
Projedeki tüm sabit ayarlar (ortam, Q-Learning, GA ve haritalar).
Diğer modüller değerleri buradan import eder.
"""

from typing import Dict, List, Tuple

# Ortam / MDP ayarları

# İndirgeme faktörü (artarsa uzak hedefi daha çok önemser, azalırsa sadece yakın ödüle bakar)
GAMMA: float = 0.95

# Dik açılı kayma olasılığı (0.0 deterministik olur, artarsa ortam zorlaşır ve hata payı büyür)
SLIP_PROB: float = 0.08

# Bölüm başına maks adım (azalırsa hedefe yetişemeden biter, artarsa çok oyalanabilir)
MAX_STEPS: int = 80

# Gerçek ortam ödülleri (değerlendirme ve fitness sadece bunlar üzerinden ölçülür)
GOAL_REWARD: float = 100.0   # Hedef (G): artarsa risk almaya daha istekli olur, azalırsa motivasyon düşer
TRAP_PENALTY: float = -35.0  # Tuzak (X): daha eksi olursa tuzaktan çok kaçar, sıfıra yaklaşırsa umursamaz
STEP_COST: float = -1.0      # Boş adım maliyeti: daha eksi olursa kısa yolu zorlar, 0 olursa oyalanabilir

# Q-Learning ayarları

# Toplam eğitim/yarış bölümü (artarsa daha iyi öğrenir ama süre uzar, azalırsa öğrenemeden biter)
MAX_EPISODES: int = 140

# Keşif (epsilon) sınırları
EPS_START: float = 1.00  # Başlangıç keşfi (düşük olursa baştan az gezer, 1.00 tam rastgele başlar)
EPS_MIN: float = 0.05    # Alt keşif sınırı (artarsa sonda bile çok sapar, 0.0 olursa hep en iyi yolu izler)

# Genetik algoritma ayarları

# Nesildeki birey sayısı (artarsa çeşitlilik artar ama yavaşlar, azalırsa erken takılır)
POPULATION_SIZE: int = 12
# Toplam nesil sayısı (artarsa daha ince ayar yapar ama overfitting riski ve süre artar, azalırsa olgunlaşmaz)
GENERATIONS: int = 8

# Doğrudan aktarılan en iyi birey sayısı (0 olursa en iyi çözüm kaybolabilir, çok artarsa çeşitlilik düşer)
ELITISM_COUNT: int = 2

# Turnuvadaki aday sayısı (artarsa hep en iyiler seçilip çeşitlilik düşer, azalırsa seçim rastgeleleşir)
TOURNAMENT_SIZE: int = 3

# Çaprazlama ve mutasyon oranları
CROSSOVER_RATE: float = 0.80        # Artarsa genler daha çok karışır, azalırsa ebeveynler olduğu gibi kopyalanır
MUTATION_RATE: float = 0.35         # 0 olursa yeni çeşitlilik çıkmaz, çok artarsa rastgele aramaya döner
MUTATION_SIGMA_RATIO: float = 0.15  # Mutasyon adım büyüklüğü (artarsa büyük sıçrama yapar, azalırsa ufak oynar)

# GA'da her adayın test edildiği bölüm sayısı (artarsa ölçüm güvenilir olur ama yavaşlar, azalırsa gürültülü olur)
GA_EVAL_EPISODES: int = 50

# Deney ve kromozom tanımları

# Bağımsız seed sayısı (artarsa ortalama daha güvenilir olur ama süre uzar, azalırsa şansa bağlı kalabilir)
NUM_EXPERIMENT_SEEDS: int = 10

# 0: Yukarı, 1: Sağ, 2: Aşağı, 3: Sol
ACTIONS: List[Dict[str, object]] = [
    {"id": 0, "name": "YUKARI", "symbol": "↑", "dr": -1, "dc": 0},
    {"id": 1, "name": "SAG",    "symbol": "→", "dr": 0,  "dc": 1},
    {"id": 2, "name": "ASAGI",  "symbol": "↓", "dr": 1,  "dc": 0},
    {"id": 3, "name": "SOL",    "symbol": "←", "dr": 0,  "dc": -1},
]

# Evrimleşecek 5 genin (min, max, etiket) aralıkları
GENE_BOUNDS: Dict[str, Tuple[float, float, str]] = {
    "alpha":     (0.05, 0.90, "Öğrenme Oranı (α)"),
    "eps_decay": (0.93, 0.994, "Keşif Azalma (ε-decay)"),
    "w_goal":    (-2.0, 10.0, "Hedef Potansiyeli (w_hedef)"),
    "w_trap":    (-2.0, 8.0,  "Tuzak Kaçınma (w_tuzak)"),
    "w_open":    (-2.0, 4.0,  "Açık Alan (w_açıklık)"),
}

# Kıyaslama için sabit Standart Q-Learning parametreleri (shaping kapalı)
BASELINE_PARAMS: Dict[str, float] = {
    "alpha": 0.15,
    "eps_decay": 0.99,
    "w_goal": 0.0,
    "w_trap": 0.0,
    "w_open": 0.0,
}

# 9x9 haritalar (S: başlangıç, G: hedef, X: tuzak, #: duvar, .: yol)
MAPS: Dict[str, Dict[str, object]] = {
    "train_maze": {
        "id": "train_maze",
        "label": "Eğitim 1: Labirent",
        "description": "Kısa yolları tuzaklarla korunan, çıkmaz sokaklı 9x9 labirent.",
        "grid": [
            "S..#....G",
            ".#.#.##..",
            ".#...#X#.",
            ".###.#...",
            "...X...#.",
            ".#.#.###.",
            ".#.#...X.",
            ".#...#...",
            "...#....#",
        ],
    },
    "train_gauntlet": {
        "id": "train_gauntlet",
        "label": "Eğitim 2: Tuzaklı Geçit",
        "description": "Dar koridorların tuzaklarla çevrili olduğu riskli geçit haritası.",
        "grid": [
            "S..#...X.",
            ".#...#...",
            ".#.X.#.#.",
            "...#...#.",
            "##.#X#.#.",
            ".....#...",
            ".#X#.#.#.",
            ".#...#..G",
            "...#...#.",
        ],
    },
    "test_heldout": {
        "id": "test_heldout",
        "label": "Test: Görülmemiş Harita (Held-Out)",
        "description": "Genetik Algoritma eğitimi sırasında HİÇ görülmemiş genelleme haritası.",
        "grid": [
            "S...#....",
            ".##.#.##.",
            "....#..X.",
            ".#.##....",
            ".#....#..",
            ".#.X#.#.#",
            "...#....#",
            "##.#.##..",
            "...#....G",
        ],
    },
}
