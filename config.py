"""
Merkezi Yapılandırma Dosyası (AIMA Proje 08: Evrimsel Pekiştirmeli Öğrenme)
==========================================================================

Sunum sırasında hocanın "Şu parametreyi değiştirirsek ne olur?" sorularında
tek tek bütün dosyaları aramamak için ortam, Q-Learning, ödül şekillendirme
ve Genetik Algoritma sabitlerinin tamamı bu dosyada toplanmıştır.

Bu dosyadaki değerleri değiştirdiğinizde:
- `experiment.py` deney düzeneği
- `server.py` üzerindeki canlı web simülatörü (http://127.0.0.1:8000)
doğrudan güncellenir (tek kaynak prensibi / single source of truth).
"""

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# 1. ORTAM VE MDP (MARKOV KARAR SÜRECİ) SABİTLERİ
# ---------------------------------------------------------------------------

# İndirgeme faktörü (Discount Factor): Gelecekteki ödüllere ne kadar önem verilir?
# - 0.10 yaparsanız: Ajan "miyop" olur, uzaktaki +100 hedefini göremez, labirenti çözemez.
# - 0.99 yaparsanız: Çok uzun vadeli plan yapar ama Q değerlerinin oturması biraz yavaşlar.
GAMMA: float = 0.95

# Zemin kayma olasılığı (Stokastik geçiş): Seçilen yön yerine dik açılı yönlere kayma riski.
# - 0.00 yaparsanız: Ortam tamamen deterministik olur, başarı %95+ seviyesine çıkar.
# - 0.40 yaparsanız: Zemin aşırı kayganlaşır; ajan tuzaklardan uzak güvenli yollar aramak zorunda kalır.
SLIP_PROB: float = 0.08

# Bir bölümde (episode) izin verilen en fazla adım sayısı.
# - Çok düşürürseniz (örn. 15): Ajan hedefe yetişemeden süre biter ve hiç +100 ödülü göremez.
MAX_STEPS: int = 80

# Ortamın orijinal (gerçek) ödül değerleri:
# DİKKAT: Hem GA fitness puanı hem başarı grafikleri SADECE bu gerçek ödülleri kullanır!
GOAL_REWARD: float = 100.0   # Hedef kareye (G) ulaşma ödülü
TRAP_PENALTY: float = -35.0  # Tuzak kareye (X) basma cezası
STEP_COST: float = -1.0      # Her adımda kesilen zaman/enerji maliyeti (ajan oyalanmasın diye)

# ---------------------------------------------------------------------------
# 2. Q-LEARNING VE KEŞİF (EXPLORATION) SABİTLERİ
# ---------------------------------------------------------------------------

# Her deney veya canlı yarışta ajanın oynayacağı toplam bölüm sayısı.
MAX_EPISODES: int = 140

# Keşif (epsilon) sınırları:
# - 1.00 = %100 rastgele keşif (hiçbir şey bilmeden başlar)
# - 0.05 = %5 minimum merak payı (ortam değişirse diye sıfırlanmaz)
EPS_START: float = 1.00
EPS_MIN: float = 0.05

# ---------------------------------------------------------------------------
# 3. GENETİK ALGORİTMA (EVRİMSEL ARAMA) SABİTLERİ
# ---------------------------------------------------------------------------

# Her nesilde kaç farklı aday kromozom (robot DNA'sı) test edilecek?
POPULATION_SIZE: int = 12

# Evrim toplam kaç nesil sürecek? (Toplam değerlendirme bütçesi = 12 * 8 = 96)
GENERATIONS: int = 8

# Elitizm: Her neslin en başarılı ilk 2 bireyi bozulmadan (çaprazlama/mutasyon olmadan)
# doğrudan sonraki nesle aktarılır.
# - 0 yaparsanız: En iyi çözüm bir sonraki nesilde mutasyonla kaybedilebilir!
ELITISM_COUNT: int = 2

# Turnuva seçimi: Rastgele seçilen 3 bireyden en yüksek fitness puanlı olan ebeveyn olur.
TOURNAMENT_SIZE: int = 3

# Çaprazlama (Crossover) olasılığı: İki ebeveyn genlerinin karıştırılma ihtimali (%80).
CROSSOVER_RATE: float = 0.80

# Mutasyon olasılığı ve şiddeti:
# - 0.00 yaparsanız: Yeni gen değerleri üretilemez, erken yakınsama (çeşitlilik kaybı) olur.
# - 1.00 yaparsanız: Her gen sürekli bozulur, GA akıllı aramadan "rastgele aramaya" dönüşür.
MUTATION_RATE: float = 0.35
MUTATION_SIGMA_RATIO: float = 0.15

# Evrim sırasında bir adayın kalitesini ölçmek için kaç bölüm eğitileceği:
GA_EVAL_EPISODES: int = 50

# ---------------------------------------------------------------------------
# 4. BİLİMSEL DENEY VE KROMOZOM ARALIKLARI
# ---------------------------------------------------------------------------

# `experiment.py` içinde istatistiksel güvenilirlik için kullanılacak bağımsız tohum (seed) sayısı:
NUM_EXPERIMENT_SEEDS: int = 10

# Aksiyon uzayı: 0=Yukarı, 1=Sağ, 2=Aşağı, 3=Sol
ACTIONS: List[Dict[str, object]] = [
    {"id": 0, "name": "YUKARI", "symbol": "↑", "dr": -1, "dc": 0},
    {"id": 1, "name": "SAG",    "symbol": "→", "dr": 0,  "dc": 1},
    {"id": 2, "name": "ASAGI",  "symbol": "↓", "dr": 1,  "dc": 0},
    {"id": 3, "name": "SOL",    "symbol": "←", "dr": 0,  "dc": -1},
]

# Evrimleşecek 5 genin alt-üst sınırları ve okunaklı Türkçe açıklamaları:
GENE_BOUNDS: Dict[str, Tuple[float, float, str]] = {
    "alpha":     (0.05, 0.90, "Öğrenme Oranı (α)"),
    "eps_decay": (0.93, 0.994, "Keşif Azalma (ε-decay)"),
    "w_goal":    (-2.0, 10.0, "Hedef Potansiyeli (w_hedef)"),
    "w_trap":    (-2.0, 8.0,  "Tuzak Kaçınma (w_tuzak)"),
    "w_open":    (-2.0, 4.0,  "Açık Alan (w_açıklık)"),
}

# Kıyaslama için insan eliyle sabitlenmiş Standart Q-Learning (Baseline) parametreleri:
# İçsel pusula ağırlıkları 0 olduğu için Phi(s) = 0 olur (ödül şekillendirme yok).
BASELINE_PARAMS: Dict[str, float] = {
    "alpha": 0.15,
    "eps_decay": 0.99,
    "w_goal": 0.0,
    "w_trap": 0.0,
    "w_open": 0.0,
}

# 9x9 GridWorld Haritaları:
# S: Başlangıç, G: Hedef (+100), X: Tuzak (-35), #: Duvar, .: Boş Kare (-1)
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
