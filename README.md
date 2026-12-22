# Evrimsel Pekiştirmeli Öğrenme (ERL) — Grup 08

Bu proje, **Yapay Zeka Uzman Sistemleri** dersi kapsamında hazırladığımız **AIMA Proje 08 (Evolutionary Reinforcement Learning)** grup çalışmasıdır.

**Ekip (Grup 08):** Ram İsmail, Muhammet Ay, İlhan Yanmaz, Obada Alghourani

Projede klasik **Q-Learning** ile **Genetik Algoritma (GA)** yöntemlerini birleştirerek 9×9 kaygan bir labirentte karşılaştırdık. Ekstra bir `pip` paketi gerektirmemesi için tamamını Python standart kütüphanesiyle (`python >= 3.10`) yazdık.

---

## Canlı Simülatör Görünümü

![Evrimsel Pekiştirmeli Öğrenme (Python ERL) Canlı Simülatör Demosu](docs/demo_screenshot.png)

`server.py` çalıştırıldığında `http://127.0.0.1:8000` adresinde açılan arayüzümüz. Solda **Standart Q-Learning (%37.1 başarı)**, sağda **Evrimsel Q-Learning (%84.3 başarı)** aynı haritada yarışıyor. Altta ise öğrenme eğrisi, evrimleşen 5 gen çubuğu ve 8 nesillik GA sonuç tablosu yer alıyor.

---

## 1. Proje Dosyaları ve Modül Yapısı

Kodu ekipçe daha rahat bölüşüp okuyabilmek için ayrı dosyalara ayırdık:

| Dosya | Ne işe yarıyor? |
| :--- | :--- |
| [config.py](config.py) | Ortam, Q-Learning, GA sabitleri, gen aralıkları ve 3 haritanın tanımları. |
| [environment.py](environment.py) | 9×9 GridWorld MDP ortamı, `%8` kayma olasılığı, BFS çözülebilirlik kontrolü ve 3 durum özelliği (`goal_prox`, `trap_safety`, `openness`). |
| [q_learning.py](q_learning.py) | Q-tablosu, ε-greedy seçim, TD güncellemesi ve Potential-Based Reward Shaping (`γ·Φ(s') - Φ(s)`). Değerlendirmelerde sadece gerçek ortam ödülü tutuluyor. |
| [genetic_algorithm.py](genetic_algorithm.py) | 5 genlik kromozom (`alpha`, `eps_decay`, `w_goal`, `w_trap`, `w_open`), elitizm, turnuva seçimi, çaprazlama, mutasyon, `total_episodes` sayacı ve eşit bütçeli Random Search kontrolü. |
| [experiment.py](experiment.py) | 4 yöntemi 10 bağımsız seed üzerinde paralel çalıştırıp JSON sonuçlarını ve SVG öğrenme eğrilerini üretir. |
| [server.py](server.py) + [web/index.html](web/index.html) | Python çekirdeğini tarayıcıya bağlayan canlı simülatör arayüzü (`http://127.0.0.1:8000`). |
| [tests/test_erl.py](tests/test_erl.py) | BFS geçerliliği, terminal karelerde `Φ=0`, ödül sızdırmazlığı, greedy seçim ve GA determinizmini kontrol eden 5 birim testi. |

---

## 2. Nasıl Çalıştırılır?

`erl_python/` klasörüne girip aşağıdaki komutları çalıştırmak yeterli:

> Windows'ta `python` komutu Microsoft Store'u açarsa şu tam yol kullanılabilir:  
> `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"`

- **Birim testleri:**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **10 seed deney düzeneği (~10 saniye):**
  ```bash
  python experiment.py
  ```
  Terminalde özet tabloyu yazdırır; [`results/experiment_results.json`](results/experiment_results.json), [`results/learning_curves_train.svg`](results/learning_curves_train.svg) ve [`results/learning_curves_heldout.svg`](results/learning_curves_heldout.svg) dosyalarını günceller.
- **Canlı görsel simülatör:**
  ```bash
  python server.py
  ```
  Ardından tarayıcıda `http://127.0.0.1:8000` adresi açılır.

---

## 3. Deney Sonuçları (10 Bağımsız Seed)

Her yöntem **10 bağımsız seed** üzerinde **140 bölüm** çalıştırıldı ve tüm skorlar sadece **orijinal ortam ödülü** (`+100` hedef, `-35` tuzak, `-1` adım) üzerinden ölçüldü. *İlk Hedef (Bölüm)* sütununda hedefe hiç ulaşamayan koşular `141` olarak sayılıyor.

### Eğitim Haritası (`train_maze` — BFS en kısa güvenli yol: 12 adım)

| Yöntem | Ort. Ödül | Son 20 Bölüm | Başarı % | Greedy Test | İlk Hedef (Bölüm) | Arama Maliyeti (seed başı) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Standart Q-Learning (Baseline) | `-6.2 ± 5.5` | `72.4 ± 15.0` | `%47.3 ± 3.8` | `87.8 ± 0.5` | `16.7 ± 9.5` | `0 bölüm / 0 ms` |
| 2. Random Search (Kontrol) | `65.8 ± 3.7` | `85.2 ± 2.8` | `%88.9 ± 2.7` | `87.6 ± 0.6` | `6.6 ± 3.2` | `19.200 bölüm / 2497 ms` |
| 3. Ablation: GA Hiperparametre (`w=0`) | `50.1 ± 7.5` | `82.8 ± 6.1` | `%79.5 ± 4.2` | `87.9 ± 0.4` | `9.4 ± 5.5` | `19.200 bölüm / 2614 ms` |
| **4. Evrimsel Q-Learning (Tam ERL)** | **`66.1 ± 3.1`** | **`86.4 ± 0.8`** | **`%88.9 ± 1.7`** | **`87.9 ± 0.5`** | **`6.4 ± 3.0`** | `19.200 bölüm / 2143 ms` |

### Görülmemiş Test Haritası (`test_heldout` — BFS en kısa güvenli yol: 16 adım)

| Yöntem | Ort. Ödül | Son 20 Bölüm | Başarı % | Greedy Test | İlk Hedef (Bölüm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Standart Q-Learning (Baseline) | `-69.1 ± 5.8` | `-49.8 ± 31.7` | `%7.5 ± 4.1` | `-56.8 ± 47.1` | `59.6 ± 14.2` |
| 2. Random Search (Kontrol) | `11.9 ± 30.6` | `49.4 ± 35.7` | `%58.4 ± 18.7` | `26.5 ± 74.5` | `14.8 ± 6.5` |
| 3. Ablation: GA Hiperparametre (`w=0`) | `-9.8 ± 27.4` | `35.8 ± 36.6` | `%45.0 ± 17.2` | `35.3 ± 63.6` | `27.2 ± 12.9` |
| **4. Evrimsel Q-Learning (Tam ERL)** | **`13.6 ± 25.1`** | **`45.9 ± 51.3`** | **`%60.0 ± 15.0`** | **`37.5 ± 64.1`** | **`15.2 ± 3.0`** |

---

## 4. Sonuçlardan Çıkardığımız Notlar

- **Örnek verimliliği (sample efficiency) ve maliyet ayrımı:** Arama yapan yöntemler (Random Search, Ablation, Tam ERL) 140 bölümlük testten önce çevrimdışı olarak **`19.200` bölüm** harcıyor (`96 aday × 2 eğitim haritası × 2 seed × 50 bölüm`). Buna karşılık yeni haritada hedefi ilk bulma süresi `test_heldout`'ta **`59.6`'dan `15.2` bölüme** düşüyor. Yani baştan bir kez ödenen arama maliyeti karşılığında yeni haritalarda çok daha hızlı öğrenme kazanıyoruz.
- **Asıl kazanç nereden geliyor?** Sadece hiperparametrelerin (`α`, `ε-decay`) evrimleştiği `Ablation (w=0)` grubu testte `%45.0` alırken, potansiyel bazlı ödül şekillendirme eklendiğinde başarı **`%60.0`**'a çıkıyor. Yani iyileşmenin büyük kısmı *shaping* genlerinden geliyor.
- **Neden ERL (`%60.0`) ile Random Search (`%58.4`) yakın çıktı?** Arama uzayımız sadece 5 sürekli genden oluştuğu için 96 rastgele deneme de iyi ağırlıkları yakalayabiliyor. Ancak aynı bütçede GA daha kararlı sonuç verdi (`test_heldout` ilk hedef sapması `±3.0` vs `±6.5`, eğitim son 20 ödül `86.4 ± 0.8` vs `85.2 ± 2.8`, test Greedy `37.5` vs `26.5`). Parametre sayısı büyüdüğünde Random Search zorlanırken GA daha iyi ölçeklenir.
