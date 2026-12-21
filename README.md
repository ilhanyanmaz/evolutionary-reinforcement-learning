# Evrimsel Pekiştirmeli Öğrenme (ERL) — Modüler Python Projesi

**Ders:** Yapay Zeka Uzman Sistemleri  
**Proje:** AIMA Project 08 — *Evolutionary Reinforcement Learning (MDP + Q-Learning + GA)*  
**Ekip:** Ram İsmail, Muhammet Ay, İlhan Yanmaz, Obada Alghourani

Bu proje **yalnızca Python Standart Kütüphanesi** (`python >= 3.10`, sıfır harici `pip` bağımlılığı) kullanılarak yazılmıştır. Tüm sabitler tek merkezden yönetilir, her modül ayrıştırılmıştır ve sunumda hocanın *"Şu kısmı değiştirirsek ne olur?"* sorularına doğrudan cevap verecek şekilde kapsamlı Türkçe yorumlarla (`comment`) belgelenmiştir.

--- 

## Canlı Simülatör Görünümü

![Evrimsel Pekiştirmeli Öğrenme (Python ERL) Canlı Simülatör Demosu](docs/demo_screenshot.png)

*`server.py` çalıştırıldığında `http://127.0.0.1:8000` adresinde açılan canlı arayüz: solda **Standart Q-Learning (%37.1 başarı)**, sağda **Evrimsel Q-Learning (%84.3 başarı)**, alt solda canlı öğrenme eğrisi ve alt sağda 5 gen çubuğuyla birlikte 8 nesillik Genetik Algoritma tablosu görülmektedir.*

---

## 1. Proje Yapısı ve 4 Kişilik Ekip Görev Dağılımı

| Dosya | Sorumluluk / Modül | Önerilen Ekip Sorumlusu |
| :--- | :--- | :--- |
| [config.py](config.py) | Tüm ortam, Q-Learning, ödül şekillendirme ve GA sabitleri + *"Değiştirirsen ne olur?"* notları | Tüm Ekip (Ortak Kontrol) |
| [environment.py](environment.py) | **Modül 1 (MDP):** `9×9` GridWorld ortamı, `%8` kayma olasılığı, BFS çözülebilirlik doğrulaması ve 3 genellenebilir durum özelliği (`goal_prox`, `trap_safety`, `openness`) | Kişi 1 |
| [q_learning.py](q_learning.py) | **Modül 2 (RL):** Q-tablosu, $\varepsilon$-greedy aksiyon seçimi, Bellman TD güncellemesi ve Ng, Harada & Russell (1999) Potential-Based Reward Shaping ($\gamma\Phi(s')-\Phi(s)$) | Kişi 2 |
| [genetic_algorithm.py](genetic_algorithm.py) | **Modül 3 (Evrim):** 5 genlik kromozom, turnuva seçimi, elitizm, blend crossover, Gauss mutasyonu, eşit bütçeli Rastgele Arama kontrolü | Kişi 3 |
| [experiment.py](experiment.py) | **Modül 4a (Deney):** 10 bağımsız seed üzerinde 4 yöntemin paralel kıyaslaması, istatistik özeti (`mean ± std`, `%95 CI`), JSON ve SVG grafik üretimi | Kişi 4 |
| [server.py](server.py) + [web/index.html](web/index.html) | **Modül 4b (Canlı Simülatör):** Tüm hesaplamaları doğrudan Python çekirdeğinde koşturan `http://127.0.0.1:8000` görsel web arayüzü | Kişi 4 |
| [tests/test_erl.py](tests/test_erl.py) | **Doğrulama:** 5 birim testi (BFS harita geçerliliği, $\Phi_{\text{terminal}}=0$, ödül sızdırmazlık testi, greedy politika, GA elitizm/determinizm) | Tüm Ekip |

---

## 2. Hızlı Başlangıç

Proje klasörüne (`erl_python/`) girip aşağıdaki komutları çalıştırabilirsiniz:

> **Windows Notu:** Eğer `python` komutu Microsoft Store'u açıyorsa tam yolu kullanın:  
> `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"`

### 1) Birim Testlerini Çalıştırma
```bash
python -m unittest discover -s tests -v
```

### 2) 10 Bağımsız Seed Bilimsel Deneyini Çalıştırma (~11 saniye)
```bash
python experiment.py
```
Bu komut:
- Terminalde 4 yöntemin eğitim ve held-out test sonuçlarını yazdırır.
- [`results/experiment_results.json`](results/experiment_results.json) dosyasını kaydeder.
- [`results/learning_curves_train.svg`](results/learning_curves_train.svg) ve [`results/learning_curves_heldout.svg`](results/learning_curves_heldout.svg) öğrenme eğrisi grafiklerini üretir.

### 3) Python Destekli Canlı Görsel Simülatörü Başlatma
```bash
python server.py
```
Ardından tarayıcıda **`http://127.0.0.1:8000`** adresini açın.  
*(Not: Arayüzdeki tüm butonlar doğrudan Python sunucusunu çalıştırır; [config.py](config.py) veya [q_learning.py](q_learning.py) içinde yaptığınız her değişiklik sunucuyu yeniden başlatınca tarayıcıya birebir yansır.)*

---

## 3. Gözlemlenen 10-Seed Deney Sonuçları (`experiment.py`)

Her yöntem **10 bağımsız seed** üzerinde, **140 bölüm** boyunca, **sadece orijinal ortam ödülü** (`+100` hedef, `-35` tuzak, `-1` adım) üzerinden ölçülmüştür:

### Eğitim Haritası (`train_maze` — En kısa güvenli yol: 12 adım)
| Yöntem | Ortalama Ödül | Son 20 Bölüm Ödülü | Başarı Oranı | Greedy Test |
| :--- | :---: | :---: | :---: | :---: |
| 1. Standart Q-Learning (Baseline) | `-6.2 ± 5.5` | `72.4 ± 15.0` | `%47.3 ± 3.8` | `87.8 ± 0.5` |
| 2. Random-Search Q-Learning (Kontrol) | `65.8 ± 3.7` | `85.2 ± 2.8` | `%88.9 ± 2.7` | `87.6 ± 0.6` |
| 3. Ablation: GA Hiperparametre (`w=0`) | `50.1 ± 7.5` | `82.8 ± 6.1` | `%79.5 ± 4.2` | `87.9 ± 0.4` |
| **4. Evrimsel Q-Learning (Tam ERL)** | **`66.1 ± 3.1`** | **`86.4 ± 0.8`** | **`%88.9 ± 1.7`** | **`87.9 ± 0.5`** |

### Görülmemiş Test Haritası (`test_heldout` — En kısa güvenli yol: 16 adım)
| Yöntem | Ortalama Ödül | Son 20 Bölüm Ödülü | Başarı Oranı | Greedy Test |
| :--- | :---: | :---: | :---: | :---: |
| 1. Standart Q-Learning (Baseline) | `-69.1 ± 5.8` | `-49.8 ± 31.7` | `%7.5 ± 4.1` | `-56.8 ± 47.1` |
| 2. Random-Search Q-Learning (Kontrol) | `11.9 ± 30.6` | `49.4 ± 35.7` | `%58.4 ± 18.7` | `26.5 ± 74.5` |
| 3. Ablation: GA Hiperparametre (`w=0`) | `-9.8 ± 27.4` | `35.8 ± 36.6` | `%45.0 ± 17.2` | `35.3 ± 63.6` |
| **4. Evrimsel Q-Learning (Tam ERL)** | **`13.6 ± 25.1`** | **`45.9 ± 51.3`** | **`%60.0 ± 15.0`** | **`37.5 ± 64.1`** |

**Çıkarım:** Tam ERL, hiç görmediği `test_heldout` haritasında Standart Q-Learning'e göre **8 kat daha yüksek başarı (`%60.0` vs `%7.5`)** elde etmektedir. Ayrıca `Ablation (w=0)` grubu `%45.0` ile hiperparametre evriminin tek başına kısmen yardım ettiğini, ancak `Potential-Based Reward Shaping` eklendiğinde asıl sıçramanın gerçekleştiğini kanıtlar.

---

## 4. Sunumda "Kodun Şurasını Değiştirirsek Ne Olur?" Rehberi

Tüm değişiklikler doğrudan [config.py](config.py) dosyasından yapılabilir:

| Parametre (`config.py`) | Varsayılan | Değiştirilirse Ne Olur? |
| :--- | :---: | :--- |
| `GAMMA` | `0.95` | `0.10` yapılırsa ajan miyop olur, uzaktaki `+100` hedefini planlayamaz. |
| `SLIP_PROB` | `0.08` | `0.00` yapılırsa ortam deterministik olur (%95+ başarı); `0.40` yapılırsa tuzak kenarlarından çok daha geniş kavisle kaçmak gerekir. |
| `ELITISM_COUNT` | `2` | `0` yapılırsa önceki nesilde bulunan şampiyon gen mutasyonla bozulup kaybolabilir. |
| `MUTATION_RATE` | `0.35` | `0.00` yapılırsa yeni gen çeşitliliği üremez; `1.00` yapılırsa GA akıllı evrimden rastgele aramaya bozulur. |
| `run_episode` içindeki `GAMMA * phi_next - phi_current` ([q_learning.py](q_learning.py)) | Fark formülü | Sadece `+ phi_next` yapılırsa ajan iki kare arasında gidip gelerek sonsuz sahte ödül toplar (*reward hacking*). |
