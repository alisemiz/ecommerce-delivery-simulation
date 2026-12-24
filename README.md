# Ürün Teslimat Simülasyonu

**Gerçek E-Ticaret Verileriyle İstatistiksel Modelleme ve Ayrık Olay Simülasyonu**

Olist siparişlerinden türetilen girdilerle teslimat sürelerini modelleyen, SimPy ile dört varsayımsal senaryoyu karşılaştıran yüksek lisans çalışması. Python kaynakları, sentetik testler, yöntemler ve toplulaştırılmış sonuçlar bu depodadır. Ortalama ve P90 dış doğrulama hedefleri karşılanmadı.

**Yazar:** Ali Semiz · Sakarya Üniversitesi, Fen Bilimleri Enstitüsü, Bilgisayar Mühendisliği Tezli Yüksek Lisans

[Akademik rapor](docs/report.pdf) · [Sunum](docs/presentation.pdf) · [Yöntem](docs/methodology.md) · [Sonuçlar](docs/results.md) · [Sınırlılıklar](docs/limitations.md) · [Veri kaynağı](data/README.md)

## Problem ve amaç

Siparişin satın almadan kargoya devrine ve teslimine kadar geçen süreyi incelemek, varsayımsal süre azaltımlarının teslimat ve SLA göstergelerine etkisini karşılaştırmak amaçlandı. Analiz birimi sipariş, zaman birimi saattir. Fiziksel kapasite sınırsız kabul edilir. Rota, filo, stok ve müdahale maliyetleri kapsam dışıdır.

## Teknolojiler

Python 3.12, NumPy, pandas, SciPy, Matplotlib, SimPy, openpyxl, pytest ve Ruff kullanıldı. Excel ve AnyLogic ile referans karşılaştırması önceki akademik çalışmada yapıldı. Lisans koşulları nedeniyle AnyLogic modeli ve sipariş düzeyindeki çalışma kitabı burada bulunmaz.

## Veri ve hazırlama

[Olist Brazilian E-Commerce Public Dataset](data/README.md) v2 kullanıldı. 99.441 ham siparişten 96.281 temiz sipariş elde edildi. Analiz penceresinde 95.269 sipariş vardı. Kronolojik ayrım 76.215 eğitim ve 19.054 doğrulama siparişidir. Eğitimde 76.214 geliş aralığı vardır. Temizlikte teslim edilmiş, tarih sırası geçerli kayıtlar tutuldu. Aynı zaman damgaları ayrım sınırında bölünmedi.

## İstatistiksel yöntemler

Histogram, ECDF, korelasyon, otokorelasyon ve dönem profilleri yalnız eğitim verisinde incelendi. Normal, üstel, gamma, lognormal ve Weibull ailelerinden 20 parametrik aday MLE ile değerlendirildi. Nominal %5 Ki-kare testinde tümü reddedildi. Parametre tahmini, sınıf seçimi ve bağımsızlık varsayımları p değerlerinin yorumunu sınırlar. [Yöntem ayrıntıları](docs/methodology.md)

## Rastgele sayı ve değişken üretimi

Park–Miller LCG, X(n+1) = (16807 × X(n)) mod 2147483647 ve başlangıç durumu 1 ile kullanıldı. İlk 1.000 uniform için iki taraflı KS D = 0,02897, p = 0,36395 bulundu. H0 reddedilmedi. Bu test seri bağımsızlığını kanıtlamaz. Ampirik ters CDF geliş aralıklarını, ortak satır örneklemesi kargo öncesi, taşıma ve vaat sürelerini birlikte üretir.

## Simülasyon mimarisi

~~~mermaid
flowchart LR
  A[Olist] --> B[Temizleme ve kronolojik ayrım]
  B --> C[Eğitim tanısı ve girdi modeli]
  C --> D[LCG ve ortak örnekleme]
  D --> E[SimPy olay motoru]
  E --> F[Senaryo KPI ve doğrulama]
~~~

Olay akışı geliş, kargoya devir ve teslimden oluşur. Kargo öncesi ve taşıma süreleri toplam geçen sürelerdir. Teslim vaat anına eşitse zamanında teslim göstergesi sıfırdır. [SimPy motoru](src/delivery_sim/simulation.py)

## Model geliştirme ve seçimi

M0 genel ortak havuzu, M1 satın alma çeyreğini, M4 çeyrek ve müşteri eyaletini kullanır. M4'te grup 200 kayıttan küçükse çeyreğe, o da yetersizse genel havuza dönülür. Geçmişte satın alınmış ve teslim edilmiş kayıtlar kullanılır. Eyaletin satın alma anında bilindiği varsayılır.

Dört iç bölmede ortalama puan M0 için 2,327, M1 için 2,146, M4 için 2,172'dir. Seçim kuralı ortalama + 0,25 × örnek standart sapmasıdır. Seçim puanları sırasıyla 2,684, 2,401, 2,325 olduğundan M4 seçildi. M4 ilk bölmede eşit, ikinci ve üçüncüde daha kötü, dördüncüde daha iyidir. [Model kodu](src/delivery_sim/regional_model.py) · [Bölme puanları](examples/results/F10I_M4_fold_scores.csv)

## Senaryolar ve performans

S0 temel senaryodur. S1 kargo öncesi süreyi, S2 taşımayı, S3 her ikisini %20 azaltır. Dört senaryo × 30 tekrar × 1.000 sipariş Python SimPy sonuçları aşağıdadır. Ortak temel girdiler senaryolar arasında paylaşılır. Değerler F10I-M4 simülasyonundan gelir.

| Senaryo | Ortalama süre (saat) | Ortalama gecikme (saat) | Zamanında teslim (%) |
|---|---:|---:|---:|
| S0 | 263,38 | 7,75 | 96,983 |
| S1 | 249,67 | 6,96 | 97,380 |
| S2 | 224,41 | 4,35 | 98,260 |
| S3 | 210,70 | 3,83 | 98,570 |

S3 ile S0 arasındaki 52,68 saat fark %20 azaltım varsayımından doğar. Zamanında teslim farkı yaklaşık 1,587 yüzde puanıdır. Gerçek işletme müdahalesi ölçülmedi. [Sonuç tablosu](examples/results/F10I_scenario_summary.csv) · [Grafik](figures/scenarios.png) · [Portföy posteri](figures/portfolio-poster.png)

![Model karşılaştırması](figures/F10I_M4_comparison.png)

Grafik dört kronolojik bölmede seçim puanı ve saat cinsinden hataları gösterir. [Havuz geri dönüşleri](figures/F10I_M4_fallback.png)

## Platformlar arası doğrulama

Tekrar 0 için dört senaryoda 4.000 sipariş Python, Excel ve AnyLogic arasında karşılaştırıldı. AnyLogic 12.000 olay kaydı üretti. Python'un tam deneyinde 120.000 senaryo-sipariş sonucu ve 360.000 olay vardır. Platform eşleşmesi aynı girdilere uygulanan hesapların tutarlılığını gösterir. Gerçek dünyadaki tahmin doğruluğunu kanıtlamaz. [AnyLogic kapsamı](docs/anylogic.md)

## Bilimsel sınırlılıklar

M4 dış değerlendirmesinde ortalama süre göreli hatası %20,06 ve P90 hatası %19,33 oldu. İkisi de %15 hedefini aşar. Zamanında teslim farkı 0,618 yüzde puanı olup 5 yüzde puanı toleransı içindedir. Doğrulama kümesi daha önce incelenmişti. Tamamlanmamış siparişlerin dışlanması seçilim yanlılığı yaratabilir. Tekrarların ortak girdileri vardır. [Sınırlılıklar](docs/limitations.md) · [Dış sonuçlar](examples/results/F10I_M4_validation.csv)

## Kurulum

Python 3.12 ile depo kökünde çalıştırın. Windows PowerShell

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
~~~

Linux/macOS

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pip check
~~~

Sonraki komutları sanal ortam etkinleştirildikten sonra çalıştırın. Windows için
gerekirse her komutta python yerine .\.venv\Scripts\python.exe kullanabilirsiniz.

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Linux/macOS için

~~~bash
source .venv/bin/activate
~~~

## Çalıştırma

Sentetik üç siparişli SimPy örneği gerçek Olist bulgusu üretmez.

~~~bash
python examples/synthetic_simulation.py
~~~

Veri gerektirmeyen kontroller

~~~bash
python -m delivery_sim --version
python -m delivery_sim --check
~~~

Gerçek veri gerektiren işlem sırası, yalnız veri kaynağı ve lisans koşullarını kabul ederek ayrı bir çalışma kopyasında uygulanır. [Veri yönergesi](data/README.md) ham dosyaların konumunu açıklar. F02 yapılandırmayı ve çıktı dosyalarını günceller. Sonraki aşamalar kendi önceki manifestlerini doğrular.

~~~bash
python -m delivery_sim validate-data
python -m delivery_sim preprocess-data
python -m delivery_sim analyze-data
python -m delivery_sim fit-distributions
python -m delivery_sim generate-rng
python -m delivery_sim generate-variates
python -m delivery_sim run-simulation
~~~

M4 çalışması ayrıca müşteri tablosunu ve önceki aşama çıktıları gerektirir. Seçim betiği profile, internal ve external aşamalarını açıkça alır. Daha önce incelenen dış küme yeniden model seçimi için kullanılmamalıdır. Excel ve AnyLogic çalıştırmaları bu kamu paketinden yeniden üretilemez. Excel oluşturma kodu mevcuttur; özel çalışma kitabı paylaşılmaz.

## Testler

~~~bash
python -m pytest -q
python -m ruff check .
python -m pip check
~~~

Beş gerçek veri/önceki çıktı testi gerekli özel dosyalar bulunmadığında gerekçesiyle atlanır. Sentetik fixture gerçek Olist verisi değildir. CI yalnız veri gerektirmeyen kontrolleri çalıştıracak şekilde yapılandırılmıştır. GitHub üzerinde henüz çalıştırılmadı.

## Dizin yapısı

- src/delivery_sim: veri hazırlama, istatistik, LCG, örnekleme ve SimPy modülleri
- tests: birim ve koşullu gerçek veri testleri, sentetik fixture
- config: özgün deney ve yöntem ayarları
- scripts: eşleştirilmiş karşılaştırma ve M4 denetim betikleri
- examples/results: toplulaştırılmış F10I-M4 sonuçları
- docs: yöntemler, kaynaklar, sınırlılıklar ve kamu PDF kopyaları
- figures: veri kaynaklı grafikler ve portföy posteri
- data: veri edinme yönergesi ve kaynak metadata kaydı

## Akademik belgeler

[Akademik rapor](docs/report.pdf) ve [sunum](docs/presentation.pdf) kamu paylaşımı için kapak kimlik bilgileri temizlenmiş ayrı PDF kopyalarıdır. Orijinal akademik teslim dosyaları bu depoda bulunmaz.

## Veri ve yazılım lisansları

Olist verisi [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) koşullarındadır. Bu depodaki Olist kaynaklı toplulaştırılmış sonuçlar ve grafikler aynı koşullarla sunulur. Yazılım bağımlılıklarının kendi lisansları vardır. Proje koduna henüz açık kaynak lisansı atanmadı. AnyLogic lisansı ayrıdır. [Ayrıntılar](docs/anylogic.md)

## Kaynaklar

[Kaynakça ve yöntem bağlantıları](docs/references.md)

## Yazar

Ali Semiz · Sakarya Üniversitesi

