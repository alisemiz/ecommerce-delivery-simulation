# Ürün Teslimat Simülasyonu — Teknik Uygulama Şartnamesi

| Alan | Değer |
|---|---|
| Sürüm | v1.0 — başlangıç tasarımı |
| Tarih | 10.12.2026 |
| Proje no | 31 — Ürün Teslimat Simülasyonu |
| Hazırlayan / proje sahibi | Ali Semiz |
| Teslim | 31.12.2026, 23.00 (ödev ilanı) |
| Yöntem | Ayrık olay simülasyonu, istatistiksel girdi modelleme, senaryo analizi |
| Uygulama | Python, Excel, AnyLogic; Codex ile aşamalı geliştirme |
| Durum | Tasarım; ham veri, model parametreleri ve yerel yazılımlar henüz doğrulanmadı |

> Bu belge proje için bağlayıcı geliştirme sözleşmesidir. Ödev ilanı önceliklidir. Bulgular, dağılımlar, veri sayıları ve test sonuçları çalışma yapılmadan gerçekmiş gibi yazılamaz. Tasarımdaki önerilen parametreler gerçek veriden ölçülmüş değer değildir.

## 1. Amaç ve kapsam

**Türkçe başlık:** Gerçek E-Ticaret Verileri Kullanılarak Ayrık Olay Simülasyonu ile Ürün Teslimat Süreçlerinin Modellenmesi ve Performans Analizi.

**İngilizce başlık:** Modeling and Performance Analysis of Product Delivery Processes Using Discrete-Event Simulation and Real E-Commerce Data.

Amaç, bir e-ticaret siparişinin oluşturulmasından kargoya verilmesine ve müşteriye ulaşmasına kadar geçen süreleri gerçek kayıtlarla modellemek; farklı süreç iyileştirme varsayımlarının teslimat performansına etkisini ölçmektir. Analiz birimi `order_id` ile tanımlanan sipariştir; her ürün kalemi veya her fiziksel koli ayrı bir varlık sayılmaz. Model, Olist pazaryeri kayıtlarından seçilmiş teslim edilmiş sipariş kohortunu temsil eder; tek bir depo veya bütün Brezilya kargo sisteminin fiziksel modeli değildir.

Araştırma soruları:
- Siparişler arası geliş, siparişten kargoya verilme ve kargodan müşteriye teslim sürelerinin dağılımları nelerdir? Hangi dağılımlar verilerle ne ölçüde uyumludur?
- Temel model ortalama, medyan, P90/P95 teslim süresi ve zamanında teslim oranı açısından ayrılmış gözlem verisine ne kadar yaklaşır?
- İlk veya ikinci süreçte varsayımsal %20 süre azalması ve birleşik iyileştirme senaryosu performansı nasıl değiştirir?
- Aynı girdilerle Python, Excel ve AnyLogic aynı sipariş bazlı sonuçları üretiyor mu?

**Kapsam dışı:** GPS, araç rotalama, harita, filo/personel optimizasyonu, çok depolu ağ, stok yönetimi, fiziksel servis süresi tahmini, web uygulaması, veritabanı, derin öğrenme, maliyet optimizasyonu. Kaynak kapasitesi, hizmet süresi ve kuyruk beklemesi ayrı ayrı gözlenmediği için bunlar temel modele yapay olarak eklenmez. İleride ancak ek veri veya açıkça etiketlenmiş ayrı deney ile genişletilebilir. Başlangıç kapsamı öğrenciye minimum teknik yük getirecek şekilde seçilmiştir.

## 2. Ödev gereksinimleri ve izlenebilirlik

| ID | İlanda istenen | Uygulama ve somut teslim kanıtı | Aşama |
|---|---|---|---|
| R01 | Simülasyon senaryosunun açıklanması | Senaryo belgesi, akış, varsayımlar, giriş/çıkış, sunum | F00, F02, F11 |
| R02 | İnternetten veri seti bulunması (20 puan) | Orijinal kaynak URL, indirme kaydı, SHA-256, veri sözlüğü, ham/işlenmiş veri özeti | F01–F02 |
| R03 | Histogram, matematiksel model, Ki-kare testi | Gerçek veri histogramları, aday dağılımlar, parametreler, sınıf bazlı O/E/χ² ve karar | F03–F04 |
| R04 | (aX+c mod m) rasgele sayı üretimi, Kolmogorov testi | LCG adımları ve formülleri, KS D+/D−/D, kritik değer, karar | F05 |
| R05 | Rasgele değişken üretimi (ters dönüşüm, kabul-ret vb.) | Seçilen dağılımlardan dönüşümler, örnek satırlar, Python/Excel doğrulaması | F06 |
| R06 | Simülasyon tablosu | Sipariş bazlı formüllü Excel, senaryo tabloları, referans çıktı | F07–F08 |
| R07 | Sistem analizi (örn. ortalama gecikme) | Temel ve alternatif senaryo KPI’ları, güven aralıkları, doğrulama, sınırlılıklar | F07, F10 |
| R08 | AnyLogic ortamında simülasyon | Yerel olarak açılıp çalıştırılmış model, çıktı CSV, çalışma kanıtı ve kullanım kılavuzu | F09–F10 |
| R09 | Excel, sunum, AnyLogic dosyalarını tek RAR ile yükleme | Doğrulanmış .rar arşivi; iki kişi ise makale/konferans raporu eklenir | F11 |

İlanda iki kişilik çalışmada Giriş, Literatür, Yöntem, Simülasyon Sonuçlarını Değerlendirme, Tartışma, Kaynaklar içeren makale/konferans formatı istenmektedir. Çalışma tek kişi varsayımıyla planlanmıştır; yine de kısa akademik rapor tavsiye edilir. İki kişi olursa rapor zorunlu kabul edilir. Diğer maddelere puan dağılımı uydurulmaz. Proje boyunca `docs/REQUIREMENTS_TRACEABILITY.md` gerçek dosya yolları ve test kanıtlarıyla güncellenir.

## 3. Veri seti ve veri yönetimi (F01–F02)

### 3.1 Kaynak ve veri sözlüğü

Birincil aday: **Brazilian E-Commerce Public Dataset by Olist**, Kaggle, https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce . Yaklaşık 100 bin sipariş, 2016–2018 dönemi olarak tanıtılmaktadır; kesin satır sayısı, zaman aralığı ve kullanım koşulu indirilmiş sürümden doğrulanır. Tek ana dosya `olist_orders_dataset.csv` yeterlidir; ek dosyalar yalnızca gerekçeli ihtiyaç olursa kullanılır. Kaggle erişim engeli varsa kullanıcıdan dosyayı resmi kaynaktan indirmesi istenir. Alternatif kopya ancak kaynağı ve sürümü doğrulanırsa kullanılabilir. Veri veya kimlik bilgileri uydurulmaz; erişim anahtarı repoya yazılmaz.

| Ham sütun | Anlam / kullanım |
|---|---|
| order_id | Sipariş kimliği, benzersizlik kontrolü |
| order_status | Teslim edilmiş sipariş kohortu |
| order_purchase_timestamp | Siparişin oluşturulduğu zaman |
| order_approved_at | Onay zamanı; isteğe bağlı tanımlayıcı kontrol |
| order_delivered_carrier_date | Kargoya devir zamanı |
| order_delivered_customer_date | Müşteriye teslim zamanı |
| order_estimated_delivery_date | Müşteriye bildirilen tahmini tarih |
| customer_id | Gerekli değil; varsa ham veride tutulur, rapora taşınmaz |

F01 çıktıları: `data/raw/olist_orders_dataset.csv` (orijinal, değiştirilmez), `data/metadata/source.json` (URL, indirme tarihi, dosya adı, SHA-256, boyut, kaynak lisansı/koşulu veya doğrulanamadı notu), `docs/DATA_DICTIONARY.md`, `reports/F01.md`. Veri dosyasının paylaşım izni teyit edilmeden Git veya teslim arşivine tam ham veri konmaz.

### 3.2 Temizleme, birimler ve türetilmiş alanlar

Tek zaman birimi **saat**; raporlarda gün = saat/24. Zaman damgaları kaynakta saat dilimi bilgisi yoksa yerel/naif zaman olarak saklanır; kaynak belirtmedikçe UTC veya Türkiye saati varsayılmaz. ISO tarih formatı kullanılır. Ham kayıtlar korunur; her dışlama gerekçesi ve satır sayısı kaydedilir.

1. Sütunları ve tarih parse başarısını kontrol et; tam aynı tekrarları ve çatışan `order_id` değerlerini ayrı raporla. Çatışan kayıtlar araştırılır, rastgele biri seçilmez.
2. Ana kohort: `order_status == delivered`, zorunlu zamanlar geçerli, `purchase <= carrier <= delivery`. Eksik veya negatif süreli kayıtlar gerekçeli dışlanır. Sıfır süreler korunur ve noktasal kütle olarak ele alınır. SLA eksik/geçersiz olanlar SLA analizinden çıkarılır; ortak temel örneklem seçilirse kayıp açıkça sayılır. İptal, teslim edilemeyen, sansürlü kayıtlar ve bunun yol açtığı seçim yanlılığı raporlanır.
3. Sipariş oluşturma zamanına, eşitlikte kimliğe göre deterministik sırala. Ardışık geliş farkları sadece aynı analiz penceresi/split içinde hesaplanır; ilk kayıt farkı NA. Eşzamanlı siparişler korunur. Kesintili veri aralıkları yapay interarrival olarak kullanılmaz.
4. Aykırı değerleri histogram, kutu grafiği, yüzde 1/99, IQR ile incele. Gerçek uzun gecikmeleri otomatik silme veya winsorize etme. Açık veri hatası dışında bir kırpma gerekirse ayrı duyarlılık deneyi ve sayı/gerekçe ile raporla.

| Türetilmiş alan | Tanım (saat) |
|---|---|
| interarrival_h | purchase_i − purchase_(i−1) |
| pre_carrier_h | carrier − purchase (onay/hazırlama/bekleme dahil toplam geçen süre) |
| transit_h | delivery − carrier (taşıma ve ara beklemeler dahil) |
| total_h | pre_carrier_h + transit_h |
| promised_h | tahmini teslim gününü izleyen gece yarısı − purchase |
| late_h | max(0, total_h − promised_h) |
| on_time | total_h < promised_h ise 1, değilse 0 |

Tahmini teslim günü gün hassasiyetinde ise, o günün bitimine kadar gelen teslimat zamanındadır. Gece yarısı tam sınırda bir sonraki gündür ve on_time=0; late_h=0 olabilir. Ham tahmini tarih gerçekten saat hassasiyetinde ise F02 bunu inceleyip gerekçeli bir ADR ile uygun tanımı sabitler. Pozitif süreler ve SLA gerektiren örneklem koşulları açıkça yazılır. Toplam süre doğrudan üçüncü bağımsız dağılımdan üretilmez.

### 3.3 Örneklem ve doğrulama planı

- İlk olarak tüm uygun kayıtlar için aylık sipariş sayıları, hafta içi/saatlik geliş profili, uç tarih etkileri, sürelerin dönemlere göre değişimi ve eksik oranları çıkarılır. Teslim edilmiş kohortun gelişleri bütün sipariş talebini temsil etmez.
- F02, yeterli gözlemli ve nispeten tutarlı ardışık takvim penceresini belirler; gerekçeyi, başlangıç/bitişi, satır sayılarını `config/model.json` ve raporda sabitler. Uygun pencere yoksa tüm uygun dönem ve heterojenlik sınırlılığı açıkça yazılır; sonuç iyileştirmek için test verisine göre pencere seçilmez.
- Kronolojik yaklaşık %80 eğitim / %20 doğrulama ayrımı (takvim sınırı ve eşzamanlı kayıtlar bölünmeyecek biçimde). Eğitimde model seçimi ve parametre tahmini; doğrulamada temel performans kontrolü. Nadir alt gruplarda küçük örneklem ve zaman değişimi raporlanır.
- `data/processed/orders_clean.csv`, `orders_train.csv`, `orders_validation.csv`, `cleaning_log.csv` ve `reports/F02.md` üretilir. Geçersiz satırların sayısı, her kuralın etkisi, analiz kapsamı ve çıktıların hash değerleri raporlanır.

## 4. İstatistiksel girdi modelleme (F03–F04)

Her girdi için N, ortalama, standart sapma (n−1), min/max, medyan, Q1/Q3, P90/P95/P99, sıfır oranı ve çarpıklık; histogram (gerekçeli bin kuralı, örn. Freedman–Diaconis, sabit değer/IQR=0 fallback), ECDF, uygun dağılımın yoğunluk ve Q-Q/olasılık grafiği. Histogram sınıfları ve Ki-kare sınıfları aynı olmak zorunda değildir. İnterarrival, pre_carrier ve transit temel model girdileridir; promised_h tarih politikasından türeyen ek girdidir ve en azından tanımlayıcı/ampirik olarak incelenir.

### 4.1 Adaylar ve model seçimi

Pozitif sürekli süreler için üstel, gamma, lognormal, Weibull; normal dağılım yalnızca aday karşılaştırması olarak ve negatif süre üretme riski açıkça değerlendirilerek. Normal kabul edilse bile negatif süre olasılığı taşıyan düz normal temel modelde kullanılmaz; gerekirse doğru normalize edilmiş kesikli/truncated alternatif ayrı gerekçelendirilir. Poisson yalnızca sabit zaman pencerelerindeki sipariş sayıları için adaydır, sürekli süreye doğrudan uygulanmaz. Gelişlerde zamana bağlı yoğunluk, bağımsızlık, otokorelasyon ve eşzamanlı olaylar incelenir. Sıfır kütlesi varsa p0 ayrı tahmin edilip pozitif kısım modellenir; sıfırlar sessizce çıkarılmaz. Tamamen sabit veri için deterministik model.

MLE veya açıkça belirtilen başka yöntemle eğitim verisinde tahmin. Süre dağılımlarında uygunsa `loc=0` sabitlenir; SciPy parametre sırası, shape/scale/rate farkı ve birim belirtilir. AIC=2k−2 log L; aynı örneklem ve aynı likelihood tanımı ile karşılaştırılır; noktasal kütle varsa ortak karma likelihood veya pozitif kısım AIC karşılaştırması açıkça etiketlenir. Fitted parametreler JSON ve CSV ile saklanır; `NaN`/sonsuz JSON değeri yazılmaz (sonsuz bin sınırı etiket/string).

### 4.2 Pearson Ki-kare uygunluk testi

H0: gözlemler belirtilen aday dağılımla uyumludur. H1: uyumlu değildir. α=0.05. Eğitim verisinde aday CDF üzerinden önceden belirlenmiş yaklaşık eş olasılıklı sınıflar; örn. 10–20, örneklem ve serbestlik derecesine göre. Alt/üst uçları kapsa; sınıflar örtüşmesin, sınır kuralı sabit olsun. Karma dağılımda sıfır kütlesi ayrı sınıf olarak sayılabilir; düşük beklenen sayı varsa matematiksel olarak komşu sınıfla birleştir, bu mümkün değilse test uygulanamaz diye raporla. E_i=N[F(b_i)−F(a_i)] (noktasal kütle dahil doğru CDF sınırları ile). Beklenen her sınıf sayısı en az 5; gerekirse sınıf birleştir, toplamları koru. O_i ve E_i toplamı N olmalıdır (sayısal tolerans dahilinde).

χ² = Σ (O_i−E_i)²/E_i. K=nihai sınıf sayısı, q=aynı örneklemde tahmin edilen serbest parametre sayısı (varsa p0 dahil), df=K−1−q. df>0 şartı. p=χ² survival function, kritik değer χ²_(1−α,df). p<α ise H0 reddedilir; p≥α ise reddedilemez (kanıtlanmış uyum değil). Tahmini parametrelerle ve veri-bağımlı bin seçimiyle asimptotik yaklaşımın sınırlılığı raporlanır; mümkünse parametreleri her tekrarda yeniden tahmin eden parametrik bootstrap ile ek doğrulama yapılır. Bootstrap uygulanmadıysa açıkça yaz. Bağımsızlık varsayımı bozulursa p-değerini temkinli yorumla.

Çıktı: `outputs/tables/chi_square_bins.csv`, `distribution_fits.csv`, grafikler, `config/distributions.json`. Her aday için O/E tablosu, istatistik, df, p, karar veya uygulanamaz gerekçesi. Kabul edilmeyen dağılımı kabul edilmiş gösterme. Büyük N ile küçük sapmaların reddedilebileceğini tartış. Uygun model yoksa ampirik ters CDF kullan; tüm testler yine sunulur. Gerekirse en iyi parametrik model yalnızca karşılaştırma olarak etiketlenir. Model seçimi: fiziksel destek, testler, grafikler, AIC, bağımlılık ve amaca uygunluk; salt p-değeri sıralaması değil.

### 4.3 Bağımlılık ve SLA

Eğitimde pre_carrier, transit, promised_h arasında Spearman korelasyonu ve dönemsel farklılıklar incelenir. Temel kolay model bağımsız marjinal örnekleme varsayar; bunun savunulabilirliği değerlendirilir. Güçlü bağımlılık (örnek inceleme eşiği |rho|≥0.4, bilimsel kesin sınır değil) veya belirgin SLA koşulluluğu varsa ortak ampirik satır örnekleme ya da ayrı dönem/alt grup modeli duyarlılık olarak eklenir; gerekirse temel model için ADR ile seçilir. Ortak ampirik örnekleme seçildiğinde aynı tarihsel satırdan üç süre birlikte çekilir; Excel/Python/AnyLogic aynı karar ve girdileri kullanır. R05 için her durumda gerçek veriyle bağlantılı en az bir dönüşüm açık şekilde gösterilir. Geliş dağılımı reddedilirse ampirik interarrival veya belgelenmiş dönemsel yaklaşım; tüm simülasyon yöntemleri tek bir parametre dosyasında sabitlenir.

## 5. Rasgele sayı üretimi ve Kolmogorov testi (F05)

Zorunlu doğrusal eşlenik üreteç: X_i=(aX_(i−1)+c) mod m; U_i=X_i/m. Başlangıç seçimi (Park–Miller): a=16807, c=0, m=2147483647, seed=1. Bu, ilandaki genel formülün c=0 özel halidir; hoca mutlaka c≠0 isterse değişiklik ADR ile yapılır ve bütün platformlar yeniden doğrulanır. Tohum 1..m−1. İlk üç durum 16807, 282475249, 1622650073; referans testidir. Python tamsayı aritmetiği, Java `long`, Excel MOD ile uygulanır. Çarpım 2^53'ten küçük olduğundan bu parametreler Excel tamsayı hesaplamasına elverişlidir; hücre sonuçları yine karşılaştırılır. U değerleri yuvarlanmadan saklanır; 0<U<1. Hazır RAND veya RNG ana üreteç yerine kullanılamaz.

N=1000 ilk tasarım test uzunluğu, α=0.05; ilanda başka N belirtilirse değişir. Sıralı u_(i) üzerinde D+ = max(i/N−u_(i)), D− = max(u_(i)−(i−1)/N), D=max(D+,D−). H0 uniform(0,1). Yaklaşık kritik değer 1.36/√N (N=1000 için yaklaşık 0.0430); SciPy `kstest` iki taraflı p-değeri ve kullanılan yöntem raporlanır. Kritik değer yaklaşık olduğu için sınırdaki farklılık açıklanır, ana karar seçilmiş tek kurala göre verilir. Test dağılımın tek boyutlu uniformluğunu değerlendirir; LCG dizisinin bağımsızlığını veya kriptografik güvenliğini kanıtlamaz, p-değeri IID varsayımı altında nominaldir. İsteğe bağlı lag-1 korelasyonu ve seri grafiği.

Çıktılar: Excel'de sıra, önceki X, yeni X (MOD), U, sıralı U, i/N, (i−1)/N, D+ ve D−; Python aynı satırları verir. 1000 sayıyı üretip sonuçları görmeden seed seçme; seed değiştirilerek test geçirilmeye çalışılmaz.

## 6. Rasgele değişken üretimi (F06)

Rasgele değişkenler F04'te seçilen dağılımlardan aynı LCG U değerleriyle üretilir. Örnek ters CDF formülleri (gerçek seçimi F04 belirler):

- Üstel: X=−ln(1−U)/λ = −scale·ln(1−U).
- Weibull: X=scale·[−ln(1−U)]^(1/shape).
- Lognormal: X=exp(μ+σ·Φ⁻¹(U)); SciPy `scale=exp(μ)`.
- Gamma: X=F⁻¹_gamma(U; shape, scale) (sayısal ters CDF; Excel GAMMA.INV).
- Ampirik: sıralı x_(1..n) için x_(ceil(nU)); eşit ağırlıklı basamak CDF, interpolasyon yok.
- Sıfır kütlesi p0: U≤p0 ise X=0, değilse pozitif bileşen için U'=(U−p0)/(1−p0). p0=1 özel durumu deterministik sıfır. U' sınırları numerik güvenlik için test edilir.

İki platformdaki formül aynı matematiksel parametreleri kullanır; Excel fonksiyon adları dosya içinde OOXML İngilizce standardına uygun yazılır. Gerekirse Excel sayısal fonksiyonların sürüm uyumluluğu doğrulanır. Kabul-ret yöntemi zorunlu değildir; seçilirse zarf, kabul koşulu ve değişken sayıda U tüketimi açıkça belgelenir. Temel tasarım ters dönüşümdür.

Her tekrar için 4 U/sipariş: arrival, pre_carrier, transit, promised. Ortak ampirik model seçilirse kullanılmayan U'lar yine tüketilir; model değişiminde akış kaymaz. Birinci sipariş t=0, ilk arrival U tüketilir ama uygulanmaz. R=30 ve N=1000 önerilen ilk deney değerleridir. Deney akışları ana seed=1 üzerinden sabit uzunluklu ardışık, çakışmayan durum bloklarına ayrılır: tekrar r'nin başlangıç durumu Python `pow(a, 4*N*r, m)` (r sıfırdan başlar). Bunların istatistiksel bağımsızlığı garanti değildir. KS doğrulama dizisi ayrı amaçlıdır; deneyde aynı algoritma kullanılır. Senaryolar aynı tekrar/sipariş U değerlerini paylaşır (common random numbers). Deney manifesti N, R, seed/state, parametre hash, sıra ve senaryo faktörlerini içerir. Excel ve AnyLogic için ortak `simulation_inputs.csv` gerçek LCG çıktılarından türetilir; sürümlenmiş CSV üzerinde sipariş ID ve seed izlenebilir.

Dönüşümler için sabit U test vektörleri (0.01, 0.25, 0.5, 0.75, 0.99), teorik/ampirik karşılaştırma grafikleri, sonlu ve negatif olmayan sonuç kontrolü; ampirik sınır testleri. Gerçek girdi modelinin uyumsuzluğu, dönüşüm kodu hatasıyla karıştırılmaz.

## 7. Ayrık olay modeli (F07)

### 7.1 Kavramsal akış ve olaylar

`Source → Delay(pre_carrier) → Delay(transit) → Sink`

Varlık: Order, benzersiz sim_id, repeat_id, arrival_h, pre_h, transit_h, promised_h, senaryo, teslim zamanı. Olaylar: sipariş girişi, kargoya devir, müşteriye teslim. İki aşama paralel siparişleri kabul eden gecikme bloklarıdır; aynı siparişte ardışık işler. Kaynak kapasitesi sınırsız varsayılır ve bunun gerçek kapasite tahmini olmadığı açıkça belirtilir. Süreler zaten gözlenen beklemeleri içerir; ilave kuyruk eklemek çifte sayım olur. Ölçülebilir WIP ve süreçteki sipariş sayısı vardır fakat kaynak kullanım oranı veya gerçek kuyruk bekleme süresi iddia edilemez.

SimPy veya eşdeğer Python olay motoru. Olay bağları (aynı zaman) deterministik ID/olay kuralıyla işlenir; zaman ağırlıklı WIP için sıfır süreli eşzamanlı olay sırasının alanı etkilemediği test edilir. Gelişler 1. sipariş 0, sonraki t_i=t_(i−1)+gap_i. N sipariş girdikten sonra yeni giriş durur ve son teslimata kadar çalışılır (drain). Bu sonlu kohort deneyi, durağan kuyruk analizi değildir; warm-up uygulanmaz. Sonlanma T=max(delivery_h). Başlangıçta sistem boş; WIP alanı Σ(total_h), ortalama WIP=Σ(total_h)/T, T>0 ise; max WIP için aynı zamanda çıkış/giriş bağ kuralı açıklanır. T=0 durumunda oranlar NA.

### 7.2 Sipariş bazlı tablo sözleşmesi

`repeat_id, scenario_id, sim_id, u_arrival, u_pre, u_transit, u_promised, gap_h, arrival_h, pre_base_h, transit_base_h, pre_h, transit_h, promised_h, handoff_h, delivery_h, total_h, due_h, late_h, on_time`.

handoff=arrival+pre; delivery=handoff+transit; total=delivery−arrival; due=arrival+promised; late=max(0,delivery−due); on_time=delivery<due. Bütün zamanlar t0'a göre saat. Senaryolarda promised_h aynı kalır; bu, sipariş anındaki bildirilen teslim vaadinin değişmemesi varsayımıdır. SLA sınırında kayan nokta farklılığı varsa ayrı sınır testleri ve ortak tolerans/yuvarlama politikası ile çözülür; zamanında bayrağı birebir eşleşmelidir.

### 7.3 Senaryolar

| ID | pre factor | transit factor | Anlam |
|---|---:|---:|---|
| S0 | 1.0 | 1.0 | Temel |
| S1 | 0.8 | 1.0 | Kargoya devir öncesi toplam sürede varsayımsal %20 azalma |
| S2 | 1.0 | 0.8 | Taşıma toplam süresinde varsayımsal %20 azalma |
| S3 | 0.8 | 0.8 | Birleşik varsayımsal iyileştirme |

Bu oranlar ölçülmüş müdahale etkileri değildir; what-if deneyi. Senaryoların aynı örneklerle karşılaştırılması nedeniyle teslim sürelerinin kötüleşmemesi ve geç kalma oranının artmaması beklenen matematiksel invarianttır. Alternatif %10/%30 duyarlılık deneyi isteğe bağlıdır. Gelişler ve SLA aynı tutulur. S3'te toplam süre %20 azalır (sıfır toplamlar hariç oransal ifade); bu bir doğruluk testi, bağımsız bulgu değildir.

### 7.4 Küçük doğrulama örneği (sentetik, gerçek veri değildir)

| ID | Geliş | Pre | Transit | Vaat | Devir | Teslim | Toplam | Gecikme | Zamanında |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 2 | 3 | 6 | 2 | 5 | 5 | 0 | 1 |
| 2 | 1 | 4 | 2 | 5 | 5 | 7 | 6 | 1 | 0 |
| 3 | 3 | 1 | 1 | 2 | 4 | 5 | 2 | 0 | 0 |

Beklenen ortalama teslim süresi 13/3 saat, ortalama gecikme 1/3 saat, zamanında 1/3, teslim edilen=3, T=7, ortalama WIP=13/7. Üçüncü sipariş tam sınırda teslim edildiği için on_time=0. Bu fixture platform testidir; analizde gerçek veri gibi kullanılamaz.

## 8. Excel teslimi (F08)

`excel/Urun_Teslimat_Simulasyonu.xlsx` tek başına okunabilir, Türkçe açıklamalı, formüllü ve dış link/makro gerektirmeyen çalışma kitabı olmalıdır. Önerilen sayfalar (31 karakter sınırı gözetilir):

| Sayfa | İçerik |
|---|---|
| Kilavuz | Proje, veri kaynağı, birimler, hücre renkleri, nasıl yeniden hesaplanır |
| Parametreler | N, R, seed, a/c/m, alfa, seçilen dağılımlar ve faktörler |
| Veri | Eğitim/validasyon etiketi ile kullanılan girdiler; büyükse açıkça belirtilen kapsam ve özet |
| Istatistik | Tanımlayıcı ölçüler ve histogram verileri; grafikler |
| Dagilim_Kare | Aday parametreler ve Ki-kare O/E, katkılar, df, p, karar |
| LCG | Önceki durum, MOD formülleri, U |
| KS | SMALL/sıralama, D+/D−, D, kritik değer, karar |
| Donusum | Ters CDF formülleri, yardımcı ampirik tablolara referanslar |
| Sim_S0..Sim_S3 | Her senaryo için en az bir tam tekrar, sipariş bazlı formüller |
| KPI | Dört senaryonun formüllü tek tekrar KPI'ları, ayrıca 30 tekrar Python sonuçları etiketli |
| Tekrarlar | Senaryo/tekrar düzeyi özet, güven aralığı hesapları |
| Dogrulama | Referans satırlar, Python karşılaştırması, tolerans, bilinen sınırlılıklar |

Örnek `=MOD(a*Xprev+c,m)`, `=X/m`, `=MAX(0,delivery-due)`, `=IF(delivery<due,1,0)`, `=SUMPRODUCT(...)` gibi formüller gerçek hücre referansları ile üretilir; örnek isimler doğrudan geçersiz formül olarak bırakılmaz. χ², df, p (`CHISQ.DIST.RT`) ve kritik değer, KS D, dönüşümler ve simülasyon süreleri formüllü olmalı. Parametre tahmini Python'dan alınabilir; gerçek girdi, Python ile hesaplanan istatistikler ve Excel formülleri net etiketlenir. Ampirik CDF veri tablosu çalışma kitabına eklenir. Formül hücreleri ile salt kaynak değerleri renk/legend ile ayrılır. Otomatik filtre, dondurulmuş başlık, uygun sayı/tarih formatı, okunur grafik ve birimler.

OpenPyXL formülleri hesaplamaz. Excel veya onaylı uyumlu hesaplama motorunda yeniden hesaplat, dosyayı kaydet, hata hücresi (#REF!, #VALUE!, #NUM!, #NAME?, #DIV/0!) ve cache değerlerini kontrol et. Gerçek Excel ortamı yoksa `PARTIAL`; formüllerin varlığı tek başına hesaplama doğrulaması değildir. En az 3 fixture satırı, ilk 100 LCG satırı, bütün referans tekrar sipariş satırları ve KPI'lar Python ile karşılaştırılır. Ham/işlenmiş veri boyutu Excel sınırını aşarsa seçili veri ve tam analiz kanıtı ayrılır, kapsam gizlenmez.

## 9. AnyLogic uygulaması (F09)

En geç F00'da kurulu AnyLogic sürümü/lisansı tespit edilmeye çalışılır; F09'da yerel açma/çalıştırma zorunlu kapıdır. Personal Learning Edition uygunsa kullanılabilir, lisans sınırları kurulu sürümde doğrulanır. Model zaman birimi **hours**. `Main` ve gerekirse özel `Order` agent tipi; Source (manifestteki geliş zamanları için arrival table veya kontrollü inject), iki Delay (agent.pre_h ve agent.transit_h; kapasite en az N, kaynak beklemesi yok), Sink. Her girişte ID ile doğru satır eşleştirilir; eşzamanlı giriş ve sıfır süre test edilir. Rota/animasyon zorunlu değil; sade akış diyagramı ve KPI ekranı yeterli. Model parametreleri N, scenario, giriş dosyası, çalışma süresi veya tamamlanma koşulu. Delay süreleri bağımsız yeniden çekilmez; Python ile üretilen LCG girdi manifestini okuyan eşitlik modu zorunludur. Bu, gerçek istatistiksel girdilerle stokastik örneklerin yeniden oynatılmasıdır, bitiş sonuçlarının önceden içeri alınması değildir. AnyLogic kendi olaylarıyla handoff/delivery zamanlarını hesaplar. İsteğe bağlı native stochastic mode ayrı etiketlenir ve RNG eşitliği iddia edilmez.

Teslim: `anylogic/Urun_Teslimat_Modeli.alp` veya kurulu sürümün gerçek açılabilir proje formatı (gerekli yardımcı dosyalar dahil), `anylogic/README.md`, göreli yollarla girdi CSV, `outputs/anylogic/` içinde sipariş bazlı gerçek çalışma çıktısı ve ekran görüntüsü/log. UI'da Source, Delay, Delay, Sink; tamamlanan N, ortalama teslim, gecikme, zamanında oranı görünür. Senaryo seçimi ve en az S0/S1/S2/S3 birer referans tekrar çalıştırılır. Son sipariş çıkışına kadar çalışma; stop time kesme hatası yok. `sim_id` ile join ve eşitlik: LCG state/id/flag kesin; zamanlar mutlak 1e−6 saat veya bağıl 1e−9 (hangisi büyükse), raporlanan KPI aynı birim/tolerans. Tek platform fixture sapması varsa neden incelenir; manuel değer değiştirilmez.

Codex, sürüme uygun Java ifadeleri, dosya/manifest ve kurulum kılavuzu hazırlayabilir. Gerçek `.alp` oluşturmak için GUI gerekirse kullanıcıya adım adım talimat verilir. XML benzeri sahte model dosyası, Java kodu veya ekran görüntüsü gerçek çalıştırılmış model yerine geçmez. Derlenip yerel AnyLogic'te çalışmadan F09 PASS olamaz.

## 10. Sistem analizi ve bilimsel doğrulama (F10)

Her senaryo/tekrar için N, tamamlanan/eksik, ortalama/medyan/P90/P95 toplam süre, ortalama pre/transit, ortalama gecikme (tüm siparişler), yalnız geç teslimlerde ortalama gecikme (yoksa NA), zamanında teslim oranı, geç teslim oranı, T, ortalama WIP ve uygun olursa maksimum WIP. Gecikme birimi saat/gün, oran % olarak tutarlı. Eşik anı kuralı korunur. Sonlu deney için throughput=N/T (T>0) yalnız gözlem ufkuna göre verilebilir; kapasite değildir.

R=30 tekrar için tekrar ortalamaları, örnek SD ve %95 t güven aralığı (ortalama ± t_(0.975,R−1)*s/√R), IID/LCG bağımsızlık sınırlılığı belirtilir; oran aralıkları fiziksel sınırları aşarsa açıklanır (gerekirse uygun ek yöntem). Ortak U ile S1/S2/S3−S0 eşleştirilmiş farkları, mutlak ve yüzde fark; payda 0 ise NA. Yüzdelik metriklerde tekrar içi P90/P95 ile tekrarlar arası ortalamanın farkı açıklanır. Python ana toplu deney; Excel formüllü en az bir tekrar; AnyLogic en az her senaryoda bir eşitlik tekrarı. 30 tekrarın tamamının AnyLogic'te koşulduğu ancak gerçekten koşulursa yazılır.

Doğrulama iki ayrı düzeyde: (i) verification: elle fixture, formül, motor ve platform eşitliği; (ii) validation: ayrılmış gerçek sipariş kohortunun ortalama, medyan, P90, ECDF, SLA oranı ve geliş özellikleriyle S0 karşılaştırması. Ön hedefler: ortalama ve P90 göreli farkı ≤%15, zamanında oran farkı ≤5 yüzde puanı; bunlar proje içi tanısal hedeflerdir, bilimsel zorunluluk/başarı garantisi değildir. Aşılırsa sonuçlar değiştirilmez; nedenleri (zaman kayması, bağımlılık, seçim yanlılığı, model sadeleştirmesi) açıklanır ve gerekirse eğitim verisine dayalı iyileştirme + yeni doğrulama tasarımı yapılır. Test verisi üzerinde tekrar tekrar model seçilmez. Görseller: dağılım karşılaştırması, senaryo KPI grafikleri, gecikme/teslim ECDF, güven aralıkları ve özet tablo. Nedensel veya Türkiye'ye genellenebilir sonuç iddia edilmez.

## 11. Teknik mimari ve tekrarlanabilirlik

Python 3.11 veya 3.12 tercih, kurulu uyumlu sürüm F00'da seçilir. Windows PowerShell uyumlu .venv; pandas, numpy, scipy, matplotlib, simpy, openpyxl, python-pptx, pytest, ruff önerilir. Sürümler F00'da gerçek kurulumdan sabitlenir; sürüm uydurulmaz. Python standard library ile config ve log; gereksiz framework yok. Tüm yollar proje köküne göre, UTF-8, ham veri değişmez, grafikler başlıksız değil (Türkçe, birim). `python -m ...` veya tek belgelenmiş CLI komutu; manuel notebook çıktıları tek otorite olamaz. Parametreler hard-code edilmez; config JSON, run manifest, deterministic seed ve kaynak/çıktı hash'leri. Python paket importu veri dosyası yokken bozulmaz; veri gerekirse açıklayıcı hata. Python, Excel, AnyLogic arasında ortak girdi sözleşmesi.

```text
URUN-TESLIMAT-SIMULASYONU/
  AGENTS.md  README.md  PLANS.md  pyproject.toml  requirements.txt  .gitignore
  config/                 # model.json, distributions.json, experiment.json (aşamalarında)
  docs/                   # TECHNICAL_SPEC.md, DATA_DICTIONARY.md, ADR, izlenebilirlik
  prompts/                # F00.md ... F11.md
  data/raw/               # indirilmiş özgün veri (Git dışı)
  data/processed/         # temiz ve ayrılmış veri (Git dışı)
  data/metadata/          # kaynak ve hash bilgisi
  src/delivery_sim/       # config, data, stats, rng, variates, simulation, excel, analysis
  tests/fixtures/         # küçük, açıkça sentetik test dosyaları
  notebooks/              # isteğe bağlı keşif
  outputs/tables/         # makine okunur CSV/JSON
  outputs/figures/        # PNG/SVG
  outputs/anylogic/       # gerçek model koşu çıktıları
  excel/                  # xlsx
  anylogic/               # model + kılavuz + gerekli girdiler
  presentation/           # pptx
  reports/                # F00..F11, nihai rapor
  submission/             # son arşiv ve teslim manifesti
```

Aşamalar boyunca değişiklik kaydı `docs/DECISIONS.md` (ADR) tutulur: tarih, karar, neden, alternatif, etkilediği R/F, doğrulama. Ham veri, büyük çıktı, venv, cache, credential ve kişisel yollar Git'e girmez. Git yerel, kullanıcının açık isteği olmadan push/remote oluşturma yok. İlkeler `AGENTS.md` içinde kısa ve uygulanabilir; ayrıntı bu belgede. Her aşama için gerçek komutlar, exit code, değişen dosya, test sayıları, engeller, kabul kriteri sonucu ve bir sonraki aşama raporu. Durumlar PASS (bütün zorunlu kanıtlar), PARTIAL (bir kısmı doğrulanmadı), FAIL (zorunlu kontrol başarısız), BLOCKED (ön koşul yok). Son üçü sonraki aşama için onay değildir; çözülebilir işler ve engel ayrılır. Birim testleri sentetik fixture ile, gerçek veri analiz testleri gerçek veriyle. Test geçirme amacıyla doğrulama zayıflatılmaz.

## 12. Aşama planı ve geçiş kapıları

| Aşama | İş ve asgari kabul kriteri | Kanıt |
|---|---|---|
| F00 | Git kökü, talimatlar, plan, klasörler, ortam/sürüm kontrolü, import ve smoke test, AnyLogic/Excel keşfi | reports/F00.md, git status, test çıktısı |
| F01 | Kaynak URL, gerçek dosya veya erişim engeli; doğrulanmış başlık, SHA-256 ve koşullar | source.json, sözlük, F01.md |
| F02 | Deterministik temizleme; süre invariants, kayıp sayıları, eğitim/doğrulama ayrımı ve pencere ADR | CSV, testler, F02.md |
| F03 | Üç temel girdi ve SLA için istatistik, histogram, ECDF ve bağımlılık incelemesi | grafikler, tablolar, F03.md |
| F04 | Adaylar, gerçek Ki-kare sınıfları, df/p/karar, fallback, parametre manifesti | distribution_fits, chi_square_bins, F04.md |
| F05 | LCG elle referans vektörü, N=1000 KS tüm adımları, bağımsız hesap kontrolü | RNG CSV, KS JSON, F05.md |
| F06 | Ters CDF, sınır testleri, aynı U ile örnekler, deney manifesti | variates CSV, F06.md |
| F07 | Olay motoru, sentetik fixture, N tamamlanması, dört senaryo ve referans CSV | testler, simulation_inputs/results, F07.md |
| F08 | Formüllü XLSX, gerçek recalculation, referans satır ve KPI eşitliği | xlsx, doğrulama raporu |
| F09 | Gerçek AnyLogic dosyası; dört senaryo en az birer tekrar, Python ile çıktı eşitliği | model, CSV, gerçek çalışma kanıtı |
| F10 | 30 tekrar, eşleştirilmiş senaryo farkları, CI, held-out validation, sınırlılıklar | tablolar, grafikler, F10.md |
| F11 | Sunum, rapor koşulu, tüm R'ler kanıtlı, arşiv test edilip açılmış | pptx, model, xlsx, .rar, manifest |

F07 erken senaryo prototipi, F10 nihai deney. Excel F08'de referans koşu ve formül doğrulaması ile tamamlanır; F10'daki nihai tekrar sonuçları F11'den önce aynı workbook'a kontrollü olarak eklenir. F09 başarısızlığı Python başarısıyla örtülmez. Aşamaların her biri ayrı Codex promptu ile yürütülür; F00 dışındaki promptlar önceki gerçek rapora göre hazırlanır. Yeni sohbet için TECHNICAL_SPEC, AGENTS, PLANS, son rapor, Git diff/status okunur.

## 13. Sunum, rapor ve nihai teslim (F11)

Önerilen 18–22 slayt: kapak; problem/amaç; senaryo/varsayımlar; veri kaynağı ve sözlük; temizleme; histogram; aday dağılımlar; Ki-kare sınıf ve kararları; LCG ve KS (örnek adım); ters dönüşüm; olay akışı; Excel tablosu; AnyLogic gerçek ekran/çıktı; deney tasarımı; KPI sonuçları; güven aralığı ve karşılaştırma; doğrulama; sınırlılıklar; sonuç; kaynakça. Öğrenci bilgileri yalnız doğrulanmış değerler; ders adı/hoca/numara bilinmiyorsa placeholder açıkça işaretlenir ve finalde doldurulur. Grafikler gerçek çıktıdan gelir, uydurma screenshot kullanılmaz.

Makale/konferans raporu iki kişi ise zorunlu: başlık/özet/anahtar kelimeler, giriş, literatür, veri ve yöntem, matematiksel modeller/testler, deney, simülasyon sonuçlarının değerlendirilmesi, tartışma/sınırlılık, sonuç, kaynaklar. Tek kişi ise kısa rapor destekleyici. Literatür F03–F04/F11'de gerçek akademik kaynaklar üzerinden hazırlanır; DOI ve alıntı doğrulanır. Ödevin şartı olmayan dergi şablonu veya sözde yayın garantisi yok.

Asgari arşiv: `Urun_Teslimat_Simulasyonu.xlsx`, `Proje_Sunumu.pptx`, `Urun_Teslimat_Modeli.alp` (ve gerekliyse yardımcı dosya/girdi), iki kişi ise rapor PDF. Önerilen ekler: kısa README, veri kaynağı/metadata, kullanılan model girdileri (lisans izin veriyorsa), reproducibility manifesti, rapor. Tam ham veri ve Python kodu ilanda zorunlu değil; izin/yer boyutu ve öğretim elemanı tercihine göre eklenebilir. ZIP uzantısı RAR olarak değiştirilmez. WinRAR/gerçek RAR üreticisi ile `Ali_Semiz_Proje_31.rar`, arşiv bütünlük testi, ayrı klasöre çıkararak Excel/PPTX/AnyLogic yeniden açma, göreli yol kontrolü, dosya hash listesi. RAR üreticisi yoksa dosyaları staging'e hazırla ve gerçek RAR oluşturma adımlarını ver; teslim durumu PARTIAL. Sisteme yükleme öğrenci sorumluluğundadır; başarı mesajı görülmeden teslim edildi denmez.

## 14. Önerilen çalışma takvimi

10–11 Aralık F00/F01; 12–14 Aralık F02/F03; 15–17 Aralık F04–F06; 18–20 Aralık F07/F08; 21–23 Aralık F09/F10; 24–27 Aralık F11; 28–31 Aralık düzeltme ve teslim tamponu. AnyLogic erişimi ilk gün kontrol edilerek risk erkenden görülür. Bu bir öneri, bitirme garantisi değildir.

## 15. Kaynaklar ve henüz açık noktalar

Başlangıç kaynakları (10.12.2026, dokümantasyon ve veri kaynağı adayları):
- Olist, Brazilian E-Commerce Public Dataset: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- AnyLogic Source: https://anylogic.help/library-reference-guides/process-modeling-library/source.html
- AnyLogic Delay: https://www.anylogic.help/library-reference-guides/process-modeling-library/delay.html
- AnyLogic Process Modeling blocks: https://anylogic.help/online/libraries/process-modeling/pml-blocks.html
- OpenAI Codex AGENTS.md: https://learn.chatgpt.com/docs/agent-configuration/agents-md
- OpenAI Cookbook, phase workflow: https://github.com/openai/openai-cookbook/blob/main/examples/codex/iterating-development-workflows-with-codex.md

Bunlar uygulama başlangıç referanslarıdır; istatistik yöntemlerinin akademik kaynakları ve gerçek veri lisansı sonraki aşamalarda doğrulanıp kaynakçaya eklenir. Açık noktalar: Olist dosyasının gerçek sürümü ve dağılım sonuçları; çalışma penceresi; Excel/AnyLogic kurulumu ve lisans; öğretim elemanının c=0 ve tarih SLA tanımı konusunda ek tercihleri; grup sayısı ve kapak bilgileri. Varsayılan seçimler değişirse ADR ve testlerle takip edilir. Bu belge gerçek test veya sonuç raporu değildir.
