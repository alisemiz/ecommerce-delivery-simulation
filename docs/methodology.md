# Yöntem

## Veri ve tanı

[Ön işleme](../src/delivery_sim/preprocessing.py) C01–C05 kurallarını uygular. [İstatistik](../src/delivery_sim/statistical_analysis.py) describe, histogram, ecdf, correlations, acf ve takvim profillerini hesaplar. [Dağılım uyumu](../src/delivery_sim/distribution_fitting.py) MLE adaylarını, [Ki-kare](../src/delivery_sim/goodness_of_fit.py) sınıf frekanslarını değerlendirir. 20 adayın nominal reddi üzerine ampirik yaklaşım kullanıldı. Tahmin edilmiş parametreler ve sınıf seçimi nominal p değerlerini sınırlar.

## Üretim

[LCG](../src/delivery_sim/rng.py) tamsayı durumlarını ve ileri atlamayı uygular. [KS](../src/delivery_sim/ks_uniformity.py) iki taraflı ECDF farkını SciPy ile karşılaştırır. [Ters dönüşüm](../src/delivery_sim/variate_generation.py) basamaklı ampirik CDF kullanır. Üç süre aynı geçmiş satırdan çekilir. Toplam süre kargo öncesi ve taşıma sürelerinin toplamıdır. Gecikme max(0, toplam - vaat) ve zamanında teslim toplam < vaat koşuludur.

## Seçim ve olaylar

[improvement.py](../src/delivery_sim/improvement.py) M0/M1 karşılaştırmasını ve kullanılabilir geçmiş kuralını içerir. [regional_model.py](../src/delivery_sim/regional_model.py) M4 için çeyrek ve eyalet, çeyrek, genel sırasını uygular. Eşik 200 kayıttır. Tarihsel kaydın satın alma ve teslimi bölme başlangıcından önce olmalıdır. Seçim puanı dokuz normalize hata teriminin bölme ortalaması ve 0,25 × bölmeler arası örnek standart sapmasından oluşur. %2 yakınlıkta daha basit modele öncelik verilir.

[SimPy](../src/delivery_sim/simulation.py) olay motorunda geliş, kargo devri ve teslim olaylarını yürütür. WIP yarı açık aralıklarla hesaplanır. Eşleştirilmiş senaryolar ortak temel girdileri kullanır. [Deney ayarları](../config/f10i_m4_v1.json)
