# Veri kaynağı ve edinme

Olist, Brazilian E-Commerce Public Dataset, Kaggle sürüm 2: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Lisans CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/ . Atıf, ticari olmayan kullanım ve uyarlamalarda aynı lisans koşulları geçerlidir. Ham ve sipariş düzeyindeki türetilmiş veriler bu depoya dahil edilmedi.

## Dosyalar

- data/raw/olist_orders_dataset.csv — SHA-256 8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf
- data/raw/olist_customers_dataset.csv — SHA-256 983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2

İlk dosya temel sipariş analizine, ikinci dosya M4 eyalet eşleştirmesine yarar. Hash değerleri projede edinilen dosyaların yerel doğrulama değerleridir.

Kaggle sayfasından v2 dosyalarını indirip ilgili CSV'leri data/raw içine çıkarın. Projede sipariş CSV'si resmi Kaggle dosya API'sinden tek üyeli ZIP olarak alındı. Dosya uç noktası https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce/olist_orders_dataset.csv?datasetVersionNumber=2 . Erişim kimlik doğrulaması gerektirirse Kaggle'ın kendi oturum ve API yönergelerini izleyin. Anahtarları depoya, komut geçmişine veya paylaşılan dosyalara yazmayın.

Veri doğrulaması ham dosyayı değiştirmez. Ön işleme sipariş kimliği, durum, zorunlu tarihler ve kronolojiyi denetler; analiz penceresi ve kronolojik ayrım üretir. M4 müşteri tablosunu customer_id üzerinden çoktan bire eşler. Eyaletin satın alma anında bilindiği varsayılır.

Kaynak metadata: [source.json](metadata/source.json). Büyük kayıt düzeyindeki çıktılar ve türetilmiş havuzlar paylaşılmaz. Türetilmiş toplulaştırılmış tablolar ve grafikler Olist atfı ve CC BY-NC-SA 4.0 koşullarıyla sunulur. Sentetik test örnekleri tests/fixtures altında ayrı tutulur.
