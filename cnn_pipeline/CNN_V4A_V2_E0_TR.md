# V4-A V2-E0 · Görülmemiş çekim günlerinde FP32

**7.336/9.071 doğru, 79 gün.** Dış fold tahminlerinde doğruluk %80,87, günlere eşit ağırlık verildiğinde %77,97. En düşük sınıf recall değeri bug için %50,69. Bu ölçüm geliştirme havuzuna aittir. Bağımsız kabul verisi henüz yok.

## 1. Gerçek veri edinimi

[InsectDCT](https://zenodo.org/records/21154490) eğitim ZIP’inin 4,64 GB’lık tamamı yerine merkez dizini ve ilgili kamera görüntüleri HTTP Range ile alındı. Üye adı, CRC32, uzunluk ve SHA-256 denetlendi. [GBIF](https://www.gbif.org/occurrence/search) üzerinden Almanya kaynaklı sekiz Heteroptera türüne ait 32 fotoğraf indirildi. Görüntüler toplam 63,01 MB. Üretilen inceleme kolajları ve artırma örnekleri bu sayılara dahil değil.

| Etiket | İndirilen kayıt | Benzersiz | Geçici eşleme | Pilot için doğrulanan | Ayrı gözlem grubu |
|---|---:|---:|---:|---:|---:|
| bug (GBIF) | 32 | 32 | 27 | 5 | 5 |
| beetle (Rhagonycha fulva) | 823 | 823 | 823 | 0 | 0 |
| fly_sarco | 811 | 809 | 811 | 0 | 0 |
| hfly_sphaero | 604 | 604 | 604 | 0 | 0 |
| Hemiptera, eşlenmedi | 1.628 | 1.628 | 0 | 0 | 0 |
| **Toplam** | **3.898** | **3.896** | **2.265** | **5** | **5** |

Geçici eşleme ham üyeleri sayar, iki birebir tekrar dahildir. 206 kayıt başka bir harici kayda pHash mesafesi ≤6 uyarısı verdi. Bunlar doğrulanmış kopya sayısı değildir. 9.071 geliştirme görüntüsüyle birebir veya bu eşikte yakın eşleşme yok. Tarihsel testle karşılaştırma yapılmadı.

- InsectDCT arşivi CC BY 4.0. İndirilen kırpımlarda dosyaya özgü lisans ve güvenilir birey/iz kimliği doğrulanamadı. 823 Rhagonycha üyesi tek tür ve yalnızca dört NI2 ay/gün kodu içeriyor. Hemiptera etiketi Heteroptera ve Graphosoma dışlamasını garanti etmiyor. Otomatik birleştirme yapılmadı.
- Geniş bug sınıfına uyumlu beş GBIF örneği farklı gözlem, gün ve fotoğrafçıdan geliyor. Dört CC BY 4.0 ve bir CC0 medya kaydı doğrulandı. Orijinal bağlantılar, atıf ve gözlem bilgileri [pilot manifestinde](data_external/v4a_v2/verified.json). Bunlar doğal arka planlı yardımcı araştırma örnekleri. Gerçek birey bağımsızlığı ve platform koşullarına uygunluk garanti edilemiyor.
- [IHC v1](https://zenodo.org/records/21690971) kısıtlı. [Açık v2](https://zenodo.org/records/21765014) CC BY 4.0. 42,2 MB DuckDB doğrulandı. [Envanter](data_external/v4a_v2/ihc_inventory.json) 21.084 flesh_fly karesini 67 klasörde gösteriyor. Etiket Oestroidea düzeyinde kaldığından Sarcophagidae doğrulanamıyor. 4,37 GB arşiv alınmadı.
- [AMI](https://zenodo.org/records/12554005) 16,01 GB, kayıt lisansı MIT. Medya hakları ve örtüşme belirsiz. [Insect Detect v2](https://zenodo.org/records/8325384) CC BY-NC-SA 4.0 mevcut kaynak. [İlk sürüm](https://zenodo.org/records/7725970) 10,2 MB CC BY 4.0, geniş etiketler ve v2’ye aktarılan kareler nedeniyle yalnızca metadata incelendi. [Makalede](https://doi.org/10.1371/journal.pone.0295474) geçen 97.671 görüntünün açık arşivi doğrulanamadı. [Analiz ZIP’i](https://zenodo.org/records/10171524) R betikleri ve CSV dosyaları içeriyor. Yazarların görüntü, lisans ve çekim kimliği sağlaması gerekiyor.
- [Orchard’ın 51 gün grubu](data_external/v4a_v2/holdout_candidates.json) eğitim dışı ayrıldı. On sınıf ve yapay çiçek platformu kapsamı eksik. Gelecek kabul kümesi için yeni saha, kamera ve tarihlerde on sınıfı kapsayan kayıtlar edinilmeli. Aynı video/ziyaret ve yakın kopyalar bölünmemeli. Bu koşul sağlanana dek harici eğitim başlatılmamalı.

## 2. Dört fold ve maliyet

Orijinal train ve validation havuzu birleştirildi. 9.071 benzersiz SHA-256 var. Farklı günlerde pHash mesafesi ≤4 olan [10 çift](outputs/v4a_v2_e0/pairs.png) incelendi. Birebir aynı kare saptanmadı. Gün, birey kimliğinin vekilidir. Tüm dış ve iç bölmeler on sınıfı kapsıyor. Her iç doğrulama 12 gün, sınıf başına en az 36 görüntü ve 3 gün. Her eğitimde sınıf başına en az 10 gün. RGB istatistikleri yalnızca ilgili eğitim bölümünden hesaplandı.

| Fold | Eğitim | İç | Dış | Dış gün | Seçim | Süre sn | Doğruluk % | Makro R | Makro F1 | Min. R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | 5390 | 1347 | 2334 | 20 | [e41](outputs/v4a_v2_e0/F1/V4-A/epoch_41.pt) | 33.8 | 81,75 | 74,75 | 75,63 | 51,95 |
| F2 | 5718 | 1327 | 2026 | 20 | [e49](outputs/v4a_v2_e0/F2/V4-A/epoch_49.pt) | 36.3 | 82,03 | 74,86 | 75,41 | 40,18 |
| F3 | 5675 | 1339 | 2057 | 20 | [e54](outputs/v4a_v2_e0/F3/V4-A/epoch_54.pt) | 36.0 | 83,76 | 72,37 | 72,94 | 30,00 |
| F4 | 5174 | 1243 | 2654 | 19 | [e52](outputs/v4a_v2_e0/F4/V4-A/epoch_52.pt) | 33.1 | 76,98 | 74,39 | 71,66 | 47,18 |

[Fold kilidi](outputs/v4a_v2_e0/folds/identity.json) SHA-256 `59db7afa10ba4b49021e7d5f5e8afa9f57c1be9f8ba7c91e037957b3893e2f68`. Bölme istatistikleri her F1–F4 dizininde stats.json içinde. Mevcut train_one kullanıldı. CUDA FP32 32×32, seed123, 4 × 60 epoch, 10.440 güncelleme, toplam 139,23 sn eğitim döngüsü ve hazırlık. Dört iç makro F1 seçimi kapatıldıktan sonra dış değerlendirme yapıldı. 20 test geçti.

## 3. Genelleme

| Metrik | Örnek ağırlıklı % | %95 gün bootstrap aralığı | Gün ağırlıklı % |
|---|---:|---:|---:|
| Doğruluk | 80,87 | 75,98–84,67 | 77,97 |
| Makro recall | 75,05 | 71,53–77,95 | 73,16 |
| Makro F1 | 74,83 | 69,68–78,87 | 74,39 |
| Minimum recall | 50,69 | 39,61–59,72 | 53,04 |

Gün ağırlıklı matris her günün toplamı bire normalize edilip toplanarak üretildi. Gün ağırlıklı doğruluk aralığı %74,13–81,52. Seed42 ile 10.000 tam gün yeniden örneklemesi, eksik sınıflı tekrar yok. Aralıklar mevcut tahminlere koşullu, yeniden eğitim varyansını kapsamıyor.

| Sınıf | N | OOF recall % | Gün | Sınıfın bulunduğu günlerde recall ort. ± s | F1–F4 recall % |
|---|---:|---:|---:|---:|---|
| bee | 848 | 80,42 | 52 | 76,67 ± 24,82 | 87,05 / 76,55 / 74,59 / 80,87 |
| beetle | 444 | 55,63 | 42 | 60,95 ± 34,03 | 56,60 / 40,18 / 59,18 / 65,63 |
| beetle_cocci | 641 | 86,58 | 20 | 67,60 ± 35,68 | 78,99 / 92,84 / 38,46 / 90,83 |
| bug | 363 | 50,69 | 22 | 40,56 ± 30,63 | 65,63 / 41,84 / 30,00 / 57,81 |
| fly | 1502 | 64,71 | 53 | 66,22 ± 29,86 | 71,76 / 72,50 / 77,69 / 47,18 |
| fly_sarco | 282 | 68,79 | 31 | 58,19 ± 35,06 | 51,95 / 66,67 / 86,36 / 66,67 |
| fly_small | 1383 | 85,32 | 54 | 84,43 ± 16,48 | 82,49 / 90,28 / 86,67 / 82,26 |
| hfly_episyr | 2222 | 96,85 | 56 | 96,31 ± 8,53 | 96,52 / 98,13 / 96,21 / 96,88 |
| hfly_eupeo | 1061 | 87,65 | 58 | 85,35 ± 22,67 | 82,78 / 93,94 / 89,08 / 89,41 |
| hfly_sphaero | 325 | 73,85 | 21 | 69,42 ± 30,17 | 73,68 / 75,68 / 85,48 / 66,37 |

En düşük doğruluk ve makro F1 F4’te, en düşük makro recall ve sınıf recall F3’te. En kötü gün 09.10.2022, yalnızca 0/1 doğru. 19.07.2023 günü 231/513 doğru (%45,03). 322 fly örneğinin 74’ü doğru, 181’i fly_sarco seçildi. Bu tek gün tüm fly → fly_sarco hatalarının 181/241’ini açıklıyor. Nedeni arka plan, görünüm veya etiket olabilir.

**Önerilen sonraki deney** bu günün ve karşılaştırılabilir diğer günlerin etiketleri kontrol edildikten sonra aynı fold ve bütçeyle gün dengeli eğitim örneklemesini sınamak. Sınıf başına toplam çekiliş sabit tutulup sınıf içindeki günler eşit olasılıkla seçilsin. Öncelikli ölçüler sınıf-gün recall ve gün dengeli doğruluk. Bu deney çalıştırılmadı.

[Kaynak ve dosya kayıtları](data_external/v4a_v2/provenance.json) · [Harici özetler](data_external/v4a_v2/identity.json) · [Seçimler](outputs/v4a_v2_e0/evaluation/choices.json) · [OOF tahminleri](outputs/v4a_v2_e0/evaluation/predictions.csv) · [Metrikler ve matrisler](outputs/v4a_v2_e0/evaluation/metrics.json) · [Değerlendirme kimliği](outputs/v4a_v2_e0/evaluation/identity.json)
