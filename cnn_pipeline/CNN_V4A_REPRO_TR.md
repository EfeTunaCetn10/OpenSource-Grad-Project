# V4-A · Üç seed ile tekrarlanabilirlik

**1/3 INT8 model tüm eşikleri geçti.** Seed123 S3 e23 + PTQ v1 birincil aday olarak kaldı. Aynı 1.774 doğrulama görüntüsü ve aynı kalibrasyon kullanıldı. Bu sonuçlar model seed’ine duyarlılığı gösterir. Bağımsız veri üzerinde genelleme ölçülmedi.

**Kısmi tekrarlanabilirlik.** Doğruluk, makro recall ve makro F1 üç koşuda da hedefi geçti. Beetle için 85 örnekte en az 47 doğru gerekiyor. Seed123, 42 ve 456 sırasıyla 52, 45 ve 46 doğru verdi. Seed42 PTQ sırasında 47’den 45’e geriledi. Seed456 ise 44’ten 46’ya yükseldi. İki başarısızlığın ortak nedeni olarak PTQ gösterilemez.

## Doğrulama (%)

| Model | Seed | Accuracy | Makro recall | Makro F1 | Min. recall |
|---|---|---:|---:|---:|---:|
| V4-A CUDA | 123 | 85,34 | 78,86 | 80,00 | 49,41 |
| V4-A CUDA | 42 | 83,15 | 76,50 | 77,75 | 43,53 |
| V4-A CUDA | 456 | 84,72 | 79,09 | 80,31 | 54,12 |
| V4-A CUDA | Ort. ± s | 84,40 ± 1,13 | 78,15 ± 1,43 | 79,35 ± 1,40 | 49,02 ± 5,30 |
| S3 CUDA | 123 | 83,48 | 77,66 | 78,73 | 60,00 |
| S3 CUDA | 42 | 83,77 | 77,58 | 78,69 | 55,29 |
| S3 CUDA | 456 | 83,82 | 78,80 | 79,56 | 51,76 |
| S3 CUDA | Ort. ± s | 83,69 ± 0,18 | 78,01 ± 0,68 | 78,99 ± 0,49 | 55,69 ± 4,13 |
| S3 CPU | 123 | 83,48 | 77,66 | 78,68 | 60,00 |
| S3 CPU | 42 | 83,77 | 77,58 | 78,69 | 55,29 |
| S3 CPU | 456 | 83,82 | 78,80 | 79,56 | 51,76 |
| S3 CPU | Ort. ± s | 83,69 ± 0,18 | 78,01 ± 0,68 | 78,98 ± 0,51 | 55,69 ± 4,13 |
| INT8 | 123 | 83,37 | 77,32 | 78,50 | 61,18 |
| INT8 | 42 | 83,99 | 77,68 | 78,68 | 52,94 |
| INT8 | 456 | 83,31 | 77,91 | 78,86 | 54,12 |
| INT8 | Ort. ± s | 83,56 ± 0,38 | 77,64 ± 0,30 | 78,68 ± 0,18 | 56,08 ± 4,45 |

s örnek standart sapmasıdır (n−1). INT8 eşikleri sütun sırasıyla %82, %75, %76 ve %55. Donanım koşulları üçünde de sağlandı.

### INT8 − S3 CPU (yüzde puan)

| Seed | Accuracy | Makro recall | Makro F1 | Min. recall | Kabul |
|---|---:|---:|---:|---:|---|
| 123 | -0,11 | -0,34 | -0,18 | 1,18 | Geçti |
| 42 | 0,23 | 0,11 | -0,01 | -2,35 | Kaldı · minimum recall |
| 456 | -0,51 | -0,89 | -0,70 | 2,35 | Kaldı · minimum recall |
| Ort. ± s | -0,13 ± 0,37 | -0,37 ± 0,50 | -0,30 ± 0,36 | 0,39 ± 2,45 | — |

S3 CUDA ile CPU arasında tahmini farklı olan örnek sayısı seed 123 için 1, 42 için 0, 456 için 1. BN katlaması CPU tahminlerini değiştirmedi.

## Sınıf recall (%)

Her hücrede sıra V4-A CUDA / S3 CPU / INT8.

| Sınıf | 123 | 42 | 456 | INT8 ort. ± s |
|---|---:|---:|---:|---:|
| bee | 78,72 / 70,21 / 70,21 | 73,94 / 75,00 / 78,19 | 78,19 / 79,26 / 78,19 | 75,53 ± 4,61 |
| beetle | 49,41 / 60,00 / 61,18 | 43,53 / 55,29 / 52,94 | 54,12 / 51,76 / 54,12 | 56,08 ± 4,45 |
| beetle_cocci | 84,17 / 82,50 / 82,50 | 76,67 / 72,50 / 70,83 | 80,00 / 73,33 / 74,17 | 75,83 ± 6,01 |
| bug | 73,47 / 69,39 / 71,43 | 81,63 / 75,51 / 77,55 | 77,55 / 79,59 / 73,47 | 74,15 ± 3,12 |
| fly | 80,51 / 79,42 / 78,70 | 84,12 / 85,20 / 85,92 | 85,92 / 82,31 / 80,51 | 81,71 ± 3,76 |
| fly_sarco | 67,21 / 67,21 / 65,57 | 63,93 / 65,57 / 65,57 | 59,02 / 65,57 / 63,93 | 65,03 ± 0,95 |
| fly_small | 89,96 / 86,03 / 85,15 | 86,03 / 85,59 / 84,28 | 87,34 / 85,15 / 86,03 | 85,15 ± 0,87 |
| hfly_episyr | 98,00 / 97,12 / 97,78 | 95,57 / 94,24 / 94,68 | 94,01 / 93,57 / 93,57 | 95,34 ± 2,18 |
| hfly_eupeo | 90,65 / 88,21 / 88,62 | 89,02 / 91,87 / 91,87 | 89,43 / 90,65 / 89,84 | 90,11 ± 1,64 |
| hfly_sphaero | 76,47 / 76,47 / 72,06 | 70,59 / 75,00 / 75,00 | 85,29 / 86,76 / 85,29 | 77,45 ± 6,95 |

## Seçim ve maliyet

| Seed | Seçilen epoch V4-A / S1 / S2 / S3 | Eğitim sn | Budama ve ince ayar sn | PTQ ve değerlendirme sn |
|---|---:|---:|---:|---:|
| 123 | 45 / 12 / 10✱ / 23 | 687,8 | 35,4 | Kayıt yok |
| 42 | 57 / 12✱ / 10✱ / 24 | 46,1 | 34,7 | 22,9 |
| 456 | 57 / 14 / 18 / 24 | 47,6 | 35,7 | 22,4 |

Budamada mutlak BN gamma sırasının iki katı ile giriş filtresi ve çıkış bağlantısı L2 norm sıraları toplandı. V4-A seçiminde maksimum makro F1 kullanıldı. S1–S3 önce eski dört FP32 eşiğini sağlayan, sonra en yüksek makro F1 alan, eşitlikte ilk epoch’u seçti. Yıldız ilgili aşamada eşikleri geçen epoch bulunmadığını gösterir. Son INT8 kabul kuralı ayrıca uygulandı.

Yeni bütçe 2 × (60 + 15 + 18 + 27) = 240 epoch, 13.920 optimizer adımı. Süreler kayıtlı duvar saatidir. Seed123 eğitim süresi belirgin biçimde daha uzun, nedenini kayıtlardan belirlemek mümkün değil. Aynı RTX 3050 Ti Laptop GPU, CUDA ve PyTorch 2.11.0+cu128. Dataset V2, 7.297 eğitim görüntüsü, 32×32, sınıf sırası ve normalizasyon doğrulandı. Model ve ince ayar seed’i değişti. Karıştırma 42, artırma 123 kaldı. 60 eğitim epoch’unun sıra ve artırma özetleri aynı. Seed42 kalibrasyonu 1.000 eğitim görüntüsü, seçim dosyası üçünde bayt düzeyinde aynı.

## Donanım ve bütünlük

Katlanmış parametre 229.290 → 57.074, MAC/görüntü 29.368.960 → 9.088.640. Her üç INT8 modelde 7.150/8.192 bayt/banka, 2.048/4.608 aktivasyon sözcüğü, K 360/1.024, fiziksel giriş 160/511, satır 512/512 bayt. INT32 sınırları, M0/n, FC1 sırası, FC2 dolgusu ve bellek içi paketleme geçti. RTL çalıştırılmadı.

174 regresyon testi geçti. Seçili checkpoint ve PTQ dosya özetleri doğrulandı. Metrikler ve matrisler kayıtlı logitlerle eşleşti. Kilitli test ve tarihsel test tahminleri kullanılmadı.

## Dosyalar

[Koşu kodu](outputs/v4a_repro_v1/code/confirm.py) ve aynı dizindeki üç uyarlanmış betik özgün kaynakları korur. Kimlik dosyalarında tam SHA-256 değerleri ve PTQ bileşenleri bulunur. Aşağıdaki bağlantılarda SHA-256 ilk 16 karakteri gösterilir.

| Seed | V4-A | S3 | INT8 ağırlık | Kimlik |
|---|---|---|---|---|
| 123 | [85c6854b69ac6446](outputs/v4_20261216/V4-A/epoch_45.pt) | [15ba5ffa6cd2c12e](outputs/prune_v4a_20261217/stage3/epoch_23.pt) | [17e02e7061ebbe5b](outputs/v4a_ptq_v1/weights_int8.pt) | [359169ce5a224027](outputs/v4a_ptq_v1/identity.json) |
| 42 | [8ad3b860223b8bf4](outputs/v4a_repro_v1/seed42/V4-A/epoch_57.pt) | [84025ae22a7921e3](outputs/v4a_repro_v1/seed42/prune/stage3/epoch_24.pt) | [2bc1339dd027218a](outputs/v4a_repro_v1/seed42/ptq_v1/weights_int8.pt) | [41f1f40ba0751b6d](outputs/v4a_repro_v1/seed42/ptq_v1/identity.json) |
| 456 | [4cdb914dcd10d788](outputs/v4a_repro_v1/seed456/V4-A/epoch_57.pt) | [736c411d9ae2493e](outputs/v4a_repro_v1/seed456/prune/stage3/epoch_24.pt) | [0b73a10a1e7c5c8c](outputs/v4a_repro_v1/seed456/ptq_v1/weights_int8.pt) | [0ae94c1cac83a7c0](outputs/v4a_repro_v1/seed456/ptq_v1/identity.json) |
