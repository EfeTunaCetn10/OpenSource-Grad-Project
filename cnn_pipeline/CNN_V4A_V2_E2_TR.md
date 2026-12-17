# V2-E2 · EfficientNet-B0 öğretmen değerlendirmesi

**Öneri — Kontrollü bilgi damıtma deneyine değer.** Öğretmen 79 günün 62’sinde daha iyi, 6’sında daha kötü, 11’inde eşit. Toplam doğru sayısı 7.336’dan 8.145’e çıktı. 1.187 hata düzeldi, 378 doğru kaybedildi. Geliştirme hedeflerinin dördü geçti. İki bug hedefi kaçırıldı. Bunlar bağımsız kabul sonuçları değildir.

## Eşleştirilmiş dış fold sonuçları

9.071 yol, SHA-256, gün, sınıf ve fold kimliği eşleşti. Değerler yüzde, farklar yüzde puan. 10.000 eşleştirilmiş bootstrap tekrarında seed42 ile 79 tam gün yeniden örneklendi. Aralıklar sabit tahminlere koşullu. En kötü fold her tekrarda yeniden belirlendi.

| Ölçü | E0 | E2 | Fark | %95 fark aralığı | Hedef |
|---|---:|---:|---:|---:|---:|
| Doğruluk | 80,87 | 89,79 | +8,92 | 6,04 … 13,40 | 85 |
| Makro recall | 75,05 | 84,86 | +9,81 | 7,29 … 13,04 | 80 |
| Makro F1 | 74,83 | 85,52 | +10,69 | 6,89 … 14,86 | 80 |
| Minimum recall | 50,69 | 51,52 | +0,83 | -8,95 … 18,41 | 60 |
| Gün dengeli doğruluk | 77,97 | 87,45 | +9,47 | 5,81 … 13,47 | 82 |
| Bug günlük recall | 40,56 | 49,73 | +9,17 | -4,18 … 23,63 | 55 |
| En kötü fold doğruluğu | 76,98 | 86,97 | +9,99 | 3,78 … 24,11 | — |

19 Temmuz 2023’te 513 görüntüden doğru sayısı 231 → 449. O günü dışarıda bırakan betimsel karşılaştırmada doğruluk %83,02 → %89,93. Toplam fly → fly_sarco hatası 241 → 52. Kazanç tek güne bağlı değil.

## Sınıf recall

| Sınıf | N | E0 | E2 | Fark | E2 günlük ort. |
|---|---:|---:|---:|---:|---:|
| bee | 848 | 80,42 | 87,38 | +6,96 | 83,34 |
| beetle | 444 | 55,63 | 72,07 | +16,44 | 76,45 |
| beetle_cocci | 641 | 86,58 | 94,85 | +8,27 | 87,73 |
| bug | 363 | 50,69 | 51,52 | +0,83 | 49,73 |
| fly | 1502 | 64,71 | 85,15 | +20,44 | 80,17 |
| fly_sarco | 282 | 68,79 | 79,79 | +10,99 | 75,84 |
| fly_small | 1383 | 85,32 | 92,77 | +7,45 | 93,01 |
| hfly_episyr | 2222 | 96,85 | 98,87 | +2,03 | 98,78 |
| hfly_eupeo | 1061 | 87,65 | 95,10 | +7,45 | 93,77 |
| hfly_sphaero | 325 | 73,85 | 91,08 | +17,23 | 85,95 |

Bug için yalnızca 3 net ek doğru var (184 → 187 / 363). Bug → beetle 24 → 70, bug → fly 76 → 23. 22 günün 6’sında bug recall sıfır, E0’da 5 gün. Günlük iyileşme aralığı sıfırı içeriyor. Damıtma değerlendirmesinde gerçek etiket kaybını koruyup bu karışmaları ayrıca izlemek gerekir.

## Koşular

| Fold | N | Seçim | E0 doğruluk | E2 doğruluk | E2 makro recall | E2 makro F1 | E2 min. R | sn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | 2334 | [e25](outputs/v4a_v2_e2/F1/epoch_25.pt) | 81,75 | 90,19 | 85,77 | 86,66 | 65,09 | 182.6 |
| F2 | 2026 | [e24](outputs/v4a_v2_e2/F2/epoch_24.pt) | 82,03 | 86,97 | 81,72 | 81,43 | 29,08 | 197.8 |
| F3 | 2057 | [e22](outputs/v4a_v2_e2/F3/epoch_22.pt) | 83,76 | 91,93 | 83,88 | 85,16 | 36,67 | 199.7 |
| F4 | 2654 | [e30](outputs/v4a_v2_e2/F4/epoch_30.pt) | 76,98 | 89,94 | 86,45 | 86,28 | 67,19 | 196.7 |

[Resmî ImageNet ağırlığı](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) SHA-256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`. RGB 128×128 bikübik, ImageNet ortalama ve standart sapması. V4-A artırması korundu. Model ve artırma seed123, tekrarsız karıştırma seed42. Standart CE, batch 64, AdamW ağırlık azalması 0,0001. İlk 5 epoch yalnızca başlık LR 0,001, omurga eval modunda. Son 25 epoch başlık 0,0003 ve omurga 0,00003 ile kosinüs düşüşü, son oran %10. İç makro F1 maksimumu tüm 30 epoch arasından seçildi. Dört seçim doğrulandıktan sonra dış değerlendirme yapıldı.

120 epoch, 10.350 adım, 776,8 sn, RTX 3050 Ti Laptop, tepe PyTorch tahsisi 1,31 GiB. CUDA BF16 karma hassasiyet, FP32 değerlendirme. 4.020.358 parametre. E0’daki 141,2 sn’ye göre yaklaşık 5,5 kat süre. Mimari, çözünürlük, ön eğitim ve eğitim reçetesi birlikte değişti. Fark tek etkene atfedilemez.

32 test geçti. [Eğitim](train_v2_e2.py) · [Değerlendirme](evaluate_v2_e2.py) · [Testler](tests/test_v2_e2.py) · [Seçimler](outputs/v4a_v2_e2/evaluation/choices.json) · [Metrikler ve matrisler](outputs/v4a_v2_e2/evaluation/metrics.json) · [OOF tahminleri](outputs/v4a_v2_e2/evaluation/predictions.csv) · [Kimlikler](outputs/v4a_v2_e2/evaluation/identity.json) · [Eşleştirilmiş sonuçlar](outputs/v4a_v2_e2/evaluation/paired.json). Son dosyada ortak karşılaştırma işlevinin ikinci model alanı `e1` adını taşıyor ve bu deneyde E2 değerlerini içeriyor. E1 modeli kullanılmadı.
