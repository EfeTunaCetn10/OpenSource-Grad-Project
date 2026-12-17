# V2-E3 · Temiz öğretmen hedefleriyle bilgi damıtma

**Kısmi aktarım, altı geliştirme hedefi de kaçtı.** E3 doğruluk ve makro F1 açısından E0’ı geçti. Makro recall, gün dengeli doğruluk ve bug için fark belirsiz. E0 referansını koruyun. Bu sonuçlarla sıkıştırmaya geçiş önermiyorum.

## Dış fold sonuçları

9.071 geliştirme görüntüsü için yol, SHA-256, gün, etiket ve fold eşleşti. Sütunlar yüzde, farklar yüzde puan. Köşeli parantezlerde aynı 79 günü eşleştirerek 10.000 kez örnekleyen %95 bootstrap aralıkları var. Bunlar sabit tahminlere koşullu. Bağımsız kabul ölçümü yapılmadı.

| Metrik | E0 | E2 | E3 | E3 − E0 | E3 − E2 | Hedef |
|---|---:|---:|---:|---:|---:|---:|
| Doğruluk | 80,87 | 89,79 | 82,13 | 1,26 [0,19 … 2,48] | -7,66 [-11,15 … -5,36] | 83 |
| Makro recall | 75,05 | 84,86 | 75,90 | 0,85 [-0,13 … 2,15] | -8,96 [-11,76 … -6,53] | 77 |
| Makro F1 | 74,83 | 85,52 | 76,33 | 1,50 [0,34 … 2,62] | -9,19 [-13,10 … -5,78] | 77 |
| Minimum recall | 50,69 | 51,52 | 51,79 | 1,10 [-7,24 … 7,89] | 0,28 [-20,35 … 14,38] | 55 |
| Gün dengeli doğruluk | 77,97 | 87,45 | 79,09 | 1,11 [-1,21 … 3,23] | -8,36 [-12,99 … -4,40] | 80 |
| Bug günlük recall | 40,56 | 49,73 | 41,95 | 1,39 [-14,32 … 16,90] | -7,78 [-28,56 … 13,56] | 50 |

### Sınıf recall

| Sınıf | N | E0 | E2 | E3 | Günlük ortalama E0 / E2 / E3 |
|---|---:|---:|---:|---:|---|
| bee | 848 | 80,42 | 87,38 | 81,37 | 76,67 / 83,34 / 75,86 |
| beetle | 444 | 55,63 | 72,07 | 54,28 | 60,95 / 76,45 / 61,50 |
| beetle_cocci | 641 | 86,58 | 94,85 | 85,65 | 67,60 / 87,73 / 76,52 |
| bug | 363 | 50,69 | 51,52 | 51,79 | 40,56 / 49,73 / 41,95 |
| fly | 1502 | 64,71 | 85,15 | 70,64 | 66,22 / 80,17 / 73,66 |
| fly_sarco | 282 | 68,79 | 79,79 | 62,41 | 58,19 / 75,84 / 51,90 |
| fly_small | 1383 | 85,32 | 92,77 | 86,19 | 84,43 / 93,01 / 85,71 |
| hfly_episyr | 2222 | 96,85 | 98,87 | 96,76 | 96,31 / 98,78 / 96,77 |
| hfly_eupeo | 1061 | 87,65 | 95,10 | 88,41 | 85,35 / 93,77 / 86,61 |
| hfly_sphaero | 325 | 73,85 | 91,08 | 81,54 | 69,42 / 85,95 / 76,46 |

### Fold sonuçları

Her hücre E0 / E2 / E3 sırasıyla. Seçimler E3 iç doğrulama makro F1 maksimumudur.

| Fold | Seçim | Doğruluk | Makro recall | Makro F1 | Min. recall |
|---|---:|---|---|---|---|
| F1 | [46](outputs/v4a_v2_e3/F1/V4-A/epoch_46.pt) | 81,75 / 90,19 / 83,29 | 74,75 / 85,77 / 74,65 | 75,63 / 86,66 / 76,36 | 51,95 / 65,09 / 40,26 |
| F2 | [56](outputs/v4a_v2_e3/F2/V4-A/epoch_56.pt) | 82,03 / 86,97 / 81,84 | 74,86 / 81,72 / 75,51 | 75,41 / 81,43 / 75,96 | 40,18 / 29,08 / 39,29 |
| F3 | [60](outputs/v4a_v2_e3/F3/V4-A/epoch_60.pt) | 83,76 / 91,93 / 85,95 | 72,37 / 83,88 / 75,69 | 72,94 / 85,16 / 77,14 | 30,00 / 36,67 / 36,67 |
| F4 | [41](outputs/v4a_v2_e3/F4/V4-A/epoch_41.pt) | 76,98 / 89,94 / 78,37 | 74,39 / 86,45 / 75,58 | 71,66 / 86,28 / 72,49 | 47,18 / 67,19 / 52,34 |

En kötü fold doğruluğu E3 − E0 farkı +1,39 puan [−1,14 … 4,67]. E0’a göre 37 günde iyileşme, 25 gerileme, 17 eşitlik. 19 Temmuz 2023’te 513 örnekte doğru sayısı 231 / 449 / 276. Bu gün net +114 kazanımın 45’ini sağladı. Kalan günlerde +69 doğru, +0,81 puan. Öğretmenle karşılaştırmada E3 yalnızca 7 günde daha yüksek doğruluk elde etti.

## Kazanç ve hata aktarımı

- Doğru sayıları 7.336 / 8.145 / 7.450. E3, E0’ın 543 hatasını düzeltti, 429 doğrusunu kaybetti. Öğretmenin E0’a göre net 809 ek doğrusunun %14,09’u kadar net kazanım var.
- E0 yanlış ve öğretmen doğru olan 1.187 örneğin 437’sini öğrenci düzeltti. İkisinin de doğru olduğu 6.958 örnekte E3 347 hata yaptı.
- E0 doğru ve öğretmen yanlış olan 378 örnekte öğrenci 296 doğru, 49 öğretmenle aynı yanlış, 33 farklı yanlış verdi. İkisinin de yanıldığı 548 örneğin 233’ünde E3 öğretmenin yanlışını tekrarladı. Bu örtüşme tek başına nedensel aktarımı kanıtlamaz. Dış fold öğretmen çıktıları yalnızca karşılaştırmada kullanıldı.
- Fly → fly_sarco hataları 241 / 52 / 135, ters yöndeki sınıfın recall değeri E0’a göre 6,38 puan düştü. Bug → beetle hataları 24 / 70 / 34. Bug’da E0 doğru ve öğretmen yanlış olan 58 örneğin 10’unda öğrenci öğretmenin yanlışını tekrarladı.

## Yöntem ve maliyet

Öğretmen her fold için kendi seçilmiş E2 checkpoint’i, eval modunda ve gradyans kapalı. Yalnızca eğitim manifestindeki özgün RGB görüntüler doğrudan 128×128 bikübik boyutlandırılıp ImageNet normalizasyonuyla FP32 logitlere çevrildi. **Temiz öğretmen hedefleri, aynı örneğin artırılmış 32×32 öğrenci görünümünü denetledi.** Öğrenciden büyütme yok. Dört ayrı önbellekte 5.390 / 5.718 / 5.675 / 5.174 satır var. Eğitim-gün ayrımı, sınıf sırası, hash ve sıra kontrol edildi.

V4-A sıfırdan, seed123, CUDA FP32, batch 128, E0 AdamW ve kosinüs çizelgesi. 0,7 CE + 0,3 × 3² × KL(öğretmen ∥ öğrenci), iki dağılım da T=3. Her epoch sıra, artırma çekilişleri ve LR E0 ile eşleşti. 240 epoch, 10.440 güncelleme. Öğrenci koşuları 136,74 sn ve önbellekler 35,11 sn, toplam 171,85 sn. Önceki öğretmen eğitimi ve dış değerlendirme süre dışında. 41 test geçti.

[Öğrenci kodu](train_v2_e3.py) · [Değerlendirme](evaluate_v2_e3.py) · [Testler](tests/test_v2_e3.py) · [Seçimler](outputs/v4a_v2_e3/evaluation/choices.json) · [OOF tahminleri](outputs/v4a_v2_e3/evaluation/predictions.csv) · [Metrikler](outputs/v4a_v2_e3/evaluation/metrics.json) · [E3−E0](outputs/v4a_v2_e3/comparison/E3_minus_E0.json) · [E3−E2](outputs/v4a_v2_e3/comparison/E3_minus_E2.json) · [Hata örtüşmesi](outputs/v4a_v2_e3/comparison/inheritance.json) · [Hash kayıtları](outputs/v4a_v2_e3/comparison/identity.json).

[E2 karşılaştırmasının açıklamalı kopyasında](outputs/v4a_v2_e3/comparison/E2_minus_E0.json) eski `e1` anahtarı `E2` olarak adlandırıldı. Özgün dosya korundu. Her F1–F4 dizininde teacher_train.pt ilgili fold’un önbelleğidir.
