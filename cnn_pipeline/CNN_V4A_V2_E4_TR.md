# V2-E4 · 48×48 V4-B bilgi damıtma

**Dört hedef geçti, iki bug hedefi kaçtı.** E4, 9.071 geliştirme örneğinde 7.690 doğru ile E3’ten 240, E0’dan 354 fazla doğru üretti. E3’e kıyasla 660 hata düzeldi, 420 doğru kaybedildi. Bug sınıfında 188/363 → 149/363. Bağımsız kabul değerlendirmesi yapılmadı.

## Dış fold sonuçları (%)

| Ölçü | E0 | E2 | E3 | E4 | Hedef |
|---|---:|---:|---:|---:|---:|
| Doğruluk | 80,87 | 89,79 | 82,13 | 84,78 | 83 |
| Makro recall | 75,05 | 84,86 | 75,90 | 77,57 | 77 |
| Makro F1 | 74,83 | 85,52 | 76,33 | 78,29 | 77 |
| Minimum recall | 50,69 | 51,52 | 51,79 | 41,05 | 55 |
| Gün dengeli doğruluk | 77,97 | 87,45 | 79,09 | 82,31 | 80 |
| Bug günlük recall | 40,56 | 49,73 | 41,95 | 37,72 | 50 |
| En kötü fold doğruluğu | 76,98 | 86,97 | 78,37 | 80,85 | — |

### Eşleştirilmiş değişimler

Yüzde puan ve köşeli parantez içinde %95 aralık. Seed42 ile 79 çekim günü birlikte 10.000 kez yeniden örneklendi. Her tekrarda en kötü fold yeniden belirlendi. Aralıklar mevcut eğitilmiş modellere koşullu, seed belirsizliğini kapsamaz.

| Ölçü | E4 − E0 | E4 − E2 | E4 − E3 |
|---|---:|---:|---:|
| Doğruluk | 3,90 [1,62 … 6,63] | -5,02 [-7,22 … -3,10] | 2,65 [0,93 … 4,46] |
| Makro recall | 2,52 [0,91 … 4,83] | -7,28 [-9,53 … -5,38] | 1,67 [0,03 … 3,63] |
| Makro F1 | 3,45 [0,87 … 5,97] | -7,23 [-9,83 … -5,06] | 1,96 [-0,29 … 4,22] |
| Minimum recall | -9,64 [-16,20 … 0,94] | -10,47 [-23,70 … -5,05] | -10,74 [-21,23 … 3,34] |
| Gün dengeli doğruluk | 4,33 [1,58 … 7,28] | -5,14 [-9,87 … -1,10] | 3,22 [0,81 … 5,90] |
| Bug günlük recall | -2,84 [-14,82 … 11,08] | -12,01 [-27,30 … 4,26] | -4,24 [-18,47 … 10,58] |
| En kötü fold | 3,87 [-3,47 … 13,02] | -6,12 [-11,72 … -3,53] | 2,48 [-3,04 … 8,54] |

E3’e göre 53 gün daha iyi, 14 gün daha kötü, 12 gün eşit. 19 Temmuz 2023’te 276 → 346 doğru (513 örnek). O gün hariç +170 doğru, +1,99 puan. E3’e göre doğruluk ve gün dengeli doğruluk artışları destekleniyor. Makro recall farkının alt sınırı sıfıra çok yakın. Makro F1 ve bug farklarının aralıkları sıfırı kapsıyor.

## Sınıf recall

| Sınıf | N | E0 | E2 | E3 | E4 | Günlük ort. E3 → E4 |
|---|---:|---:|---:|---:|---:|---:|
| bee | 848 | 80,42 | 87,38 | 81,37 | 85,61 | 75,86 → 83,68 |
| beetle | 444 | 55,63 | 72,07 | 54,28 | 52,70 | 61,50 → 57,47 |
| beetle_cocci | 641 | 86,58 | 94,85 | 85,65 | 84,40 | 76,52 → 70,77 |
| bug | 363 | 50,69 | 51,52 | 51,79 | 41,05 | 41,95 → 37,72 |
| fly | 1502 | 64,71 | 85,15 | 70,64 | 78,43 | 73,66 → 77,93 |
| fly_sarco | 282 | 68,79 | 79,79 | 62,41 | 68,44 | 51,90 → 59,75 |
| fly_small | 1383 | 85,32 | 92,77 | 86,19 | 88,65 | 85,71 → 88,31 |
| hfly_episyr | 2222 | 96,85 | 98,87 | 96,76 | 97,93 | 96,77 → 98,03 |
| hfly_eupeo | 1061 | 87,65 | 95,10 | 88,41 | 93,31 | 86,61 → 92,22 |
| hfly_sphaero | 325 | 73,85 | 91,08 | 81,54 | 85,23 | 76,46 → 81,49 |

### Fold sonuçları

Her hücre E0 / E2 / E3 / E4 sırasıyla. Bağlantılar E4 iç doğrulama makro F1 seçimini gösterir.

| Fold | Epoch | Doğruluk | Makro recall | Makro F1 | Min. recall | Bug recall |
|---|---:|---|---|---|---|---|
| F1 | [56](outputs/v4a_v2_e4/F1/V4-B/epoch_56.pt) | 81,75 / 90,19 / 83,29 / 85,86 | 74,75 / 85,77 / 74,65 / 76,43 | 75,63 / 86,66 / 76,36 / 78,56 | 51,95 / 65,09 / 40,26 / 43,40 | 65,63 / 76,56 / 57,81 / 48,44 |
| F2 | [58](outputs/v4a_v2_e4/F2/V4-B/epoch_58.pt) | 82,03 / 86,97 / 81,84 / 80,85 | 74,86 / 81,72 / 75,51 / 74,35 | 75,41 / 81,43 / 75,96 / 73,97 | 40,18 / 29,08 / 39,29 / 25,53 | 41,84 / 29,08 / 51,77 / 25,53 |
| F3 | [49](outputs/v4a_v2_e4/F3/V4-B/epoch_49.pt) | 83,76 / 91,93 / 85,95 / 89,26 | 72,37 / 83,88 / 75,69 / 80,33 | 72,94 / 85,16 / 77,14 / 82,35 | 30,00 / 36,67 / 36,67 / 40,00 | 30,00 / 36,67 / 36,67 / 40,00 |
| F4 | [54](outputs/v4a_v2_e4/F4/V4-B/epoch_54.pt) | 76,98 / 89,94 / 78,37 / 83,35 | 74,39 / 86,45 / 75,58 / 79,60 | 71,66 / 86,28 / 72,49 / 77,02 | 47,18 / 67,19 / 52,34 / 54,69 | 57,81 / 67,19 / 52,34 / 54,69 |

## Öğretmen kazanımının aktarımı

Pay = (öğrenci − E0) / (E2 − E0). Doğrulukta 809 ek doğru üzerinden E3 114, E4 354 ek doğru sağladı. E0 32×32 olduğundan pay, çözünürlük ve FC boyutu değişimini de içeriyor. Eşlenmiş damıtmasız 48×48 koşusu olmadan katkıları ayırmak mümkün değil.

| Ölçü | E3 payı % | E4 payı % |
|---|---:|---:|
| Doğruluk | 14,09 | 43,76 |
| Makro recall | 8,69 | 25,74 |
| Makro F1 | 14,00 | 32,33 |
| Minimum recall | 133,33 | -1166,67 |
| Gün dengeli doğruluk | 11,77 | 45,76 |
| Bug günlük recall | 15,17 | -31,02 |

Minimum recall paydası yalnızca üç ek bug doğrusu. Bu nedenle uç negatif oran kararsızdır. Mutlak düşüş E0’a göre 9,64 puandır. E0 yanlış ve E2 doğru olan 1.187 örneğin 641’ini E4 düzeltti (E3 437). E0 doğru ve E2 yanlış olan 378 örneğin 60’ında öğretmenle aynı yanlışı yaptı (E3 49). Örtüşme nedensel aktarım kanıtı değildir. Fly → fly_sarco hataları E0/E2/E3/E4 sırasıyla 241/52/135/83.

## Protokol ve maliyet

Kilitli E0 bölmeleri, E2 ağırlık kimlikleri ve E3’ün eğitim logit önbellekleri doğrulandı. Dış örneklerin özetleri, yolları, günleri, fold ve etiketleri birebir eşleşti. Temiz öğretmen hedefleri artırılmış 48×48 öğrenci görüntülerini denetledi. Fold başına yalnızca eğitimden RGB istatistikleri yeniden hesaplandı. Seed123, CUDA FP32, AdamW, batch 128, T=3, α=0,3 ve KL(öğretmen ∥ öğrenci). Her epoch LR, örnek sırası ve artırma çekilişleri E0 ve E3 ile eşleşti.

4 × 60 epoch, 10.440 adım. Fold süreleri 71,53 / 76,70 / 76,86 / 70,52 sn, toplam 295,61 sn. Önbellek yüklemesi ayrıca 0,55 sn. E3 öğrenci eğitiminin yaklaşık 2,16 katı. FC1 864→64, 260.394 eğitilebilir parametre, 66.079.360 MAC/görüntü. 47 test geçti.

## Donanım hesabı

Stage 2 accel_top.sv 56–69 ve 530–545 ile netprog.py 92–145 esas alındı. Satırlar ham giriş genişliği × fiziksel kanal, aktivasyon sözcükleri pooling sonrası. Öneri 8/16/16/24/32/40 ve FC 360→64→10.

| Kaynak | Eğitilmiş E4 | Kuramsal öneri | Sınır |
|---|---:|---:|---:|
| Bayt/banka | 32.492 | 6.203 | 8.192 |
| Aktivasyon sözcüğü | 9.216 | 2.304 | 4.608 |
| K | 864 | 360 | 1.024 |
| Fiziksel giriş | 864 | 360 | 511 |
| Satır baytı | 1.536 | 384 | 512 |
| Çıkış tile | 12 | 8 | 16 |

Öneri 49.450 katlanmış parametre, 7.903.360 MAC ve 49.240 ağırlık + 384 dolgu = 49.624 bayt. 3×3 stride 1 pad 1, 2×2 pooling, sekizli kanallar desteklenen geometriye uyuyor. FC1 için 3×3×40 CHW → HWC sıralaması, FC2 son tile için iki geçerli lane gerekir. Sekiz katman, 27 START ve 7 swap öngörülüyor. Mevcut Stage 2 kimliği yedi katmanlı Refine’a özgüdür. Gerçek ağırlıklar, sıkıştırılmış performans, integer aritmetik ve RTL doğrulanmadı. E4 sıkıştırılmadı.

[Koşucu](train_v2_e4.py) · [Değerlendirme](evaluate_v2_e4.py) · [Testler](tests/test_v2_e4.py) · [Seçimler](outputs/v4a_v2_e4/evaluation/choices.json) · [OOF](outputs/v4a_v2_e4/evaluation/predictions.csv) · [Metrikler ve matrisler](outputs/v4a_v2_e4/evaluation/metrics.json) · [Karşılaştırmalar](outputs/v4a_v2_e4/evaluation/comparisons.json) · [Geometri](outputs/v4a_v2_e4/evaluation/geometry.json) · [Hash kayıtları](outputs/v4a_v2_e4/evaluation/identity.json)
