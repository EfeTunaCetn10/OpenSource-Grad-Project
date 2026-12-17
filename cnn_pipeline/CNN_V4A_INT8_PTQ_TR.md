# Budanmış V4-A · INT8 PTQ v1

**Karar — Kabul.** 1.774 doğrulama örneğinde INT8, 1.479 doğru tahminle CPU FP32'nin iki doğru gerisinde. Dört performans eşiği ve yazılımla kontrol edilen donanım sınırları karşılandı. RTL eşdeğerliği henüz ölçülmedi.

## 1. Doğrulama sonuçları (%)

| Model | Accuracy | Makro recall | Makro precision | Makro F1 | En düşük recall |
|---|---:|---:|---:|---:|---:|
| Kayıtlı CUDA FP32 | 83,48 | 77,66 | 80,30 | 78,73 | 60,00 |
| CPU FP32 | 83,48 | 77,66 | 80,19 | 78,68 | 60,00 |
| Katlanmış CPU FP32 | 83,48 | 77,66 | 80,19 | 78,68 | 60,00 |
| Kanonik INT8 | 83,37 | 77,32 | 80,27 | 78,50 | 61,18 |

CPU FP32 ile INT8 tahmin uyumu 1.738/1.774 (%97,97). 17 doğru yanlış oldu, 15 yanlış düzeldi, 4 yanlış başka bir yanlışa dönüştü. FC2'de 21 maksimum logit eşitliğinde ilk indeks seçildi. Bunların 15'inde tahmin değişti, 3 doğru kaybedildi, 9 doğru kazanıldı.

## 2. Kimlik ve BatchNorm

[Kaynak](outputs/prune_v4a_20261217/stage3/epoch_23.pt) S3 e23, SHA-256 `15ba5ffa6cd2c12e857e00239190ae7d7f1a10a3b54968e91a0bf80f4a99fc37`. Ağırlıklar strict yüklendi. Ayrı kopyada altı BN katlandı ve Dropout kaldırıldı. Deterministik CPU'da dört iş parçacığıyla 20 karşılaştırma noktasında maksimum mutlak fark 1,526×10⁻⁵, logitlerde 1,144×10⁻⁵, argmax farkı sıfır. Kayıtlı CUDA ile tek ayrım sıfır tabanlı 1568. Gerçek hfly_eupeo için CUDA hfly_episyr, CPU hfly_sphaero dedi. İkisi de yanlış. PTQ farkları CPU'ya göredir.

## 3. Tek kalibrasyon politikası

Seed 42, sınıf başına 100 gerçek eğitim görüntüsü, çekim günleri arasında dönüşümlü seçim, toplam 1.000 benzersiz SHA-256 ve 65 gün. Dataset V2 üyeliği, etiketler ve günler doğrulandı. Doğrulamayla ortak gün yok. RGB 32×32 bilinear, /255, eğitim ortalaması (0.452556, 0.481344, 0.199169) ve standart sapması (0.227344, 0.207938, 0.205628). Artırma yok. Ölçekler yalnızca eğitimden.

Simetrik sıfır noktası 0, absmax/127, ağırlıkta çıkış kanalı başına, aktivasyonda tensör başına. Giriş ve ağırlık aralığı [−127,127]. Bias ölçeği sₓ·s𝓌, INT32 toplam, signed64 çarpım ve yarım ekleyip aritmetik sağa kaydırma. Eşit uzaklıkta +∞ yönü. İlk yedi çıktıda ReLU [0,127], FC2 [−128,127].

## 4. Sınıflar ve karışıklık matrisleri

P/R/F1 yüzde, ΔR yüzde puan. CPU ve katlanmış FP32 aynı.

| ID | Sınıf | N | FP32 P/R/F1 | INT8 P/R/F1 | ΔR |
|---|---|---:|---|---|---:|
| 0 | bee | 188 | 84,08 / 70,21 / 76,52 | 83,54 / 70,21 / 76,30 | 0,00 |
| 1 | beetle | 85 | 67,11 / 60,00 / 63,35 | 64,20 / 61,18 / 62,65 | 1,18 |
| 2 | beetle_cocci | 120 | 91,67 / 82,50 / 86,84 | 92,52 / 82,50 / 87,22 | 0,00 |
| 3 | bug | 49 | 68,00 / 69,39 / 68,69 | 66,04 / 71,43 / 68,63 | 2,04 |
| 4 | fly | 277 | 78,29 / 79,42 / 78,85 | 77,86 / 78,70 / 78,28 | -0,72 |
| 5 | fly_sarco | 61 | 74,55 / 67,21 / 70,69 | 75,47 / 65,57 / 70,18 | -1,64 |
| 6 | fly_small | 229 | 68,64 / 86,03 / 76,36 | 68,90 / 85,15 / 76,17 | -0,87 |
| 7 | hfly_episyr | 451 | 93,99 / 97,12 / 95,53 | 93,43 / 97,78 / 95,56 | 0,67 |
| 8 | hfly_eupeo | 246 | 94,35 / 88,21 / 91,18 | 94,78 / 88,62 / 91,60 | 0,41 |
| 9 | hfly_sphaero | 68 | 81,25 / 76,47 / 78,79 | 85,96 / 72,06 / 78,40 | -4,41 |

En büyük kayıp hfly_sphaero (52 → 49 doğru). INT8'de 15 örnek hfly_episyr oldu. fly_sarco hatalarının 21'i de fly yönünde. En düşük recall hâlâ beetle sınıfında. bee doğru sayısı değişmedi.

Satırlar gerçek, sütunlar tahmin, iki eksen de yukarıdaki 0–9 sırasındadır.

**CPU FP32 ve katlanmış FP32**
```
0 | 132   4   0   0  16   0  31   3   2   0
1 |   1  51   1   3   4   0  25   0   0   0
2 |   2   5  99   8   0   0   1   1   3   1
3 |   1   5   5  34   2   0   1   1   0   0
4 |   8   4   0   0 220  14  29   0   2   0
5 |   0   0   0   0  20  41   0   0   0   0
6 |   6   6   2   0  14   0 197   3   1   0
7 |   3   0   0   0   1   0   0 438   4   5
8 |   4   1   0   5   4   0   1   8 217   6
9 |   0   0   1   0   0   0   2  12   1  52
```

**INT8**
```
0 | 132   7   0   0  16   0  30   1   2   0
1 |   2  52   1   3   3   0  24   0   0   0
2 |   2   5  99   9   0   0   1   1   2   1
3 |   1   5   4  35   2   0   1   1   0   0
4 |   9   5   0   1 218  13  29   0   2   0
5 |   0   0   0   0  21  40   0   0   0   0
6 |   6   6   2   0  15   0 195   3   1   1
7 |   2   0   0   0   1   0   0 441   4   3
8 |   4   1   0   5   4   0   1  10 218   3
9 |   0   0   1   0   0   0   2  15   1  49
```

## 5. Katman hataları ve doyum

Ağırlık ve çıkış MAE değerleri gerçek ölçekte. Çıkış hatası katlanmış FP32'ye göre kümülatif, varsa pooling öncesinde ölçüldü. Üst ve alt sayıları yalnızca sınırı aşan değerlerdir. ReLU sütunu negatiften sıfırlananları ayrı gösterir.

| Katman | Ağırlık MAE | Çıkış MAE | Göreli L2 % | Üst | Alt | ReLU | En büyük toplam sınırı |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 0,001495 | 0,01401 | 3,22 | 0 | 0 | 12651503 | 444392 |
| C2 | 0,000545 | 0,01564 | 4,66 | 2 | 0 | 21501653 | 2374155 |
| C3 | 0,000390 | 0,01571 | 4,52 | 0 | 0 | 7780188 | 3566716 |
| C4 | 0,000390 | 0,01803 | 5,47 | 0 | 0 | 7482803 | 4731823 |
| C5 | 0,000371 | 0,01731 | 5,34 | 7 | 0 | 2550703 | 4730987 |
| C6 | 0,000384 | 0,02148 | 4,75 | 6 | 0 | 616655 | 5911696 |
| FC1 | 0,000269 | 0,03424 | 3,15 | 6 | 0 | 61025 | 2622626 |
| FC2 | 0,000741 | 0,14310 | 2,82 | 0 | 4 | 0 | 1048947 |

Girişte ve ağırlıklarda kırpma yok. 23 adet +127 çıktının 21'i üst kırpma. FC2'de 17.740 logitten 4'ü alt sınırı aştı. En kötü K·128² + |bias| sınırı 5.911.696, INT32 üst sınırı 2.147.483.647. Bias −14.859…27.772, M0 65.728…131.050, n 24…28. Signed64 ara işlem güvenli.

## 6. Donanım uygunluğu

| Katman | INT8 şekli | Banka başlangıcı | K | Fiziksel giriş | Satır B | Aktivasyon word |
|---|---|---:|---:|---:|---:|---:|
| C1 | 16×3×3×3 | 0 | 27 | 3 | 96 | 2048 |
| C2 | 24×16×3×3 | 54 | 144 | 16 | 512 | 768 |
| C3 | 32×24×3×3 | 486 | 216 | 24 | 384 | 1024 |
| C4 | 32×32×3×3 | 1350 | 288 | 32 | 512 | 256 |
| C5 | 40×32×3×3 | 2502 | 288 | 32 | 256 | 80 |
| C6 | 40×40×3×3 | 3942 | 360 | 40 | 160 | 20 |
| FC1 | 64×160 | 5742 | 160 | 160 | 160 | 8 |
| FC2 | 10×64 | 7022 | 64 | 64 | 64 | 2 |

57.074 katlanmış parametre, 9.088.640 MAC/görüntü. 56.816 ağırlık + 384 dolgu = 57.200 bayt, 8 bankada 7.150/8.192 bayt. Aktivasyon 2.048/4.608 word, K 360/1.024, fiziksel giriş 160/511. Stage 2 `fpga/model/netprog.py` ile bellekte tüm ağırlık baytları ve 33 tile için yapılandırma alanları kontrol edildi. Konvolüsyonlar 8'e hizalı. FC1 CHW → HWC dönüşümünde kaynak indeks 4·(k mod 40) + ⌊k/40⌋. FC2 son tile 2 geçerli kanal, 6 dolgu kanalında ağırlık ve bias sıfır, M0=65536, n=1, ReLU kapalı.

C2 32×16 ve C4 16×32 tam 512/512 bayt. Stage 2 `fpga/rtl/accel_top.sv` 119, 233, 544 ve `window_gen.sv` 189–271 sınır eşitliğine izin veriyor. `line_buffer.sv` 36–124 uzunluğu 10 bitle tutuyor, son bayt 511. Hiç pay yok. Bu statik kontrol ve paketleme testi fiziksel zamanlamayı veya RTL çalışmasını doğrulamaz.

## 7. Kabul

Accuracy %83,37 ≥ 82, makro recall %77,32 ≥ 75, makro F1 %78,50 ≥ 76, minimum recall %61,18 ≥ 55 ve ≥ 40. Kontrol edilen operatörler, aritmetik, bellek ve kodlama uygun.

## 8. Testler

174 test geçti. Yeni dört test erişim ve hash korumalarını, 512/513 sınırını, signed yuvarlama ve doyumu, katlama ve paketlemeyi kapsıyor. Mevcut V4, budama, requant ve quantization testleri dahil. Kaydedilen altı dosyanın özetleri kontrol edildi. Ağırlıklar yeniden yüklenip paketlendi. Üç CPU çıktısının matrisleri ve beş özet metriği logitlerden ayrıca doğrulandı.

## 9. Yeni dosyalar

[PTQ kodu](ptq_v4a.py) · [Testler](tests/test_ptq_v4a.py) · [Rapor](CNN_V4A_INT8_PTQ_TR.md)

[outputs/v4a_ptq_v1](outputs/v4a_ptq_v1/) altında [weights_int8.pt](outputs/v4a_ptq_v1/weights_int8.pt) · [qparams.json](outputs/v4a_ptq_v1/qparams.json) · [identity.json](outputs/v4a_ptq_v1/identity.json) · [calibration.json](outputs/v4a_ptq_v1/calibration.json) · [statistics.json](outputs/v4a_ptq_v1/statistics.json) · [validation.json](outputs/v4a_ptq_v1/validation.json) · [validation_logits.pt](outputs/v4a_ptq_v1/validation_logits.pt). Ağırlıklar kanonik sırada, donanım programı üretilmedi. Kilitli test ve tarihsel test tahminleri okunmadı. Önceki çıktılar, frozen model ve Stage 2 değiştirilmedi.

## 10. Sonraki adım

S3 e23 ve PTQ v1'i bağımsız doğrulama için koruyun. Ayrı onayla önce bağımsız seed doğrulaması, ardından golden ve RTL karşılaştırması yapın. Özellikle iki 512 baytlık satırı, FC1 sırasını ve FC2 eşitliklerini sınayın. Bu aşamada ek eğitim, QAT veya kalibrasyon taraması gerektiren bir eşik ihlali görülmedi.
