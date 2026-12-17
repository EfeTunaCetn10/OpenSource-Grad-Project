# CNN-V4-A · Nihai kilit ve test v1

**Kabul edilmedi.** Tek aday seed123 S3 e23 + PTQ v1 olarak kilitli kaldı. INT8 doğruluk %79,80 (1.296/1.624, gerekli 1.300), makro recall %67,25, en düşük recall %14,81. Önceden belirlenen %80, %72 ve %40 sınırlarının üçü de kaçırıldı. F1 için eşik yok. Yeni aday seçilmedi. Golden ve RTL entegrasyonuna geçiş önerilmiyor.

## Kimlik ve denetim

[Aday manifesti](v4a_seed123_v1.json) SHA-256 `80a1ab7af63597e1b7ae034160f1c2be871b3cf5165a36daf01a113f4edeaa7c`. Tam yollar ve özetler manifestte. Bağımsız sürüm, önceki Refine kimliği korunuyor.

| Dosya | SHA-256 |
|---|---|
| [V4-A e45](outputs/v4_20261216/V4-A/epoch_45.pt) | `85c6854b69ac64460a6b197830e82fc7f982e0b3f6fee7981d6f15259135144d` |
| [S3 e23](outputs/prune_v4a_20261217/stage3/epoch_23.pt) | `15ba5ffa6cd2c12e857e00239190ae7d7f1a10a3b54968e91a0bf80f4a99fc37` |
| [INT8](outputs/v4a_ptq_v1/weights_int8.pt) | `17e02e7061ebbe5b08cd111fd927b8fc68d0791a2c213b80890423eb5b3b342d` |
| [PTQ parametreleri](outputs/v4a_ptq_v1/qparams.json) | `aec21cba1a2b2290a8f0cdfdc00e82121762e7523df523082b6908687545826e` |
| [Test kaydı](outputs/v4a_locked_v1/final.json) | `e5c880761d1e9ba34b1c5b7e7ce5daecb8a02863b6d5380431290c5b6539c07c` |
| [integrity.json](outputs/v4a_locked_v1/integrity.json) | `35e83c929d035f4d13543cc78624b8125ca62d236e5f7f799ca4bcc3449c1b0e` |
| [predictions.csv](outputs/v4a_locked_v1/predictions.csv) | `7f13abc6ef724e41be91aa1a1695c48c365dd7091ee3bc89247dc35a561d6aa6` |
| [reservation.json](outputs/v4a_locked_v1/reservation.json) | `a2409995fec73d8fa224f479d3b80ed5ea788038f976482cabebcb04e835f2a4` |
| [metrics.json](outputs/v4a_locked_v1/metrics.json) | `7980f368e7e2e3221abb98a84bef6825f64a677dbdc9e62e0b0a038e70811788` |
| [Refine karşılaştırması](outputs/v4a_locked_v1/retrospective.json) | `209c139e342b2df721cf61f2fb529e40b13408e8370883d6d2fd866599d57657` |

326 regresyon testi geçti. Dört yeni test dosya değişimi ve sembolik bağlantı, üzerine yazma, eşit logit/boş tahmin sınıfı ve karar geçişlerini kapsıyor. Manifest oluşturulurken PyTorch sanal modüllerinin listelenmesi düzeltildi. Kilit öncesi 1.774 doğrulama örneğinde kayıtlı CPU FP32 ve INT8 logitleri birebir üretildi. Kilit test öncesi ve sonrası kontrol edildi.

Arşiv ve 10.695 dosyanın SHA-256 değerleri, etiket sırası, özgün split ve V2 üyeliği doğrulandı. Bölmeler arasında aynı dosya özeti, kaynak yolu, gün veya grup yok. 15 test günü ve 15 grup var. Gün, birey kimliğini garanti etmez. Testte yalnızca CPU S3 ve kayıtlı PTQ v1 kullanıldı. RGB 32×32 bilinear, eğitim normalizasyonu, ilk maksimum indeks. Yeniden kalibrasyon yok.

## Test ve geriye dönük karşılaştırma

Yüzdeler, farklar yüzde puan. Test eksi doğrulama farkında CPU referansı kullanıldı. En düşük recall doğrulamada beetle, testte bug sınıfına ait.

| Model | Doğruluk | Makro recall | Makro precision | Makro F1 | Min. recall |
|---|---:|---:|---:|---:|---:|
| V4-A FP32 | 80,23 | 67,08 | 75,02 | 69,80 | 14,81 |
| V4-A INT8 | 79,80 | 67,25 | 74,60 | 69,82 | 14,81 |
| FP32 test − doğrulama | -3,25 | -10,58 | -5,17 | -8,88 | -45,19 |
| INT8 test − doğrulama | -3,57 | -10,07 | -5,67 | -8,68 | -46,36 |
| Refine FP32 | 67,67 | 51,05 | 59,41 | 52,94 | 0,00 |
| Refine INT8 | 66,93 | 50,48 | 59,53 | 52,56 | 0,00 |
| V4-A − Refine FP32 | 12,56 | 16,03 | 15,62 | 16,86 | 14,81 |
| V4-A − Refine INT8 | 12,87 | 16,77 | 15,07 | 17,26 | 14,81 |

FP32 ve INT8 uyumu 1.590/1.624 (%97,91). 34 değişimde 15 doğru kaybedildi, 8 doğru kazanıldı, 11 yanlış başka bir yanlışa döndü. PTQ doğruluğu 0,43 puan düşürdü, makro recall'ı 0,17 puan artırdı. Her iki model de 27 bug örneğinin 4’ünü tanıdı. INT8 bunların 13’ünü fly olarak sınıflandırdı.

Refine tahminleri yalnızca sonuçlar kapatıldıktan sonra okundu. 1.624 yol, görüntü SHA-256, sınıf ve etiket kimliği birebir eşleşti. INT8 karşılaştırmasında 300 hata düzeldi, 91 doğru kaybedildi, net 209 ek doğru. Aynı testin geçmişte kullanılması bağımsız dış doğrulama iddiasını sınırlar.

## Sınıflar

P/R/F1 yüzde. Matrislerde satır gerçek, sütun tahmin. Her iki eksen 0–9 sırasındadır.

| ID | Sınıf | N | FP32 P/R/F1 | INT8 P/R/F1 |
|---|---|---:|---|---|
| 0 | bee | 213 | 83,76 / 77,46 / 80,49 | 83,25 / 77,00 / 80,00 |
| 1 | beetle | 76 | 63,08 / 53,95 / 58,16 | 59,15 / 55,26 / 57,14 |
| 2 | beetle_cocci | 135 | 96,75 / 88,15 / 92,25 | 96,77 / 88,89 / 92,66 |
| 3 | bug | 27 | 26,67 / 14,81 / 19,05 | 26,67 / 14,81 / 19,05 |
| 4 | fly | 215 | 66,82 / 69,30 / 68,04 | 66,37 / 68,84 / 67,58 |
| 5 | fly_sarco | 37 | 84,21 / 43,24 / 57,14 | 85,71 / 48,65 / 62,07 |
| 6 | fly_small | 279 | 72,76 / 84,23 / 78,07 | 73,27 / 83,51 / 78,06 |
| 7 | hfly_episyr | 296 | 81,59 / 97,30 / 88,75 | 80,90 / 97,30 / 88,34 |
| 8 | hfly_eupeo | 297 | 95,22 / 87,21 / 91,04 | 95,11 / 85,19 / 89,88 |
| 9 | hfly_sphaero | 49 | 79,41 / 55,10 / 65,06 | 78,79 / 53,06 / 63,41 |

**FP32**
```
0 | 165   8   0   0  11   0  20   5   4   0
1 |   8  41   3   2   9   0  12   1   0   0
2 |   2   4 119   4   0   0   0   1   4   1
3 |   1   1   0   4  13   0   5   2   1   0
4 |  11   1   0   0 149   3  47   3   1   0
5 |   0   4   0   3  12  16   1   0   1   0
6 |   4   5   0   1  28   0 235   5   0   1
7 |   4   0   0   1   0   0   1 288   1   1
8 |   2   1   1   0   1   0   2  27 259   4
9 |   0   0   0   0   0   0   0  21   1  27
```

**INT8**
```
0 | 164  12   0   0  10   0  18   4   5   0
1 |   8  42   3   2   8   0  13   0   0   0
2 |   1   5 120   4   1   0   0   1   3   0
3 |   1   1   0   4  13   0   5   2   1   0
4 |  13   1   0   0 148   3  46   2   2   0
5 |   0   4   0   3  12  18   0   0   0   0
6 |   4   5   0   1  30   0 233   5   0   1
7 |   4   0   0   1   0   0   1 288   1   1
8 |   2   1   1   0   1   0   2  32 253   5
9 |   0   0   0   0   0   0   0  22   1  26
```

## Çekim günleri

Günlere eşit ağırlıkla INT8 doğruluğu %71,26. Gün başına 5–362 örnek var. 17/27 bug görüntüsü 19 Mayıs 2023’te çekildi. Örnek sayısı ve sınıf bileşimi değiştiğinden farkların tamamı çekim koşullarına atfedilemez.

| Gün | N | FP32 doğruluk % | INT8 doğruluk % |
|---|---:|---:|---:|
| 20221006 | 36 | 52,78 | 52,78 |
| 20221012 | 73 | 93,15 | 93,15 |
| 20221017 | 55 | 49,09 | 49,09 |
| 20230519 | 273 | 80,22 | 79,85 |
| 20230606 | 362 | 82,04 | 81,49 |
| 20230616 | 9 | 55,56 | 44,44 |
| 20230617 | 5 | 40,00 | 60,00 |
| 20230620 | 5 | 40,00 | 40,00 |
| 20230624 | 90 | 68,89 | 67,78 |
| 20230627 | 176 | 77,84 | 76,14 |
| 20230703 | 196 | 89,29 | 90,31 |
| 20230706 | 91 | 74,73 | 72,53 |
| 20230711 | 122 | 88,52 | 87,70 |
| 20230716 | 83 | 90,36 | 90,36 |
| 20230724 | 48 | 81,25 | 83,33 |

## Tekrarlanabilirlik ve commit öncesi inceleme

Üç koşu aynı doğrulama bölmesini kullandı. Başlangıç ve ince ayar seed’leri değişti. Karıştırma 42, artırma 123 ve kalibrasyon 42 sabit kaldı. Tüm INT8 doğrulama eşiklerini yalnızca seed123 geçti. Seed42 ve 456 minimum recall değerleri %52,94 ve %54,12. Seed123/42/456 eğitim süreleri 687,8 / 46,1 / 47,6 sn. İlk epoch sonrası medyan epoch aralıkları 11,41 / 0,74 / 0,76 sn. Fark düzenli, kayıtlardan nedeni belirlenemiyor.

- **Taşınabilirlik engeli.** `.gitignore:4–5` veri ve çıktıları dışarıda bırakıyor. Dört koşu betiği SHA-256 eşitliğiyle [repro_v1/code](repro_v1/code/) altına alındı. Orijinal dizin düzeni için temiz çalışma alanında bunları `outputs/v4a_repro_v1/code/` konumuna geri koymak ve `cnn_pipeline` dizinini Python arama yoluna eklemek gerekiyor. `confirm.py:13` çıktıyı betiğin konumundan türetiyor. Arşiv kopyasını yerinde çalıştırmayın.
- **Dağıtım bağımlılığı.** Sabit kullanıcı ana dizini bulunmadı. `ptq_v4a.py:27` belirli kardeş Stage 2 dizinini bekliyor. Salt okunur bağımlılık sürümü `a0d76bfddb854877d9c4f4a94ee64dde47fed7d4`. Git tek başına eksiksiz yeniden üretim sağlamıyor. Manifestin işaret ettiği yok sayılan dosyalar, veri arşivi ve test kayıtları ayrı kontrollü depoda korunmalı. SHA-256 değişikliği saptar, fiziksel yazma koruması sağlamaz.
- **Bakım.** Kaynak kopyaları zamanla ayrışabilir. Tarihsel betiklerde seed/epoch ve replay sayıları sabit. `ptq_v4a.py:149` izleme için geçici modül değişikliği yapıyor. Kilitli değerlendirme doğrudan integer_forward kullanıyor. Eğitim ve kalibrasyon geliştirme verisiyle sınırlı. Dizinler özel oluşturuluyor. Test rezervasyonu tekrar çalıştırmayı engelliyor. Kısmi çıktı da otomatik üzerine yazılamaz.

### Önerilen commit içeriği

Yollar `cnn_pipeline/` altında. E0–E2 yardımcıları mevcut testlerin içe aktarımları için dahil.

```text
train_e0_e1.py
compare_e0_e1.py
compare_e2.py
train_v4.py
prune_v4a.py
ptq_v4a.py
repro_v1/code/confirm.py
repro_v1/code/train_v4.py
repro_v1/code/prune_v4a.py
repro_v1/code/ptq_v4a.py
freeze_v4a.py
evaluate_v4a_locked.py
compare_v4a_locked.py
tests/test_e0_e1.py
tests/test_e2.py
tests/test_v4.py
tests/test_prune_v4a.py
tests/test_ptq_v4a.py
tests/test_v4a_locked.py
v4a_seed123_v1.json
CNN_V4A_INT8_PTQ_TR.md
CNN_V4A_REPRO_TR.md
CNN_V4A_LOCKED_TR.md
```

Ham veri, örnek tahminleri, checkpoint’ler, ilgisiz MNIST ve Stage 2 dosyaları Git kapsamı dışında. Commit veya push yapılmadı. RTL, golden ve dağıtım doğrulaması yapılmadı.
