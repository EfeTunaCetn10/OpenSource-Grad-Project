# V2-E1 · Sınıf içinde çekim gününe göre dengeli örnekleme

**Karar — E0 geliştirme referansı olarak kalsın.** E1 yedi hedefi de kaçırdı. 9.071 eşleşmiş dış fold örneğinde 488 hata düzeldi, 597 doğru kaybedildi. Bunlar aynı geliştirme havuzundaki sonuçlardır. Bağımsız holdout hazır değil.

## 1. Eğitim öncesi inceleme

[19 Temmuz 2023 sayfaları ve örnek yolları](outputs/v4a_v2_e1/inspection/) · [Doğal boyut](outputs/v4a_v2_e1/inspection/fly0_native.png) · [32×32](outputs/v4a_v2_e1/inspection/fly0_32.png) · [Diğer günler](outputs/v4a_v2_e1/inspection/other_days_native.png) · [Diğer günler 32×32](outputs/v4a_v2_e1/inspection/other_days_32.png)

513 görüntüde 322 fly, sıfır fly_sarco var. 322 fly kırpımının tümü dört sayfada. Diğer günlerden iki sınıf için altışar gün ve gün başına dört karşılaştırma örneği kullanıldı. Seçim tahminlerden bağımsızdı. Belirgin yeşil metalik gövdeler ve benzer pozlar tekrarlanıyor. Diğer günlerdeki fly_sarco örneklerinde çizgili göğüs ve desenli karın daha sık seçiliyor. 32×32 görüntülerde bu ayrıntılar zayıflıyor. Sistematik yanlış etiket için güvenilir kanıt bulunmadı. Etiketler korundu.

19 Temmuz fly / diğer fly / diğer fly_sarco için medyan genişlik 74 / 52 / 71 piksel, parlaklık 106 / 101 / 96, kontrast 40 / 51 / 48, Laplasyen varyansı 865 / 1.360 / 1.478. Düşük ayrıntı bulanıklıkla uyumlu olabilir, boyut ve doku da etkiler. Yeşil zemin baskın, turuncu, sarı ve mavi bölgeler de var. Ardışık 321 aralığın 195’i ≤5 saniye. Aynı bireyin tekrarı olası, iz kimliği yok.

## 2. Harici veri

[Zenodo](https://zenodo.org/records/21154490) kaydı InsectDCT için CC BY 4.0 bildiriyor. [InsectAI](https://insectai-cost-action.github.io/benchmark-dataset-db/datasets/insectdct/) GBIF eklerinde özgün medya lisanslarını ayrıca kontrol etmeyi belirtiyor. Arşivdeki GBIF ekleri alınmamıştı. NI2 için kayıt düzeyindeki lisans ve kaynak atfı kullanıldı. Tekil karelerde ayrı hak beyanı bulunmadı. 487 iz, ayrı takip değerlendirme setinde. Eğitim kırpımlarına bağlanamıyor.

| Sınıf | Görsel ve kaynak incelemesini geçen pilot | Ayrı gün grubu | Kapsam |
|---|---:|---:|---|
| bug | 5 | 5 | Önceki GBIF pilotu, farklı gözlem ve fotoğrafçılar, 4 CC BY ve 1 CC0 |
| beetle | 3 | 3 | NI2 Rhagonycha fulva |
| fly_sarco | 4 | 4 | NI2 Sarcophagidae |
| hfly_sphaero | 2 | 2 | NI2 Sphaerophoria scripta kompleksi |

[14 pilot kayıt](outputs/v4a_v2_e1/external/pilot.json) içindeki dokuz NI2 kırpımı [39 adaydan](outputs/v4a_v2_e1/external/candidates.png) seçildi. NI2 ay/gün kodları sınıflar arasında çakışıyor, toplam dört ayrı kod var. Beş GBIF günüyle toplam dokuz vekil grup. Kesin birey bağımsızlığı doğrulanan grup sayısı yok. Hemiptera tek başına bug için yetersiz. 51 Orchard günü ayrılmış halde kaldı.

[206 uyarı](outputs/v4a_v2_e1/external/warnings.png) içinde 182 benzerlik bağlantısı var. MAMBO 143, Orchard 63 kayıt. Ardışık çok benzer kareler görülüyor. İki Orchard Kopie kaydı SHA-256 eşitliğiyle asıl dosyaya bağlandı. Tüm uyarılar pilot dışında. [Eşleme ve karantina](outputs/v4a_v2_e1/external/duplicates.json). Hiçbir dış görüntü eğitimde kullanılmadı.

## 3. Örnekleme ve maliyet

[Örnekleyici](train_v2_e1.py) E0 eğitim fonksiyonunun yalnızca sıra üretimini yerel olarak değiştiriyor. Sınıf başına özgün çekiliş sayısı sabit. İzole CPU üreteci seed42 ile günler eşit olasılıklı çekildi. Her sınıf-gün içinde rastgele permütasyon tükenince yenisi kullanıldı. Son sıra karıştırıldı. V4-A 32×32 FP32 CUDA, model seed123, artırma seed123. E0 yapılandırmaları, fold özetleri, normalizasyon ve adım sayıları eşleşti. Dört iç makro F1 seçimi tamamlanınca dış değerlendirme yapıldı.

| Fold | Seçim | Sn | Epoch başına benzersiz % | 60 epoch erişim | Tek görüntü en çok /60 epoch | En yüksek tek epoch |
|---|---:|---:|---:|---:|---:|---:|
| F1 | [59](outputs/v4a_v2_e1/F1/V4-A/epoch_59.pt) | 33.8 | 51,19 | 5389/5390 | 2540 | 57 |
| F2 | [60](outputs/v4a_v2_e1/F2/V4-A/epoch_60.pt) | 36.4 | 54,49 | 5718/5718 | 1887 | 45 |
| F3 | [56](outputs/v4a_v2_e1/F3/V4-A/epoch_56.pt) | 37.2 | 49,68 | 5674/5675 | 1916 | 49 |
| F4 | [45](outputs/v4a_v2_e1/F4/V4-A/epoch_45.pt) | 33.8 | 54,64 | 5173/5174 | 2766 | 66 |

Toplam 240 epoch, 10.440 adım, 141,19 sn. Görüntü-epoch çiftlerinde 0 / 1 / 2 / 3–5 / 6–10 / 11+ çekiliş payları sırasıyla %47,53 / %37,91 / %6,61 / %5,16 / %1,83 / %0,97. Tek görüntülü sınıf-günler tüm çekilişlerin %7,59’ini aldı. F4’te 14 Temmuz 2023 beetle_cocci tek görüntüsü 2.766 kez seçildi. Çeşitlilik kaybı olası bir mekanizma, bu deney nedenselliğini tek başına ayıramıyor. [Dağılım ve grup çekilişleri](outputs/v4a_v2_e1/comparison/exposure.json)

## 4. Eşleştirilmiş sonuçlar

Yüzdeler, fark ve %95 aralıklar yüzde puan. 79 gün aynı ağırlıklarla iki model için 10.000 kez bootstrap örneklendi. En kötü fold her tekrarda yeniden hesaplandı. Aralıklar bu modellerin sabit OOF tahminlerine koşullu.

| Ölçüm | E0 | E1 | Fark | %95 aralık | Hedef |
|---|---:|---:|---:|---:|---:|
| Doğruluk | 80,87 | 79,67 | -1,20 | -2,42 … 0,12 | 80 |
| Makro recall | 75,05 | 72,96 | -2,09 | -3,35 … -0,66 | 77 |
| Makro F1 | 74,83 | 72,99 | -1,85 | -3,38 … -0,31 | 76 |
| Min. recall | 50,69 | 40,22 | -10,47 | -20,67 … 0,34 | 55 |
| Gün dengeli doğruluk | 77,97 | 76,81 | -1,16 | -3,81 … 1,27 | 80 |
| bug günlük recall | 40,56 | 30,25 | -10,31 | -18,18 … -2,86 | 50 |
| En kötü fold doğruluğu | 76,98 | 76,15 | -0,83 | -3,78 … 2,01 | 78 |

| Fold | N | Doğruluk E0 → E1 | Makro R | Makro F1 | Min. R | bug R |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 2334 | 81,75 → 79,78 | 74,75 → 71,15 | 75,63 → 72,49 | 51,95 → 40,26 | 65,63 → 42,19 |
| F2 | 2026 | 82,03 → 79,91 | 74,86 → 72,24 | 75,41 → 73,16 | 40,18 → 41,07 | 41,84 → 43,97 |
| F3 | 2057 | 83,76 → 83,86 | 72,37 → 74,01 | 72,94 → 74,40 | 30,00 → 33,33 | 30,00 → 33,33 |
| F4 | 2654 | 76,98 → 76,15 | 74,39 → 72,08 | 71,66 → 68,93 | 47,18 → 36,72 | 57,81 → 36,72 |

## 5. Sınıflar ve günler

| ID | Sınıf | N | Gün | OOF recall E0 → E1 | Günlük ortalama E0 → E1 | Günlük s E0 → E1 |
|---|---|---:|---:|---:|---:|---:|
| 0 | bee | 848 | 52 | 80,42 → 80,31 | 76,67 → 76,21 | 24,82 → 24,30 |
| 1 | beetle | 444 | 42 | 55,63 → 56,31 | 60,95 → 64,03 | 34,03 → 34,70 |
| 2 | beetle_cocci | 641 | 20 | 86,58 → 84,09 | 67,60 → 70,71 | 35,68 → 31,46 |
| 3 | bug | 363 | 22 | 50,69 → 40,22 | 40,56 → 30,25 | 30,63 → 29,44 |
| 4 | fly | 1502 | 53 | 64,71 → 64,98 | 66,22 → 65,00 | 29,86 → 26,29 |
| 5 | fly_sarco | 282 | 31 | 68,79 → 62,41 | 58,19 → 53,00 | 35,06 → 36,99 |
| 6 | fly_small | 1383 | 54 | 85,32 → 86,12 | 84,43 → 84,85 | 16,48 → 17,36 |
| 7 | hfly_episyr | 2222 | 56 | 96,85 → 94,87 | 96,31 → 96,00 | 8,53 → 6,49 |
| 8 | hfly_eupeo | 1061 | 58 | 87,65 → 86,80 | 85,35 → 88,49 | 22,67 → 17,92 |
| 9 | hfly_sphaero | 325 | 21 | 73,85 → 73,54 | 69,42 → 77,56 | 30,17 → 25,91 |

Günlük recall yalnızca sınıfın bulunduğu günlerde hesaplandı. Bug için sıfır recall olan gün sayısı 5’ten 8’e çıktı. 79 günde 22 iyileşme, 43 gerileme, 14 eşitlik. 19 Temmuz doğruluğu %45,03 → %50,49 (231 → 259 / 513). Fly → fly_sarco hataları toplamda 241 → 202, bu günde 181 → 150. Diğer günlerde 60 → 52. 19 Temmuz hariç doğruluk %83,02 → %81,42. En büyük kayıp 17 Mayıs’ta 38 doğru. E1’in sıfır doğruluklu günleri 09.10.2022 (1), 05.05.2023 (2), 06.05.2023 (2).

[Günlük destek ve doğruluk](outputs/v4a_v2_e1/comparison/days.csv) · [Günlük sınıf matrisleri](outputs/v4a_v2_e1/comparison/day_matrices.npy) · [Eşleştirilmiş aralıklar](outputs/v4a_v2_e1/comparison/paired.json) · [En kötü fold](outputs/v4a_v2_e1/comparison/worst.json) · [OOF tahminleri](outputs/v4a_v2_e1/evaluation/predictions.csv) · [Tam metrikler](outputs/v4a_v2_e1/evaluation/metrics.json)

Matrisler yukarıdaki ID sırasını kullanır. Satır gerçek, sütun tahmin.

**E0**
```
0 |  682   23    0    6   44   10   59   10   10    4
1 |   18  247   35   12   24   15   56   14   22    1
2 |    1   13  555   43    8    0    1    7    8    5
3 |    5   24   23  184   76    9   16    5   19    2
4 |   55   39    3   30  972  241  136    8   18    0
5 |    5    0    0    5   74  194    1    2    1    0
6 |   40   33    0    5  109    2 1180    9    3    2
7 |    6    7    1    1    5    0    7 2152   27   16
8 |   12    2    1   14   14    1    8   68  930   11
9 |    2    1    1    5    1    0    4   40   31  240
```

**E1**
```
0 |  681   12    0    3   39    6   84   15    6    2
1 |   11  250   30   11   26   13   64   15   24    0
2 |    0   23  539   45    6    0    1   15   10    2
3 |    3   44   47  146   61    9   20    4   26    3
4 |   62   44    4   31  976  202  157   10   14    2
5 |    4    0    0    3   95  176    1    2    1    0
6 |   25   39    0   10  108    1 1191    6    2    1
7 |   17    7    0   10    8    1    4 2108   42   25
8 |   24    2    0    3   10    4    8   78  921   11
9 |    4    1    0    2    1    1    6   34   37  239
```

## 6. Sonraki adım

28 test geçti. [Değerlendirme](evaluate_v2_e1.py), [karşılaştırma](compare_v2_e1.py), [kontroller](tests/test_v2_e1.py). E1 tekrar edilmedi. Sonraki tek kontrollü aday, E0’nun her görüntüyü bir kez kullanan sırasına dönüp yalnızca tüm sınıflarda düşük olasılıklı hafif bulanıklık artırmasını sınamak. Öncelikle farklı günlerde kontrast ve netlik ilişkisinin boyut kontrolüyle ölçülmesi önerilir. Bu çalışma yapılmadı.
