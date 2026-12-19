# V2 RTL kapanışı — 19 Aralık 2026

**Sonuç — 10/10 fixture, sıfır uyuşmazlık.** Proje sahibi Vivado XSim 2025.2 ile `tb_v2_replay` profilini çalıştırdı. Bu incelemede mevcut kayıtlar okundu. Yeni simülasyon yapılmadı. Kapsam V2 S3 epoch26 INT8 modelinin seçilmiş on validation girdisinde RTL ve golden eşitliğidir. Fiziksel FPGA, zamanlama, kaynak kullanımı ve sınıflandırma kabulü kapsam dışındadır.

## Kanıt ve sayaçlar

`gui0.log` görüntü 0 için iki tam koşu içeriyor. İkisi de geçti. Aşağıdaki toplamlar yalnız `regression/image0.log` … `image9.log` kayıtlarını kapsar. Her koşu 16.338.840 ns simülasyon zamanında tamamlandı.

| Ölçüm | Görüntü başına | 10 görüntü |
|---|---:|---:|
| AXI-Lite AW, W, B ayrı ayrı | 50.503 | 505.030 |
| AR ve R ayrı ayrı | 494.092 | 4.940.920 |
| Ağırlık verisi kabulü ve banka yazısı ayrı ayrı | 49.624 | 496.240 |
| Giriş aktarımı / bayt | 864 / 6.912 | 8.640 / 69.120 |
| START, go ve DONE ayrı ayrı | 27 | 270 |
| Takas / ara tensör | 7 / 7 | 70 / 70 |
| Ara sözcük / bayt | 5.237 / 41.896 | 52.370 / 418.960 |
| Çıkış aktarımı / geçerli logit | 2 / 10 | 20 / 100 |
| Çıkışta bekleme çevrimi | 6 | 60 |

Katman sırası C1…C6 ve FC1. Sözcük sayıları 2304, 1152, 1152, 432, 144, 45, 8. Golden tensör baytları ile çalışma dizinindeki tüm ara vektörler birebir karşılaştırıldı. Loglar her RTL ara sözcüğünü dökmüyor. Sıfır hata kanıtı, ilk farkta duran `wr_fire` kontrolüne, sıralı katman kayıtlarına ve tamamlanma sayaçlarına dayanıyor. Banka geçişleri, yanıtlar ve akış kararlılığı da testbench kontrolleriyle kapsandı.

20 gözlenen çıkış sözcüğü ve 100 işaretli logit doğrudan golden FC2 dosyalarıyla karşılaştırıldı. İki tek vuruşlu transferde TLAST=1, TKEEP=FF, lane_valid sırasıyla FF ve 03. Altı dolgu baytı sıfır. Argmax sırası 0, 6, 2, 6, 4, 5, 6, 7, 8, 9.

## Kaynak incelemesi

- Task 4 bağımsız banka doğrulaması 49.240 mantıksal bayt, 384 dolgu ve 15.912 kullanılmayan adresi kapsadı. Her bankada 6.203 adres yükleniyor. Kalan adreslerin sıfır kontrolü dosyaya aittir.
- Task 5 sıralı program, kaynak ve fixture kimlikleri doğrulandı. Çalışma dizinindeki 58 vektör kaynaklarıyla aynı.
- Task 6 manuel BRESP ve RRESP düzeltmeleri `!== 2'b00` ile X/Z denetimini koruyor. GUI tekrar sayısı artık pozitif olmalı. [Log denetleyicisi](../../fpga/tb/v2/verify_log.py) her tam koşunun sırasını, sayaçlarını, verilerini ve bitişini kontrol ediyor. Bu iyileştirme simülasyon sonrası yapıldı. Testbench değişmedi.
- 274 Python testi geçti. 12 bozuk kayıt kontrolü reddedildi. GUI'de 84 kart kataloğu uyarısı (Board 49-26), elaboration sırasında bir C derleyici ortamı uyarısı (XSIM 43-3431) var. Loglarda hata veya fatal kayıt yok.
- [Manuel kılavuz](../../fpga/tb/v2/README_TR.md) ve [program hazırlığı](V2_TASK5_TR.md) korunuyor. Ham loglar, WCFG, mevcut WDB, vektörler ve model dosyaları Git dışında SHA-256 envanteriyle arşivlendi. Paylaşılan WDB son regresyonda güncellendiğinden ilk GUI koşusunun dalga kaydı olarak kabul edilmedi.

## SHA-256 kimlikleri

| Nesne | SHA-256 |
|---|---|
| V2 aday manifesti | `60a3dda62858065ec413a709cb1913d1793cec733d86b51b809220d0e92c6d2c` |
| Golden | `b6a1c33300ea18dbcff7821ef159b77faecb152c6fcbfe784cb2b3b12aff5e6b` |
| Bankalar | `5d00fb65ef23f4692dfe5debca60ac187b4a33e917ac9e50dcba3563c4b11f76` |
| Programlar | `f4a508c1be8eba91e749e71fe343710f860e478718857fe782354f7f18b3b518` |
| Kapanışta incelenen testbench | `12f7c4782485369dd6fe7a3eb8b0ef516633458bbc41d80f55f1392782723cf6` |
| 11 logun toplu özeti | `2ed1fa1c193103e4ce5dc321ad62ee06d90e0059b95c413c2c1d5ec3d7705892` |

Toplu özeti build dizininde `sha256sum gui0.log regression/image?.log | sha256sum` ile doğrulayın. Testbench özeti kapanış anına aittir. Derleme logunda kaynak özeti bulunmuyor.
