# V2 Task 5 — Manuel RTL doğrulamasına hazırlık

Yazılım doğrulaması tamamlandı. RTL simülasyonu yapılmadı. Yollar cnn_pipeline dizinine göredir. V2 programlarını Refine için sabitlenmiş doğrulayıcıya vermeyin.

## Kimlik ve kontrol

`ML` değişkenini özgün ML çalışma ağacındaki cnn_pipeline dizininin fiziksel, mutlak yoluna ayarlayın. On programı birlikte doğrulayan salt okunur kontrol aşağıdadır.

```sh
python verify_v2_programs.py --ml-root "$ML" --expected-sha256 f4a508c1be8eba91e749e71fe343710f860e478718857fe782354f7f18b3b518
```

[Program manifesti](../outputs/v2/program_v1/v2_program_manifest.json) model, banka ve golden kimliklerini ve görüntü başına altı dosyanın SHA-256 değerlerini içerir. Programlar aynı komutları kullanır. Girişler, beklenen sonuçlar ve ara tensörler dosya ön ekiyle eşleşir. Bu yüzden dosyaları farklı örneklerden karıştırmayın.

## Ağırlıklar nasıl yüklenir?

- Kaynak dosyalar `outputs/v2/weight_banks_v1/v2_wbank{0..7}.mem`. Her satır artan adreste bir bayttır. `weight_feeder.sv` yalnız INIT_PREFIX doluysa $readmemh çalıştırır. `conv1_top.sv` bu parametreyi geçmez. Reset banka içeriğini sıfırlamaz.
- Stage 2 akışında `tb_prog_e2e.sv` programdaki W komutlarını axi_write ile işler. Her V2 programında VERSION kontrolünün ardından banka b için W_ADDR (0x028) = b << 16, ardından W_DATA (0x02C) adresine 6.203 adet düşük bayt yazılır. AXI-Lite adresi otomatik ilerletir. Programın bu bölümü sekiz .mem dosyasının kullanılan kısmıyla birebir doğrulandı. Ayrıca doğrudan preload uygulamayın.
- Task 6'da ilk START öncesinde 49.624 kabul edilmiş banka yazımını, banka ve adres sırasını, veriyi ve mümkünse BRAM içeriğini sekiz dosyayla karşılaştırın. Son kullanılan adres 6202. FC2 ikinci tile için bankalar 2–7, adres 6139–6202 sıfırdır. 6203–8191 dosyada sıfırdır, programda yazılmaz. RTL'de sıfır varsaymayın ve okuma olmadığını kontrol edin.

## Task 6 testbench gereksinimleri

Örnek başına bağımsız reset ile PRIMARY=`v2_real_0` … `v2_real_9`, OPTIONAL boş. `outputs/v2/program_v1` altındaki aynı ön ekli .prog, _in.mem, _exp.mem, _meta.mem ve _layers.mem dosyalarını simülasyon çalışma dizinine göre `../vectors/` altında erişilebilir yapın. _meta.json yazılım kaydıdır. Stage 2'nin sabit altı katmanlı monitörü ve mevcut replay betiği V2'yi desteklemiyor. Refine kontrollerini koruyarak ayrı profil ve test üst modülü hazırlayın.

| Katman | Tile | W_BASE | Okuma → yazma | Ara sözcük başlangıcı | Sözcük | H×W |
|---|---:|---:|---|---:|---:|---|
| C1 | 1 | 0 | AXIS → 0 | 0 | 2304 | 48×48 |
| C2 + pool | 2 | 27 | 0 → 1 | 2304 | 1152 | 24×24 |
| C3 | 2 | 171 | 1 → 0 | 3456 | 1152 | 24×24 |
| C4 + pool | 3 | 459 | 0 → 1 | 4608 | 432 | 12×12 |
| C5 + pool | 4 | 891 | 1 → 0 | 5040 | 144 | 6×6 |
| C6 + pool | 5 | 1755 | 0 → 1 | 5184 | 45 | 3×3 |
| FC1 | 8 | 3195 | 1 → 0 | 5229 | 8 | 1×1 |
| FC2 | 2 | 6075 | 0 → AXIS | — | — | 1×1 |

Monitör toplam 5.237 adet 64 bit sözcüğü (41.896 geçerli bayt) yedi katmanda karşılaştırmalı. Her katmanda adres yerel olarak sıfırdan başlar. Dosya sırası tile, satır, sütun, lane 0 düşük bayt. FC1 girişinde 3×3×40 HWC düzleştirmeyi kontrol edin.

Her tile için 29 ayar yazımı, COMMIT, ilgili S/M hazırlığı, START, DONE poll, ERROR/ABORTED kontrolü, DONE W1C, JOIN gerekir. Son tile tamamlanınca FC2 hariç bir swap yapılır. Görüntü başına 27 START, 27 tamamlanma, 7 swap, son ERROR ve ERR_DETAIL sıfır olmalı. Girişte 864 kabul edilmiş beat, TLAST yalnız sonuncuda. FC2 M 0 1 ve M 1 1 ayrı transferlerdir. İki beat'in her birinde TLAST beklenir. İlkinde 8, ikincisinde 2 geçerli sınıf vardır. Üst altı lane sıfır olmalı. Signed argmax yalnız ilk on logit üzerinde yapılır. Bu sinyal ve bellek kontrolleri henüz donanımda gözlenmedi.
