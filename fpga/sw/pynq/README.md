# PYNQ sürücüsü

## Dondurulmuş model için görüntü hazırlama

`image_preprocess.py` yalnızca Pillow ve NumPy kullanır. Person B, `image_preprocess.py`
ile `frozen_input_config.json` dosyalarını aynı dizine kopyalayıp şu arayüzü kullanabilir:

```python
from image_preprocess import preprocess_image

input_hwc = preprocess_image("ornek.jpg")
assert input_hwc.shape == (48, 48, 3) and input_hwc.dtype.name == "int8"
input_bytes = input_hwc.tobytes()  # 6912 bayt; 864 adet 64-bit beat
```

Çıktı C-contiguous yoğun HWC RGB sırasındadır; her 64-bit beat'in ilk baytı düşük
anlamlı lane'dir. Mevcut `_in.mem` formatı hex 64-bit kelimeler tutar. Bu modül DMA,
AXI veya FPGA sürücüsü içermez. Kendi konfigürasyonunu yanındaki JSON'dan okur;
`preprocess_image(path, config)` ile doğrulanmış bir konfigürasyon yolu veya sözlüğü
verilebilir.
Yükleyici JSON nesnesinin anahtar sırasından ve boşluklarından bağımsız kanonik
SHA-256 kimliğini modülde sabitlenen güvenilir değerle karşılaştırır. Böylece
`mean`, `std`, `input_scale`, model/geometri ve kaynak SHA alanlarından herhangi
birinin değiştirilmesi reddedilir; aynı içerik farklı JSON biçimiyle veya sözlük
olarak verilebilir. Bu denetim hem Python kaynak kodunu hem de sabit kimliği
birlikte değiştirebilen bir saldırgana karşı koruma sağlamaz. Ayrıca karttaki
ayrı checkpoint/qparams dosyalarını çalışma anında yeniden doğrulamaz.

Konfigürasyon, SHA-256 değeri `660903e3...165a8ee` olan frozen checkpoint'in
`mean`, `std` ve 48×48 boyutundan; SHA-256 değeri `def837fd...d534d977665adc0`
olan frozen `qparams.json` dosyasının `activation_scales.input` değerinden türetildi.
Tam kimlikler JSON'dadır. Gerçek yol: Pillow `Image.open(...).convert("RGB")`, PIL
bilinear resize (antialias etkin), uint8→float32 ve 255'e bölme, float32
kanal başına çıkarma/bölme, float64 ölçekte `floor + (fraction >= 0.5)`,
[-127,127] kırpma ve signed INT8'e dönüştürmedir. Negatif yarım değerler
pozitif sonsuza yuvarlanır.

Byte eşdeğerliği Python 3.11.15, Pillow 12.3.0 ve NumPy 2.4.6 ile doğrulandı;
bu sürümler referans dağıtım kombinasyonudur. Pillow sürümü, JPEG decode arka
ucu veya varsayılan PyTorch float dtype değişirse byte eşdeğerliği yeniden
doğrulanmalıdır. Gerçek PYNQ-Z2 kartında bu modül henüz çalıştırılmadı.

Kartta aynı kök ada sahip `.bit` ve `.hwh` dosyalarını, üretilen `.prog`, `_in.mem`, `_exp.mem`
ve `_meta.json` dosyalarını aynı dizine kopyalayın. Bu dizine ayrıca `sw/pynq/accel_driver.py`,
`sw/pynq/run_network.py` ve `sw/common/accel_regs.py` dosyalarını kopyalayın. Örnek çalıştırma:

```text
python3 run_network.py design.bit np_v3.prog
```

Block-design adları farklıysa `--accel ad --dma ad` kullanılır. `--no-compare`, alınan DMA
çıktısını golden `_exp.mem` ile karşılaştırmadan sınıflandırır. Varsayılan poll timeout 1 saniyedir.

Hatalar:

- `PollTimeout`: bir `P` koşulu süre içinde oluşmadı.
- `RegisterMismatch`: bir `R` mask/value denetimi uyuşmadı.
- `DataMismatch`: `M` ile alınan kelimeler `_exp.mem` diliminden farklıydı.
- `ProgramFormatError`: frozen program sözdizimi, mem dilimi veya son `J` eksikti.

İlk üç hata ham ve register-map isimleriyle decode edilmiş `STATUS`, `ERROR` ve `ERR_DETAIL`
alanlarını taşır. Abort sonrasında ADR-015 gereği yarım kalan tile yeniden çalıştırılmalıdır;
`TLAST_LATE` veya `dst_sel=1` abort durumunda ilgili DMA kanalı ayrıca reset/flush edilmelidir.
Frozen program formatı recovery akışını tarif etmediği için bu sürücü otomatik recovery eklemez.

## kartta henüz doğrulanmadı

- `pynq.allocate` buffer cache/flush davranışı
- Abort sonrasında gerçek AXI DMA kanal reset/flush davranışı
- Gerçek AXI4-Lite MMIO latency
- Kullanılan PYNQ image ile Vivado 2025.1 `.hwh` uyumluluğu

## Audit sürümünde DMA ve hata kurtarma

Sürücü transferden önce programı, 64-bit bellek sözcüklerini ve classify için logit aralıklarını denetler.
Simple DMA kanalında idle gelene kadar timeout işler. Kanal transferred alanı sağlıyorsa
gerçek byte sayısı istenenle karşılaştırılır. Hata veya timeout oluşursa bekleyen
buffer'ın sahibi olan sürücüyü canlı tutun. DMA ile accelerator'ı resetleyip transferin
durduğunu doğruladıktan sonra sürücüyü yeniden oluşturun. Yarım kalan tile'ın tamamını
tekrar yazın. ERROR, DONE ve ABORTED durumundan bir clock önce görülebilir.
Bu davranış mock ile sınandı. Kart üstünde kurtarma testi açık.
