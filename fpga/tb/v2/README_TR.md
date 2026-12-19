# V2 Task 6A | Vivado XSim 2025.2

Aşağıdaki adımları kullanıcı çalıştırır. Herhangi bir hata halinde durun. Kurulum her seferinde yeni bir /tmp dizini oluşturur. Kanıt olarak saklamak istediğiniz logları ve WDB dosyasını /tmp dışına kopyalayın.

## 1. Terminalde hazırlık

```bash
source $HOME/Desktop/Projeler/OpenSource-Grad-Project-v2/fpga/tb/v2/setup.sh
```

Program manifesti doğrulanmalı, 58 dosyanın SHA-256 kontrolü tamamlanmalı ve terminal yeni build dizinine geçmeli. Vektörler ../vectors içinde. Aynı terminali kullanın.

## 2. Derleme ve elaboration

```bash
export LC_ALL=C
"$VIVADO_BIN/xvlog" -sv "$V2_ROOT"/fpga/rtl/*.sv "$V2_TB/tb_v2_replay.sv"
"$VIVADO_BIN/xelab" -debug all -top tb_v2_replay -snapshot v2_replay_snap
```

Stage 2 sırasıyla önce alfabetik RTL .sv kaynakları, sonra yalnız V2 testbench’i derlenir. Parametre override yok. Bankalar gerçek AXI-Lite yazılarıyla yüklenir. Referans bellekleri DUT’a yazılmaz.

## 3. İlk görüntü

```bash
sha256sum --quiet -c vectors.sha256 && "$VIVADO_BIN/xsim" v2_replay_snap -gui -testplusarg V2_IMAGE=0 -log gui0.log
```

GUI'de zaman sıfırda Tcl Console üzerinden aşağıdakileri çalıştırın. Zaman ilerlemişse önce `restart` uygulayın. Wave penceresi yoksa önce `create_wave_config` kullanın. Boş bir Wave görünümüyle başlayın.

```tcl
source ./waves.tcl
run all
```

Wave penceresinde **Zoom Fit** ile bütünü görün. START ve son iki m_axis_tvalid çevresine yakınlaşın. Tcl listesi yalnız seçilen sinyalleri ekler. Tüm belleği veya hiyerarşiyi kaydetmeyin.

| Hiyerarşi | Beklenen davranış |
|---|---|
| /tb_v2_replay | aclk 10 ns periyotlu, aresetn ilk 6 çevrim düşük. s_axi_awaddr, s_axi_wdata ve s_axi_wstrb ilgili VALID ve READY yüksekken kabul edilir. 50.503 AW, W ve B aktarımı, s_axi_bresp=00. AR ve R sayıları polling süresine bağlı ve eşit. |
| /tb_v2_replay/dut/u_accel_top | mux_w_wr_en ile mux_w_wr_bank 0…7, mux_w_wr_addr 0…6202 ve mux_w_wr_data izlenir. 49.624 veri yazısı ilk start öncesi tamamlanır. start, go ve pass_done ayrı ayrı 27 darbe. cfg_tile_idx her katmanda sıfırdan başlar. Katman başına 1, 2, 2, 3, 4, 5, 8, 2 tile. |
| /tb_v2_replay/dut/u_accel_top/u_act | Üst modüldeki layer_swap ile swap_ok beraber yükselir. buf_sel yazma bankasıdır, sıfırdan başlayıp yedi kez değişir. wr_fire anında wr_tile_q, wr_ptr ve wr_data kontrol edilir. Sırayla 2304, 1152, 1152, 432, 144, 45, 8 sözcük. Toplam 5237 sözcükte 41896 bayt birebir eşleşmeli. |
| /tb_v2_replay | s_axis_tvalid ve s_axis_tready ile 864 aktarım, 6912 bayt. s_axis_tlast yalnız son aktarımda. m_axis_tvalid yükselince m_axis_tready üç çevrim düşük kalır. Veri ve yan bantlar sabit kalmalı. İki ayrı tek vuruşlu FC2 aktarımında m_axis_tlast=1 ve m_axis_tkeep=FF. |
| /tb_v2_replay/dut | lane_valid sırasıyla FF ve 03. İkinci sözcüğün üst 48 biti sıfır. En düşük bayt ilk sınıf. Yalnız 10 işaretli INT8 logit argmax hesabına girer. |

Tam yollar ve AW/W/B dahil sinyal listesi [waves.tcl](waves.tcl) içinde. İlk görüntüde beklenen çıkış sözcükleri E3FDD1F8ECBDEF3A ve 000000000000E8F6. Yedi V2_LAYER, V2_COUNTS ve on V2_LOGIT kaydını inceleyin. Sonuç satırı tam olarak aşağıdaki gibi olmalı.

```text
PASS tb_v2_replay image=0 predicted=0 logits=10 mismatches=0
```

## 4. İlk görüntüyü doğruladıktan sonra

GUI’yi kapatın. Aynı terminalde aşağıdaki komutla 0 dahil 10 görüntüyü ayrı süreçlerde yürütün.

```bash
bash "$V2_TB/regression.sh"
```

Betik gui0.log ve dosya kimliklerini kontrol eder. Her çağrı `"$VIVADO_BIN/xsim" v2_replay_snap -testplusarg "V2_IMAGE=$i" -runall -log "regression/image$i.log"` biçimindedir. İlk hatada durur ve mevcut regression dizinini ezmez. Golden argmax sırası 0, 6, 2, 6, 4, 5, 6, 7, 8, 9. Bu karşılaştırma RTL ve golden eşitliği içindir. Sınıflandırma doğruluğunu ölçmez.

## Kayıt denetimi

Yerel varsayılanları değiştirmek için kurulumdan önce VIVADO_BIN, V2_ML_ROOT ve V2_PYTHON ayarlanabilir. GUI'de aynı görüntüyü iki kez tamamladıysanız regresyon komutunun başına `GUI_RUNS=2` ekleyin. Bu sayı tamamlanmış koşu sayısıdır. Sıfır veya eksik kayıt kabul edilmez.

Mevcut logları simülasyon başlatmadan incelemek için build dizininde aşağıdaki komutlar kullanılabilir. İkinci komuttaki döngü ilk hatada durur.

```bash
python3 "$V2_TB/verify_log.py" gui0.log 0 2
for i in {0..9}; do python3 "$V2_TB/verify_log.py" "regression/image$i.log" "$i" || break; done
```
