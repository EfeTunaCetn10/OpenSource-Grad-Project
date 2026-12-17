# ML kapanışı · V2 donanım araştırma adayı

[V2 manifesti](v4b_seed123_v2_candidate_v1.json) SHA-256 `60a3dda62858065ec413a709cb1913d1793cec733d86b51b809220d0e92c6d2c`

V2 S3 epoch 26 + INT8 tercih edilen araştırma adayı, V1 yedek. Validation 1.774 örnekte doğruluk %83,26, makro recall %76,14, makro F1 %77,19. Beetle 40/85 (%47,06) ile minimum %55 hedefini kaçırdı. Yeni bağımsız holdout yok. Sınıflandırma kabulü ve RTL doğrulaması yok. 17 GBIF görüntüsü doğal arka planlıdır.

## Kimlik ve kod incelemesi

- İki kök için manifestteki SHA-256 listelerini ayrı doğrula. ML yolları cnn_pipeline altında, Stage 2 yolları worktree kökünde. Zincir yolları outputs/v2_final altında. HEAD yeni kaynakları içermediğinden kimlik için tek başına yeterli değil.
- Beş seçili checkpoint hash zinciri, S3 strict yükleme, eğitim önbelleği, 7.314 train ve 1.774 val dosya kimliği, orijinal train içinden 100 × 10 kalibrasyon üyeliği ve 48×48 train ortalama/std doğrulandı. Kayıtlı CPU ve INT8 logitleri metriklerle uyuştu. Sekiz katmanda INT8 şekil/aralık, ölçek zinciri, M0/n, bias ve INT32 sınırı ile geometri kontrol edildi. Yeni inference veya PTQ yapılmadı.
- final_v2.py:43–53 ana config ile E0 scan dosyasına güveniyor. Bu incelemede scan sabit E0 kimliğiyle ayrıca doğrulandı. İleride her tüketici önce manifest hashlerini kontrol etmeli. final_results.py mevcut özetin üzerine yazmayan bir üretici, salt okunur doğrulayıcı olarak çalıştırılmamalı.
- ptq_v4a.py:27 sabit kardeş dizin adı, final_ptq.py:49–54 sys.path bağımlılığı, CUDA BF16 şartı ve geniş requirements.txt aralıkları taşınabilirliği sınırlıyor. Entegrasyon aracına doğrulanmış Stage 2 kökünü parametre olarak ver. Ortamı ve LF satır sonlarını koru. Seed tek başına yeniden eğitimde bit eşitliği sağlamaz.
- final_v2.py içindeki E3 içe aktarımı E2 değerlendirmesi ve E1 karşılaştırmasını da yüklüyor. Yalnız dört final dosyasıyla temiz kurulum çalışmaz. Mevcut dizin ve dosya oluşturma korumalarını koru. Geçmiş çıktılar üzerinde üreticileri çalıştırma.

## Commit kapsamı

İlk paket aşağıdaki V2 çalışma bağımlılıklarını, cnn_pipeline altındaki iki aday JSON kimliğini ve bu raporu içerir. İkinci paket diğer tarihsel kaynak ve testleri içerir. Sekiz CNN_V4A_*.md raporunu ayrıca gözden geçir. Hiçbir dizini topluca ekleme. data_external altından yalnız açıkça listelenen iki Python aracını seç. Veri ve çıktıları Git dışında tut. data_external varsayılan olarak ignore edilmiyor. Arşiv, build, MNIST, kickoff taslağı ve Stage 2 untracked kayıtlarını bu commitlerden dışla.

### V2 çekirdeği

```text
cnn_pipeline/compare_v2_e1.py
cnn_pipeline/evaluate_v2_e0.py
cnn_pipeline/evaluate_v2_e2.py
cnn_pipeline/final_prune.py
cnn_pipeline/final_ptq.py
cnn_pipeline/final_results.py
cnn_pipeline/final_v2.py
cnn_pipeline/prune_v4a.py
cnn_pipeline/ptq_v4a.py
cnn_pipeline/tests/test_final_v2.py
cnn_pipeline/train_e0_e1.py
cnn_pipeline/train_v2_e0.py
cnn_pipeline/train_v2_e1.py
cnn_pipeline/train_v2_e2.py
cnn_pipeline/train_v2_e3.py
cnn_pipeline/train_v4.py
cnn_pipeline/v2_groups.py
cnn_pipeline/v4a_seed123_v1.json
cnn_pipeline/v4b_seed123_v2_candidate_v1.json
cnn_pipeline/ML_CLOSURE_V2_TR.md
```

### Tarihçe ve ek testler

```text
cnn_pipeline/compare_e0_e1.py
cnn_pipeline/compare_e2.py
cnn_pipeline/compare_v4a_locked.py
cnn_pipeline/data_external/e5/fetch.py
cnn_pipeline/data_external/e5/screen.py
cnn_pipeline/evaluate_v2_e1.py
cnn_pipeline/evaluate_v2_e3.py
cnn_pipeline/evaluate_v2_e4.py
cnn_pipeline/evaluate_v4a_locked.py
cnn_pipeline/freeze_v4a.py
cnn_pipeline/repro_v1/code/confirm.py
cnn_pipeline/repro_v1/code/prune_v4a.py
cnn_pipeline/repro_v1/code/ptq_v4a.py
cnn_pipeline/repro_v1/code/train_v4.py
cnn_pipeline/tests/test_e0_e1.py
cnn_pipeline/tests/test_e2.py
cnn_pipeline/tests/test_prune_v4a.py
cnn_pipeline/tests/test_ptq_v4a.py
cnn_pipeline/tests/test_v2_e0.py
cnn_pipeline/tests/test_v2_e1.py
cnn_pipeline/tests/test_v2_e2.py
cnn_pipeline/tests/test_v2_e3.py
cnn_pipeline/tests/test_v2_e4.py
cnn_pipeline/tests/test_v4.py
cnn_pipeline/tests/test_v4a_locked.py
cnn_pipeline/train_v2_e4.py
cnn_pipeline/v2_acquire.py
cnn_pipeline/v2_e1_external.py
cnn_pipeline/v2_e1_review.py
cnn_pipeline/v2_gbif.py
cnn_pipeline/v2_review.py
cnn_pipeline/v2_screen.py
```

## Ayrı yedek envanteri

- outputs/v2_final/ tamamı (~318 MiB), ara checkpointler, logitler, parent zinciri, kalibrasyon, istatistikler, weights_int8.pt ve qparams.json birlikte. Manifestin bağımsız kopyasını ve SHA-256 değerini sakla.
- data/insects/train ve val, outputs/v4_20261216/, outputs/calibration/seed42_100perclass_20260924/, outputs/v4a_v2_e0/scan.json ve folds/identity.json, E2 .pth. data_external/e5/manifest.json ve manifestte hashli 17 fotoğrafın orijinal yolları ile lisans ve atıfları. Diğer harici dosyalar karantinada ayrı kalmalı.
- V1 için v4a_seed123_v1.json envanteri, outputs/prune_v4a_20261217/, v4a_ptq_v1/, v4a_repro_v1/ ve önceki V4 kaynak çıktıları. outputs altındaki e0_e1_20261216/, e2_20261216/, v4a_v2_e0/ … v4a_v2_e4/ korunmalı. Tarihsel kilitli kayıtlar ve Refine kanıtları erişimi ayrılmış arşivlerinde kalmalı. Bu envanter yedekleme işlemi değildir.

## ML–RTL iş sırası ve zorunlu geçiş koşulları

1. Refine kimliğini değiştirmeden ayrı V2 profili tanımla. inspect_frozen_artifacts, stage2_geometry ve frozen_ptq_to_netprog için sekiz katmanlı adaptör kullan. C1–C6, FC1, FC2 sırasını ve pooling C2/C4/C5/C6 konumlarını bağımsız denetle. BN katlanmış, Dropout yok.
2. generate_frozen_golden ve stage2_intermediate yaklaşımıyla bağımsız integer referans üret. Girişte 48×48 RGB, CHW→HWC 6.912 bayt, kanal sırası, ölçek, işaret ve sınır değerlerini doğrula. Yedi ara tensör ve on signed logit için sıfır fark iste.
3. netprog.pack_model ve config_words yeniden kullanılabilir. verify_frozen_weight_banks tarafında FC1 için 40×3×3 CHW→HWC tekil indeks vektörlerini ve 8 bankanın tüm baytlarını bağımsız karşılaştır. Banka tabanları 0/27/171/459/891/1755/3195/6075, son 6203 hariç. Son FC2 tile iki geçerli lane ve altı pasif lane. Dolgu argmax dışında kalmalı.
4. generate_stage2_programs, stage2_program_verifier, verify_stage2_replay ve sim/run_tests.py:207 ile tb_prog_e2e.sv:617–627 için ayrı V2 beklentisi ekle. Tile 1/2/2/3/4/5/8/2, START 27, swap 7, çıkış 2 beat. Sadece START sayısı Refine ile karışmayı yakalamaz. Kontrol yazımlarını, ping-pong yönünü, bitişi, TLAST ve geri basıncı izle.
5. Regresyonda Refine pozitif/negatif replay değişmeden geçmeli. V2 için train/val içinden önceden sabitlenmiş gerçek örnekler ve sentetik uç durumlar kullan. INT32 wrap, signed64 half-up ±yarım, n=0/63, ReLU, doygunluk, negatif logit ve eşitlikte ilk sınıfı kontrol et. Bozuk hash, yanlış sınıf sırası/ölçek, tek bayt/FC permütasyonu, eksik swap, yanlış katman ve boş/eksik çıkış reddedilmeli. Python ve RTL tam eşitliğinden sonra fiziksel zamanlama/kaynak/throughput ayrı doğrulanmalı.

## Git kaydı

İlk durumda aşağıdaki ML listesinden yalnız bu rapor ve V2 manifesti eksikti. Stage 2 listesi değişmedi. Kayıtlar yerel upstream bilgisine dayanır.

```text
## integration/ml-rtl-2026-10-09...origin/integration/ml-rtl-2026-10-09
?? chatgpt_archive/
?? cnn_pipeline/CNN_V4A_INT8_PTQ_TR.md
?? cnn_pipeline/CNN_V4A_LOCKED_TR.md
?? cnn_pipeline/CNN_V4A_REPRO_TR.md
?? cnn_pipeline/CNN_V4A_V2_E0_TR.md
?? cnn_pipeline/CNN_V4A_V2_E1_TR.md
?? cnn_pipeline/CNN_V4A_V2_E2_TR.md
?? cnn_pipeline/CNN_V4A_V2_E3_TR.md
?? cnn_pipeline/CNN_V4A_V2_E4_TR.md
?? cnn_pipeline/ML_CLOSURE_V2_TR.md
?? cnn_pipeline/compare_e0_e1.py
?? cnn_pipeline/compare_e2.py
?? cnn_pipeline/compare_v2_e1.py
?? cnn_pipeline/compare_v4a_locked.py
?? cnn_pipeline/data_external/
?? cnn_pipeline/docs/STAGE2_KICKOFF_MANIFEST.md
?? cnn_pipeline/evaluate_v2_e0.py
?? cnn_pipeline/evaluate_v2_e1.py
?? cnn_pipeline/evaluate_v2_e2.py
?? cnn_pipeline/evaluate_v2_e3.py
?? cnn_pipeline/evaluate_v2_e4.py
?? cnn_pipeline/evaluate_v4a_locked.py
?? cnn_pipeline/final_prune.py
?? cnn_pipeline/final_ptq.py
?? cnn_pipeline/final_results.py
?? cnn_pipeline/final_v2.py
?? cnn_pipeline/freeze_v4a.py
?? cnn_pipeline/mnist_full_history.json
?? cnn_pipeline/mnist_full_test_metrics.json
?? cnn_pipeline/prune_v4a.py
?? cnn_pipeline/ptq_v4a.py
?? cnn_pipeline/repro_v1/
?? cnn_pipeline/tests/test_e0_e1.py
?? cnn_pipeline/tests/test_e2.py
?? cnn_pipeline/tests/test_final_v2.py
?? cnn_pipeline/tests/test_prune_v4a.py
?? cnn_pipeline/tests/test_ptq_v4a.py
?? cnn_pipeline/tests/test_v2_e0.py
?? cnn_pipeline/tests/test_v2_e1.py
?? cnn_pipeline/tests/test_v2_e2.py
?? cnn_pipeline/tests/test_v2_e3.py
?? cnn_pipeline/tests/test_v2_e4.py
?? cnn_pipeline/tests/test_v4.py
?? cnn_pipeline/tests/test_v4a_locked.py
?? cnn_pipeline/train_e0_e1.py
?? cnn_pipeline/train_v2_e0.py
?? cnn_pipeline/train_v2_e1.py
?? cnn_pipeline/train_v2_e2.py
?? cnn_pipeline/train_v2_e3.py
?? cnn_pipeline/train_v2_e4.py
?? cnn_pipeline/train_v4.py
?? cnn_pipeline/v2_acquire.py
?? cnn_pipeline/v2_e1_external.py
?? cnn_pipeline/v2_e1_review.py
?? cnn_pipeline/v2_gbif.py
?? cnn_pipeline/v2_groups.py
?? cnn_pipeline/v2_review.py
?? cnn_pipeline/v2_screen.py
?? cnn_pipeline/v4a_seed123_v1.json
?? cnn_pipeline/v4b_seed123_v2_candidate_v1.json
?? fpga/sim/build_v3_conv3/
?? fpga/sim/build_v3_fc/
?? fpga/sim/build_v3_fc_final/
?? fpga/sim/build_v3_fc_regression/
## stage2-rtl-verified...origin/stage2-rtl-verified
?? "how --no-patch stage2-rtl-verified-20261210"
?? stage2-locked-test-evaluation.tar.gz
?? stage2-locked-test-evaluation/
?? stage2-preprocessing-evidence/
?? stage2-task6c-evidence/
?? stage2-task6d-evidence/
?? stage2-technical-report/
?? stage2-windows-portability-evidence/
worktree <workspace>/OpenSource-Grad-Project
HEAD 5c69c0a34b624582b8ea725df47542242d57068a
branch refs/heads/integration/ml-rtl-2026-10-09

worktree <workspace>/OpenSource-Grad-Project-stage2
HEAD a0d76bfddb854877d9c4f4a94ee64dde47fed7d4
branch refs/heads/stage2-rtl-verified


```
