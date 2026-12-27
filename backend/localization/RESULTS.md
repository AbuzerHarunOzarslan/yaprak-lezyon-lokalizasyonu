# Lezyon lokalizasyonu — değerlendirme sonuçları (Aşama 2)

Tarih: 2026-11-20. Betik: `python -m localization.eval_dice`. Ham sonuçlar: `outputs/eval_val.json`, `outputs/eval_test.json`, `outputs/tune_val.json`.

## 1. Veri
- **Kaynak:** PlantSeg (Wei vd., 2025; Zenodo DOI 10.5281/zenodo.17719108; CC BY-NC 4.0). Uzmanlarca piksel düzeyinde maskelenmiş, gerçek ortamda çekilmiş hastalık görselleri.
  1 GB'lık ZIP indirilmedi; `fetch_plantseg.py` yalnızca gereken dosyaları HTTP Range ile okudu.
- **Kapsam:** modelimizin 38 sınıfıyla örtüşen 20 hastalık. Her sınıfta, sıralı dosya adlarına göre ilk görseller alındı:
  - **val:** 78 görsel (sınıf başına ≤ 4). Yalnızca parametre ayarı için kullanıldı.
  - **test:** 153 görsel (sınıf başına ≤ 8). Yalnızca nihai ölçüm için; ayarlamada hiç kullanılmadı.
- **Yaprak alt kümesi:** meyve görselleri ve bir kolaj, yaprak modelinin kapsamı dışında olduğu için gözle işaretlendi (`exclude.json`: val 17, test 29). Sonuçlar hem tüm set hem de "yalnız yaprak" alt kümesi için verildi.
- **Ölçek:** görüntüler ve maskeler, uygulamadaki ön işlemeyle aynı çözünürlükte (en uzun kenar ≤ 512 px) karşılaştırıldı.
- **Yöntemler:**
  - `classic_*`: klasik lezyon maskesi.
  - `cam_only`: (CAM > 0,4) ∩ yaprak maskesi.
  - `combined_pixel` / `combined_component`: klasik `lab` maskesinin CAM ile kapılanmış hâli.

  Model emin olarak "sağlıklı" dediğinde CAM'li yöntemler lezyon çizmiyor.

## 2. Parametre seçimi (val)
Izgara: renk alt sınırı {8, 12, 16} × b\*-ağırlığı {0,25; 0,5} × CAM eşiği {0,2; 0,3; 0,4; 0,5}.
- **Seçilen:** alt sınır 8, b\* 0,5, CAM eşiği 0,4, piksel kesişimi.
- **İlk görsel tercih** (12 / 0,25), PlantVillage panellerinde daha temiz görünüyordu ama val Dice'i 0,346'da kaldı; seçilen ayarla 0,379.
- **"Sağlıklı" tahmininde lezyonları her zaman sıfırlamak** val Dice'ini 0,339'a düşürdü. Model hastalıklı yaprakların 10/61'ine "sağlıklı" dedi ve bunların 9'unda emin değildi. Bu yüzden lezyonlar yalnızca model emin olarak "sağlıklı" dediğinde bastırılıyor.
- **Val'de denenen ama alınmayan ek kurallar:**
  - beyazımsı örtü kuralı: 0,375;
  - koyu nekroz kuralı: 0,373;
  - Lab ∪ HSV birleşimi: 0,391. Kazanç küçük olduğu ve yöntemi karmaşıklaştıracağı için alınmadı.

## 3. Sonuçlar — TEST seti (nihai)

**Yalnız yaprak görselleri (n = 124)**

| Yöntem | Dice (ort.) | IoU (ort.) | Piksel doğr. | Dice (havuz) | Süre (ms)* |
|---|---|---|---|---|---|
| Klasik — Lab + Otsu (`classic_lab`) | 0,336 | 0,226 | 0,747 | 0,371 | 25 |
| Klasik — HSV eşikleri | 0,284 | 0,188 | 0,774 | 0,340 | 20 |
| Klasik — k-means (a\*b\*) | 0,271 | 0,177 | 0,660 | 0,306 | 58 |
| Yalnız CAM | 0,295 | 0,199 | 0,436 | 0,353 | 32 |
| **Birleşik (bileşen kapılama)** | **0,345** | **0,235** | 0,772 | **0,387** | 51 |
| Birleşik (piksel kesişimi, varsayılan) | 0,344 | 0,233 | 0,775 | 0,384 | 52 |

**Tüm görseller (n = 153):** classic_lab 0,326 · cam_only 0,258 · birleşik (bileşen) 0,322 · birleşik (piksel) 0,322 (ortalama Dice).

\* Masaüstü CPU, Python. Süreler yaprak maskesi, lezyon maskesi ve model + CAM toplamıdır. Telefon ölçümü Aşama 3 notlarında.

**Sınıf bazında Dice (test, yalnız yaprak)**

| Sınıf | n | Klasik | Yalnız CAM | Birleşik |
|---|---|---|---|---|
| apple_rust | 6 | 0,39 | 0,38 | 0,43 |
| apple_scab | 4 | 0,23 | 0,24 | 0,23 |
| bell_pepper_bacterial_spot | 7 | 0,30 | 0,14 | 0,37 |
| cherry_powdery_mildew | 6 | 0,23 | 0,29 | 0,23 |
| corn_gray_leaf_spot | 7 | 0,38 | 0,46 | 0,37 |
| corn_northern_leaf_blight | 8 | 0,51 | 0,24 | 0,48 |
| corn_rust | 8 | 0,39 | 0,38 | 0,40 |
| potato_early_blight | 8 | 0,41 | 0,20 | 0,42 |
| potato_late_blight | 8 | 0,36 | 0,12 | 0,38 |
| squash_powdery_mildew | 8 | 0,19 | 0,58 | 0,19 |
| strawberry_leaf_scorch | 3 | 0,41 | 0,40 | 0,41 |
| tomato_bacterial_leaf_spot | 6 | 0,20 | 0,21 | 0,19 |
| tomato_early_blight | 7 | 0,32 | 0,14 | 0,33 |
| tomato_late_blight | 6 | 0,38 | 0,15 | 0,38 |
| tomato_leaf_mold | 8 | 0,53 | 0,42 | 0,55 |
| tomato_mosaic_virus | 8 | 0,27 | 0,38 | 0,26 |
| tomato_septoria_leaf_spot | 7 | 0,35 | 0,28 | 0,37 |
| tomato_yellow_leaf_curl_virus | 8 | 0,20 | 0,33 | 0,19 |
| apple_black_rot | 1 | 0,00 | 0,00 | 0,00 |

Val (yalnız yaprak, n = 61, final ayarlar): klasik 0,379 · CAM 0,306 · birleşik (piksel) 0,379 · birleşik (bileşen) 0,372.

## 4. Yorum
- **Hedef (Dice ≥ 0,70) bu sette KARŞILANMADI.** En iyi yöntem test setinde ortalama 0,345 (havuzlanmış 0,387). PlantSeg zor bir set:
  - görseller sahada çekilmiş, karede çok sayıda yaprak, gövde ve meyve var;
  - görüntüde yazı/filigran olabiliyor;
  - etiketleme kuralları farklı: külleme ve virüs hastalıklarında yaprağın tamamı maskelenmiş.
- **Klasik ve CAM birbirini tamamlıyor:**
  - Renkle ayrılabilen lekelerde (yaprak küfü, kuzey yaprak yanıklığı, erken/geç yanıklık, bakteriyel leke) klasik yöntem belirgin biçimde daha iyi.
  - Renk değişimi zayıf ya da beyazımsı olan hastalıklarda (kabak küllemesi 0,58'e karşı 0,19; mozaik ve sarı yaprak kıvırcıklığı virüsleri) yalnız CAM daha iyi.
  - Birleşik yöntem ortalamada en yüksek değeri veriyor ama farkı küçük (+0,009, n = 124). Bu fark istatistiksel olarak anlamlı kabul edilmemeli.
- **CAM'in asıl katkısı hassasiyette (precision):** düz arka planlı yapraklarda gölge ve kenar artıklarını eliyor (örnek paneller `outputs/`). PlantSeg'deki asıl hata ise kaçırılan lezyonlar; ortalama duyarlılık ≈ 0,3.
- **Sınıflandırıcı** test setindeki hastalıklı görsellerin 44/153'üne "sağlıklı" dedi. Modelin gerçek ortam doğruluğu sınırlı (PlantDoc'ta %47). Yalnızca emin "sağlıklı" tahmininde lezyon bastırmak bu yüzden önemli.
- **Sağlıklı yapraklarda yanlış pozitif** (örnek görseller, `outputs/summary.json`):
  - PlantVillage'daki 3 sağlıklı yaprakta birleşik şiddet %0 (klasik ham sonuç %0–4,1).
  - PlantDoc'taki sağlıklı domatesin "sağlıklı" tahmini belirsizdi; %7,8 gösterildi.
  - PlantDoc'taki sağlıklı elma "biber" olarak tahmin edildi; %12,1.

## 5. Elle maskeleme ile ek değerlendirme (hazır, isteğe bağlı)
Uygulamanın gerçek kullanımı (tek yaprak, yakın çekim) için kendi fotoğraflarınla ölçüm:
1. Fotoğrafları `eval/manual/json/` klasörüne koy ve LabelMe ile poligon çiz. Lezyonlara `lezyon`, isteğe bağlı olarak yaprağın tamamına `yaprak` etiketi ver (yaprak etiketi şiddet hatası ölçümünü açar).
2. `python -m localization.labelme_to_mask --input localization/eval/manual/json --out localization/eval/manual --copy-images`
3. `python -m localization.eval_dice --data localization/eval/manual --out localization/outputs/eval_manual.json`

0,70 hedefi bu tür, uygulamanın kullanım koşuluna yakın görsellerde yeniden sınanmalı. PlantSeg sonuçları zor saha koşulları için bir alt sınır olarak raporlanabilir.

## 6. Mobil entegrasyon (Aşama 3) doğrulamaları
- **Sınıflandırmanın korunması:** iki çıkışlı ONNX'in `probabilities` çıktısı, eski üretim modeliyle 257 görselde birebir aynı (en büyük fark 0,0). Sınıf ve belirsizlik kararları da aynı. `features` çıktısının PyTorch'a göre en büyük farkı 1,5e-5, CAM farkı 2,2e-6 (`export_cam_onnx.py`, `metadata.json → camExport`).
- **TypeScript ↔ Python eşitliği** (`tests/lesion-localization.test.cjs`, 3 gerçek fotoğraf, 256 px):
  - yaprak maskesi IoU ≥ 0,999, lezyon maskesi IoU ≥ 0,979;
  - şiddet farkı ≤ 0,07 puan;
  - CAM farkı < 1e-6.
- **Süre:** masaüstü Node.js'te 256 px fotoğraf için tam boru hattı (medyan, Lab, maskeler, CAM, birleştirme, çizim yolları) 40–130 ms.
  - Telefonda (Hermes) daha yavaş olacaktır; gerçek süre sonuç ekranında "Bölge analizi … ms" olarak görünüyor ve fotoğrafın 256 px'te çözülmesini de içeriyor.
  - **Telefon ölçümü henüz yapılmadı.**

## Final ölçümü (2026-12-23, `final/`)
Yöntem ve parametreler değişmedi. Birleşik (piksel) yöntem, ortalama Dice:
- ATLDSD test, hastalık başına 60 görsel: elma pası **0,747** (%95 GA 0,699–0,787), gri leke 0,343, Alternaria 0,212, kahverengi leke 0,045. Dördünün ortalaması 0,337.
- PlantSeg tek yaprak alt kümesi: test 0,410 (48), test+val 0,432 (75).
- ATLDSD sağlıklı elma yaprağı: 86/100 yanlış alarm; güvenle sağlıklı tahminde 0/14.
- `final/improved.py` (v2) geliştirme setinde mevcut sürümü geçmedi (0,310 / 0,325), kullanılmıyor.

Tekrar üretmek için: ATLDSD.rar (doi 10.11922/sciencedb.01627, CC BY-NC-SA 4.0) açılır, sonra `python -m localization.final.prepare_atldsd <klasör>` ve `python -m localization.final.eval_atldsd dice rust|gray|alternaria|brown` ya da `healthy <klasör>`.

### Yanlış alarm düzeltmesi (`tentative`)
En olası sınıf sağlıklı ama emin değilse bölgeler yalnızca kullanıcı isteyince gösterilir. Kural geliştirme görsellerinde seçildi (`final/rules_dev.py`: yanlış alarm 67/80 → 17/80). Test: ATLDSD sağlıklı 86/100 → 15/100, PlantVillage+PlantDoc 11/46 → 5/46. Pas testinde 11/60 görsel ilk ekranda gizli; doğrudan gösterilen 49'da Dice 0,766, gizlenenler 0 sayılırsa 0,626.

### YOLO11n-seg karşılaştırması (2026-12-27)
ATLDSD geliştirme bloklarıyla eğitildi (573 eğitim, 123 doğrulama; en iyi epoch 47, güven eşiği 0,15 doğrulamada seçildi). Test Dice: pas 0,915, gri leke 0,780, Alternaria 0,760, kahverengi leke 0,509 (dördü 0,741; hibrit 0,337); PlantSeg 124 görsel 0,160 (hibrit 0,344; fark 0,184, %95 GA 0,139–0,230). Sağlıklı yanlış alarm 8/100 ve 17/46.
Çalıştırma: `python -m localization.final.yolo_data <ATLDSD klasörü>`, `python localization/final/yolo_train.py`, `yolo_eval.py`, `yolo_figs.py` (Ultralytics 8.4.262, AGPL-3.0).

## Yaprak indeksi: a* ve Excess Green (2026-12-27)

`python -m localization.final.exg_eval`. Lezyon adımı aynı (Lab), yalnızca yaprak indeksi değişti. Dice a* / ExG: PlantSeg 0,336 / 0,135; pas 0,781 / 0,714; gri leke 0,338 / 0,404; Alternaria 0,204 / 0,298; kahverengi 0,048 / 0,038; dört hastalık 0,343 / 0,364. Saha kaybı nedeniyle a* korundu.
