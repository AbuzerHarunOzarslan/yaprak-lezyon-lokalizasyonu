# Lezyon lokalizasyonu (klasik görüntü işleme + CAM)

Hastalığın yaprakta nerede olduğunu gösterir ve etkilenen alanı yüzde olarak ölçer. Telefondaki sürümü `akilli-saksi-app/lib/lesionLocalization.ts`.

| Dosya | İş |
|---|---|
| `lesion_segmentation.py` | Klasik bölütleme (Lab + Otsu, morfoloji, bağlantılı bileşenler); CLI |
| `cam.py` | Gradyansız CAM ve Grad-CAM |
| `combine.py` | Birleştirme ve panel PNG'leri; CLI |
| `eval_dice.py` | IoU / Dice / piksel doğruluğu / süre, val üzerinde parametre ızgarası |
| `labelme_to_mask.py` | LabelMe JSON → maske |
| `fetch_samples.py`, `fetch_plantseg.py` | Örnek ve değerlendirme verisini indirir (PlantSeg için yalnızca gereken dosyalar, HTTP Range ile) |
| `export_cam_onnx.py` | İki çıkışlı ONNX, CAM ağırlıkları ve uygulama test fixture'ları |
| `final/` | Final raporundaki ölçümler, YOLO11n-seg karşılaştırması, ham sonuçlar ve şekiller |
| `RESULTS.md` | Bütün sonuçlar |

Komutlar `backend/` klasöründen çalıştırılır:
```
.venv\Scripts\python -m unittest localization.test_localization
.venv\Scripts\python -m localization.combine --input localization/samples --out localization/outputs
.venv\Scripts\python -m localization.eval_dice --data localization/eval/plantseg_test --out localization/outputs/eval_test.json
.venv-export\Scripts\python -m localization.export_cam_onnx --dry-run
```

`.venv` Python 3.15 kullanıyor ve onnxruntime'ın bu sürüm için paketi yok. ONNX dışa aktarımı bu yüzden `.venv-export` (Python 3.12, `requirements-export.txt`) ile yapılır.
