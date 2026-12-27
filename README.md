# Yaprak hastalığı nerede?

Bitki yaprağındaki hastalıklı bölgeleri görüntü işleme ve sınıf aktivasyon haritasıyla (CAM) bulan, etkilenen alanı yüzde olarak veren ve telefonda çalışan yöntem. YZM209 Sayısal Görüntü İşleme dersinin projesidir ve Akıllı Saksı mobil uygulamasında kullanılır.

![Yöntemin akışı](backend/localization/final/figures/method.png)

## Sonuçlar

Uzman maskeleriyle ölçülen ortalama Dice (1 = tam örtüşme):

| Test | Önerilen hibrit | YOLO11n-seg |
|---|---|---|
| Elma pası (60 görsel) | 0,747 | **0,915** |
| Dört elma hastalığı (240) | 0,337 | **0,741** |
| PlantSeg, saha görselleri (124) | **0,344** | 0,160 |

YOLO11n-seg, 573 elma görseliyle (493'ü maskeli) eğitildi ve elmada belirgin biçimde daha başarılı. Hibrit yöntem lezyon maskesi istemiyor ve eğitim alanı dışındaki görsellerde daha az bozuluyor. Küçük lekelerde ve karmaşık arka planda ise yetersiz kalıyor. Ayrıntılar: [RESULTS.md](backend/localization/RESULTS.md).

![Örnekler](backend/localization/final/figures/yolo_examples.png)

## Klasörler

| Yol | İçerik |
|---|---|
| `backend/localization/` | Bölütleme, CAM, birleştirme, testler ve ölçüm betikleri (Python) |
| `backend/localization/final/` | Final raporundaki ölçümler ve YOLO11n-seg karşılaştırması |
| `akilli-saksi-app/lib/lesionLocalization.ts` | Yöntemin telefonda çalışan sürümü (TypeScript, ek native kütüphane yok) |
| `akilli-saksi-app/components/LesionOverlay.tsx` | Kontur, kutu ve ısı haritası çizimi (uygulamanın içinde çalışır) |

Uygulamanın tamamı bu depoda değildir.

## Çalıştırma

Python (Windows, `backend` klasöründe):

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m unittest localization.test_localization
```

Bölütlemeyi kendi fotoğraflarınızda denemek için:

```
.venv\Scripts\python -m localization.lesion_segmentation --help
```

Telefondaki kodun testleri (Node.js 22.18 veya üstü, `akilli-saksi-app` klasöründe):

```
npm test
```

CAM kullanan Python komutları PyTorch ağırlığını (`backend/best_model.pth`) ister. Bu dosya depoda yoktur ve onu gerektiren test atlanır. Aynı modelin telefondaki ONNX sürümü `akilli-saksi-app/assets/models/` içindedir.

Ölçümleri yinelemek için veri setlerini kaynağından indirin, sonra [RESULTS.md](backend/localization/RESULTS.md) içindeki komutları kullanın.

## Veri ve lisanslar

Ham veri setleri depoda yoktur. Şekillerde şu setlerden örnek görseller kullanıldı:

- **ATLDSD** (Feng ve Chao, 2022), CC BY-NC-SA 4.0, doi: 10.11922/sciencedb.01627. Üzerine kontur çizildi.
- **PlantDoc** (Singh vd., 2020), CC BY 4.0. Üzerine kontur çizildi.
- **PlantVillage** (Mohanty vd., 2016), [kaynak depo](https://github.com/spMohanty/PlantVillage-Dataset).

PlantSeg (Wei vd., 2026), CC BY-NC 4.0, yalnızca ölçümde kullanıldı. Karşılaştırmadaki Ultralytics YOLO11, AGPL-3.0 lisanslıdır; paket ve ağırlıkları depoda yoktur.

ATLDSD görselleri içeren şekiller aynı lisansla (CC BY-NC-SA 4.0) paylaşılmaktadır.
