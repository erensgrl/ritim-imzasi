# Ritim İmzası — Canlı Demo

## Başlatma (tek komut)

Repo kökünde, sanal ortam açıkken:

```
python -m demo.app
```

Tarayıcıda `http://127.0.0.1:5001` adresini açın. İnternet gerekmez; sayfanın bütün dosyaları `demo/static/` altındadır.

Gerekenler: `results/runs/lstm_best/model.pt` (model), `demo/threshold.json` (eşik) ve PyTorch CPU kurulumu. Eşik dosyası yoksa önce şunu çalıştırın:

```
python -m scripts.make_demo_threshold
```

## Demo senaryosu

1. **Kayıt:** Bir ekip üyesi adını yazar, "Kayda başla"ya basar ve parolayı 10 kez yazar (`.tie5Roanl` ve Enter).
2. **Giriş:** Aynı kişi bir kez yazar. KABUL beklenir.
3. **Giriş:** Diğer üye aynı kullanıcı seçiliyken kendi stiliyle yazar. RED beklenir.
4. **Taklit:** "Hedefin ritmini oynat" ile hedefin ortalama ritmi klavyede (isterseniz sesle) gösterilir, ardından "Taklit et" ile denenir. Skor ve eşik ekranda görünür.
5. Bir şey ters giderse yedek videoya geçilir.

Hatalı bir denemede (silme tuşu, yanlış tuş, eksik tuş) sayfa nedeni Türkçe yazar ve aynı denemeyi yeniden ister.

## Eşik

Eşik, `lstm_best`'in CMU doğrulama kullanıcılarındaki EER eşiğidir (sözleşme 9.17). Sayfanın altında yazar. Tarayıcıda ve farklı klavyede yazılan örneklere iyi taşınmayabilir; bu, rapor ve slaytta sınırlılık olarak belirtilir.

## Gizlilik

Adlar ve şablonlar yalnızca bellekte tutulur, hiçbir dosyaya yazılmaz; uygulama kapanınca silinir.