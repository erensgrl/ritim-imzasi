# Ritim İmzası — Canlı Demo

## Başlatma (tek komut)

Repo kökünde, sanal ortam açıkken:

```
python -m demo.app
```

Tarayıcıda `http://127.0.0.1:5001` adresini açın. İnternet gerekmez.

Gerekenler: `results/runs/lstm_best/` (model), `demo/threshold.json` (eşik) ve PyTorch CPU kurulumu.

## Demo senaryosu

1. **Kayıt:** Bir ekip üyesi adını yazar, "Kayda başla"ya basar ve parolayı 10 kez yazar.
2. **Giriş:** Aynı kişi bir kez yazar → KABUL beklenir.
3. **Giriş:** Diğer üye aynı kullanıcı seçiliyken kendi stiliyle yazar → RED beklenir.
4. **Taklit:** "Hedefin ritmini oynat" ile ritim izlenir, ardından "Taklit et" ile denenir; skor gösterilir.

Adlar ve şablonlar yalnızca bellekte tutulur, hiçbir dosyaya yazılmaz; uygulama kapanınca silinir.

## Model hazır değilken (yalnızca geliştirme)

`DemoModel` (B7) gelmeden arayüzü denemek için yerel sahte model:

```
set DEMO_FAKE=1          (Windows)   |   export DEMO_FAKE=1   (Mac/Linux)
python -m demo.app
```

`demo/fake_model.py` PR'a girmez.
