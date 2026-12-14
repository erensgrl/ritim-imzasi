# Ritim İmzası

Siamese LSTM ile tuş dinamiklerine dayalı kimlik doğrulama ve taklit saldırılarına karşı dayanıklılık analizi. Derin Öğrenme dersi dönem projesi.

## Ekip

| Kişi | Rol | Görevler |
| --- | --- | --- |
| Ahmet | Proje mimarı, değerlendirme, model eğitimi, entegrasyon | A1–A8 |
| Ayberk | Model altyapısı | B1–B7 |
| Eren | Saldırı ve uygulama | C1–C6 |

Görev tanımları ve bağlayıcı teknik sözleşme proje belgesindedir: <PROJE BELGESİ BAĞLANTISI>

## Kurulum

PyTorch sürümü: **<A1'de belirlenecek, örn. 2.15.0>** — herkes bu sürümü kurar.

```bash
git clone <repo-adresi> ritim-imzasi && cd ritim-imzasi
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch: CPU
pip install torch==<SÜRÜM> --index-url https://download.pytorch.org/whl/cpu
# PyTorch: GPU (yalnızca eğitim bilgisayarı) -> pytorch.org/get-started seçicisindeki CUDA komutu

pip install -r requirements.txt
python -m scripts.download_cmu
python -m scripts.make_splits        # splits.json zaten repodaysa gerekmez
pytest
```

## Komutlar

| Komut | Ne yapar |
| --- | --- |
| `python -m scripts.download_cmu` | CMU verisini indirir, MD5'i doğrular |
| `python -m scripts.preprocess` | `cmu.npz` ve `norm_stats.json` üretir |
| `python -m src.eval.protocol --config <yaml> --split val` | Bir yöntemi değerlendirir |
| `python -m src.train --config <yaml>` | Siamese modeli eğitir |
| `python -m src.attacks.make_attacks --attack stat --split test` | Sahte örnek üretir |
| `python -m collector.app` | Tuş kaydedici (`http://127.0.0.1:5000`) |
| `python -m demo.app` | Canlı demo (`http://127.0.0.1:5001`) |
| `python -m scripts.run_all` | Her şeyi baştan üretir |

## Değerlendirme protokolü

- 51 CMU kullanıcısı tohum 42 ile 35 eğitim / 5 doğrulama / 11 test olarak bölünür (`splits/splits.json`).
- Doğrulama ve test kullanıcılarında her hedef için:
  - kayıt: oturum 1, tekrar 1–10;
  - sızan örnekler (yalnızca saldırgan): oturum 2, tekrar 1–10;
  - gerçek test: oturum 5–8;
  - zero-effort sahte: aynı bölmedeki diğer kullanıcıların oturum 1, tekrar 1–5 örnekleri.
- Ana metrik havuzlanmış EER'dir. Eşik doğrulama kümesinde seçilir ve testte değiştirilmez. Test kümesi model seçiminden sonra bir kez çalıştırılır.

## Katkı kuralları

- `main` dalına doğrudan push yok; her görev kendi dalında (`<kişi>/<görev>-<kısa-ad>`, örn. `b/B3-baselines`).
- Commit ve PR başlığı: `<görev>: <İngilizce açıklama>`.
- PR'dan önce: `ruff format .`, `ruff check .`, `pytest`.
- Sözleşmede olmayan bir karar gerekiyorsa `contract` etiketli Issue açılır.
