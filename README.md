# Ritim İmzası

Siamese LSTM ile tuş dinamiklerine dayalı kimlik doğrulama ve taklit saldırılarına karşı
dayanıklılık analizi. Derin Öğrenme dönem projesi.

> Bu README A1 iskeletidir; tam dokümantasyon A7'de yazılır.

## Ortam

- **Python:** 3.11.x, `venv` + `pip` (conda kullanılmaz).
- **PyTorch:** `2.15.0` — herkes bu sürümü kurar. `requirements.txt` içinde değildir, ayrı kurulur.
- **Diğer paketler:** `requirements.txt` içinde tam sürümleriyle sabitlenmiştir.
  Resmî dondurma Windows 11 üzerindeki WSL2 Ubuntu'da `python -m scripts.freeze_requirements`
  ile yapılır. Listeye paket eklemek Ahmet'in onayını ister.

## Kurulum (repo kökünde)

```bash
git clone <repo-adresi> ritim-imzasi && cd ritim-imzasi
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# PyTorch 2.15.0, CPU:
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
# GPU'lu bilgisayar: pytorch.org/get-started sayfasındaki seçiciden kurulu CUDA sürümüne
# uygun komutu al ve sürümü 2.15.0 olarak sabitle.

pip install -r requirements.txt
python -m scripts.download_cmu       # CMU CSV'sini indirir, MD5'i doğrular
pytest
```

## Çalışma kuralları

Teknik sözleşme bağlayıcıdır: dosya yolları, adlar, imzalar ve formatlar sözleşmedeki gibidir.

- Dal adı `<kişi>/<görev>-<kısa-ad>` (ör. `b/B3-baselines`), commit ve PR başlığı
  `<görev>: <İngilizce açıklama>`.
- `main` dalına doğrudan push yapılmaz; her değişiklik PR ile gelir ve PR şablonu doldurulur.
- PR açmadan önce `ruff format .`, `ruff check .` ve `pytest` temiz olmalı. CI aynı kontrolleri
  çalıştırır; kırmızı PR birleştirilmez.
- Her komut repo kökünden `python -m <modül>` biçiminde çalışır; `.sh` dosyası yazılmaz.
