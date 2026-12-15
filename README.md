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
## Değerlendirme protokolü

Bütün deneyler `splits/splits.json` dosyasındaki tek bölmeyi kullanır. Dosya
`python -m scripts.make_splits` ile üretilir ve git'te tutulur.

- **Kullanıcı bölmesi:** 51 CMU kullanıcısı tohum 42 ile karıştırılır: 35 eğitim / 5 doğrulama / 11 test.
  Eğitim kullanıcılarının 400 örneğinin hepsi eğitime girer.
- **Normalizasyon:** İstatistikler yalnızca CMU eğitim kullanıcılarından hesaplanır.

Doğrulama ve test kullanıcılarında her hedef için kümeler şöyledir:

| Küme | Kaynak | Hedef başına adet |
| --- | --- | --- |
| Kayıt | Oturum 1, tekrar 51–k (varsayılan k = 10) | 10 |
| Sızan örnekler (yalnızca saldırgan görür) | Oturum 2, tekrar 1–10 | 10 |
| Gerçek test örnekleri | Oturum 5–8, tüm tekrarlar | 200 |
| Zero-effort sahte | Aynı bölmedeki diğer kullanıcılar, oturum 1; doğrulamada tekrar 1–50, testte tekrar 1–5 | Doğrulama: 200, test: 50 |
| Sentetik sahte | Sızan örneklerden üretilir | Saldırı türü başına 50 |

Oturum 3–4 bilerek kullanılmaz; kayıt ile test arasında zaman boşluğu bırakır.

- **Toplanan veri:** Ekip üyelerinde (u01–u03) tekrar 1–10 kayıt, 11–20 sızan, 21–30 gerçek
  testtir. Zero-effort örnekleri, diğer katılımcıların tekrar 1–5 örnekleridir. Gönüllüler 10 tekrar
  yazar; bunların yalnızca 1–5. tekrarları kullanılır.
- **Eşik:** τ, doğrulama kullanıcılarında EER noktasında seçilir. Testte değiştirilmeden kullanılır.
- **Metrikler:** Ana metrik havuzlanmış (pooled) EER'dir. İkincil metrikler: kullanıcı başına EER
  ortalaması ± standart sapma, AUC, τ'daki FAR/FRR ve saldırı türü başına ASR. Doğruluk ana metrik
  değildir, çünkü sınıflar dengesizdir ve doğruluk eşiğe bağlıdır.
- **Test kümesi:** K2'den önce hiç çalıştırılmaz. K2'den sonra her koşu için bir kez çalıştırılır.
  Test sonucuna göre hiçbir seçim yapılmaz.

## Çalışma kuralları

Teknik sözleşme bağlayıcıdır: dosya yolları, adlar, imzalar ve formatlar sözleşmedeki gibidir.

- Dal adı `<kişi>/<görev>-<kısa-ad>` (ör. `b/B3-baselines`), commit ve PR başlığı
  `<görev>: <İngilizce açıklama>`.
- `main` dalına doğrudan push yapılmaz; her değişiklik PR ile gelir ve PR şablonu doldurulur.
- PR açmadan önce `ruff format .`, `ruff check .` ve `pytest` temiz olmalı. CI aynı kontrolleri
  çalıştırır; kırmızı PR birleştirilmez.
- Her komut repo kökünden `python -m <modül>` biçiminde çalışır; `.sh` dosyası yazılmaz.
