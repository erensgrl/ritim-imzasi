# CMU Veri Seti Özeti (B2)

Aşağıdaki özet, `data/processed/cmu.npz` ve `data/processed/norm_stats.json` dosyalarından üretilen CMU Keystroke Dynamics Benchmark veri setinin temel istatistiklerini gösterir.

| Özellik | Değer |
| --- | --- |
| Kullanıcı sayısı | 51 |
| Oturum × tekrar | 8 oturum × 50 tekrar |
| Toplam örnek | 20.400 |
| Özellik sayısı | 31 zamanlama özelliği (`(11, 3)` standart dizi) |
| Kullanıcı başına örnek | 400 (tam dengeli) |
| Eğitim / Doğrulama / Test bölmesi | 35 / 5 / 11 kullanıcı (`splits/splits.json`) |
| Normalizasyon kırpma oranı (`\|z\| >= 5,0`) | %0,2546 |