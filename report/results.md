# Sonuçlar ve Dayanıklılık Analizi (A6)

Bu dosyadaki her sayı `report/tables/` altındaki bir tablodan ya da `results/runs/<run_id>/metrics_test.json` dosyasından alınmıştır. Tablolar `results/runs/` altındaki koşulardan `scripts/collect_results.py` ve `scripts/analyze_users.py` ile üretilir; elle girilmiş sayı yoktur. Test kümesi (11 kullanıcı) her koşu için yalnız bir kez, K2'den sonra çalıştırılmıştır.

> **Durum:** CMU üzerindeki bütün analizler tamam. Toplanan veriye bağlı kısımlar (insan taklidi, toplanan veride EER, 4. soru, demo eşiği) `data/collected/collected.npz` gelince aynı betiklerle eklenecek. GAN sahtesi (C5) bonus olduğu için yalnız üretilirse tabloya girer.

## 1. Ana sonuç: zero-effort doğrulama (test)

Kaynak: `tables/baselines.md`, `tables/ablation.md`, `tables/paired.md`.

| Yöntem | Val EER | Test EER | Test AUC |
| --- | --- | --- | --- |
| Manhattan (ölçekli) | 0,233 | 0,114 | 0,952 |
| Mahalanobis | 0,237 | 0,158 | 0,918 |
| OCSVM | 0,253 | 0,144 | 0,917 |
| Siamese LSTM (`lstm_best`) | 0,113 | 0,142 | 0,935 |

- Doğrulamada Siamese LSTM baseline'ların yaklaşık yarısı kadar hata yaptı (0,113 ve 0,233). Testte bu sıra korunmadı: Manhattan 0,114 ile en iyi, LSTM 0,142.
- Eşleştirilmiş bootstrap (kullanıcılar yerine koyarak yeniden örneklenir, 2000 tekrar), LSTM − Manhattan farkı için %95 güven aralığını **[−0,027; +0,091]** buldu. Aralık sıfırı içeriyor ve kullanıcı bazında LSTM 4, Manhattan 6 kullanıcıda daha iyi (1 eşit; Wilcoxon p = 0,375). LSTM'in Mahalanobis ve OCSVM'e karşı farkları da sıfıra yakın ve anlamlı değil.
- **Yorum:** 11 test kullanıcısıyla Siamese LSTM ile en iyi baseline arasında istatistiksel olarak ayırt edilebilir bir fark yok. Doğrulamadaki büyük üstünlük, 5 kullanıcılık doğrulama kümesinde model seçimi yapılmasından kaynaklanan iyimser bir tahmin (seçim yanlılığı). Bu yüzden rapor "LSTM baseline'lardan iyidir" demez; "benzer düzeyde ve sahte saldırıya karşı savunmayla güçlendirilebilir" der.
- Killourhy protokolünde Manhattan (ölçekli) kullanıcı başına EER ortalaması 0,096 ± 0,069 çıktı. Bu değer makaledeki 0,096 ± 0,069 ile uyumlu, yani değerlendirme hattımız doğru çalışıyor (makale değeri doğrulanmalı, A4).

### Ablasyon

Kaynak: `tables/ablation.md`, `tables/ablation_k.md`, `tables/paired.md`.

- **Kayıp fonksiyonu en önemli tasarım kararı.** Contrastive (test 0,227) ve batch-hard triplet (0,232), batch-all triplet'e (0,142) göre belirgin biçimde kötü. Batch-hard eğitimde çöktü (sözleşme 9.15).
- **Kodlayıcı:** GRU (0,149) LSTM'e çok yakın (fark +0,007, GA [−0,032; +0,053]). MLP doğrulamada LSTM'e eşitti (0,113) ama testte 0,194'e çıktı (fark +0,052, GA [−0,006; +0,120]). Sıralı kodlayıcılar yeni kullanıcılara daha iyi genelleşiyor gibi, ama aralık sıfırın hemen altından başladığı için bu bir eğilim, kanıt değil.
- **Kayıt boyutu k:** LSTM'in test EER'si k = 5, 10, 20 için 0,168, 0,142, 0,126. Kayıt arttıkça düzenli iyileşiyor. Manhattan için 0,089, 0,114, 0,117 ve monoton değil.

## 2. Sahte saldırıya dayanıklılık (A6, 1. ve 2. soru)

Kaynak: `tables/robustness.md`, `tables/paired.md`, `figures/robustness.png`. ASR, doğrulamada belirlenen EER eşiğinde kabul edilen sahte örneklerin oranıdır. "Sahte EER", gerçek örneklerle sahte örnekler arasındaki eşikten bağımsız EER'dir.

| Yöntem | Zero-effort EER | İst. sahte ASR | İst. sahte EER |
| --- | --- | --- | --- |
| Manhattan (ölçekli) | 0,114 | 0,573 | 0,304 |
| Mahalanobis | 0,158 | 0,460 | 0,298 |
| OCSVM | 0,144 | 0,684 | 0,404 |
| Siamese MLP | 0,194 | 0,571 | 0,397 |
| Siamese GRU | 0,149 | 0,698 | 0,352 |
| Siamese LSTM | 0,142 | 0,602 | 0,356 |
| Siamese LSTM + savunma | 0,189 | 0,556 | 0,258 |

**1. Hangi yöntem hangi saldırı seviyesinde çöküyor?** İstatistiksel sahte (sızan 10 örnekten üretilen) saldırı bile bütün yöntemleri ciddi biçimde zorluyor. Doğrulama eşiğinde sahtelerin %46–70'i kabul ediliyor ve savunmasız yöntemlerde sahte EER, zero-effort EER'nin yaklaşık 2–3 katı. En çok çöken yöntemler OCSVM (ASR 0,684, sahte EER 0,404) ve GRU (ASR 0,698). Savunmasız LSTM'in sahte EER'si (0,356) Manhattan'dan (0,304) kötü. Yani öğrenilen gömme uzayı, kullanıcının ortalamasına yakın sahteleri basit uzaklıktan daha kolay kabul ediyor. GAN ve insan taklidi seviyeleri veri gelince eklenecek.

**2. Savunma zero-effort EER'yi ne kadar bozuyor?**
- Kazanç: Savunma, sahte EER'yi 0,356'dan 0,258'e indirdi (fark −0,098, %95 GA [−0,171; −0,026]). Bu, tablodaki tek anlamlı farktır. Savunmalı LSTM, sahte EER'de bütün yöntemlerin en iyisi. Manhattan'a karşı farkı ise (−0,046, GA [−0,136; +0,051]) anlamlı değil.
- Bedel: Zero-effort EER 0,142'den 0,189'a çıktı (+0,047, GA [−0,014; +0,098]). Kullanıcıların 8'inde savunmalı model daha kötü, ama 11 kullanıcıyla bu fark anlamlı değil.
- Eşik sorunu: Savunmalı modelin doğrulama eşiği teste iyi taşınmadı. Bu eşikte test FAR 0,395 ve FRR 0,068; savunmasız LSTM'de 0,144 ve 0,142 (`metrics_test.json`, far ve frr). ASR'si (0,556) sahte EER'sinin önerdiği kadar düşük değil, çünkü eşik kabul tarafına kaymış. Gerçek kullanımda eşik, kullanıcının kendi verisiyle ayarlanmalı. Demo eşiğinin toplanan veriden hesaplanmasının nedeni de bu.
- Mahalanobis en düşük ASR'yi (0,460) verdi ama sahte EER'si (0,298) savunmalı LSTM'den kötü. ASR eşiğe çok duyarlı olduğu için yöntemleri sıralarken sahte EER daha güvenilir.

## 3. Hata analizi: en kötü kullanıcılar (A6, 3. soru)

Kaynak: `tables/per_user.md`, `tables/per_user_corr.md`. Kullanıcı içi değişkenlik, eğitim kullanıcılarıyla normalize edilmiş 31 özellikte ölçüldü. "İç std", oturum 5–8'deki gerçek örneklerin standart sapmasıdır. "Kayma", bu örneklerin ortalamasının kayıt ortalamasından uzaklığıdır.

**3. En kötü üç kullanıcı kimler, değişkenlikleri yüksek mi?** Siamese LSTM için en kötü üç kullanıcı:

| Kullanıcı | LSTM EER | Manhattan EER | İç std (sıra / 11) |
| --- | --- | --- | --- |
| s002 | 0,420 | 0,320 | 0,532 (4.) |
| s019 | 0,280 | 0,055 | 0,413 (9.) |
| s003 | 0,160 | 0,100 | 0,547 (2.) |

- s002 ve s003 en değişken kullanıcılar arasında. s002 bütün yöntemler için zor: en iyi sonuç OCSVM'in 0,260'ı, savunmalı LSTM'de 0,660 ile rastgeleden kötü.
- s019 düşük değişkenlikli olduğu halde LSTM'de 0,280 (Manhattan'da 0,055). Bu kullanıcıdaki hata değişkenlikten değil, gömme uzayının bu kullanıcıyı diğerlerinden ayıramamasından geliyor gibi görünüyor.
- Baseline'ların kullanıcı başına EER'si değişkenlikle güçlü ilişkili (Spearman ρ, iç std ile: Manhattan 0,873, Mahalanobis 0,845, OCSVM 0,925; hepsi p ≤ 0,001). Siamese LSTM'de bu ilişki zayıf ve anlamlı değil (ρ = 0,165, p = 0,627).
- **Yorum:** Uzaklık tabanlı yöntemler, tutarsız yazan kullanıcılarda doğal olarak hata yapıyor. LSTM bu bağımlılığı azaltıyor ama yerine başka hatalar getiriyor (s019). Bu, iki yaklaşımın birleştirilmesinin (skor füzyonu) denenmeye değer olduğunu düşündürüyor (gelecek çalışma). 11 kullanıcıyla korelasyonlar kesin değil.

## 4. İnsan taklidi: H mi, geçiş süreleri mi? (A6, 4. soru)

*Bekliyor: `collected.npz`.* `scripts/analyze_users.py`, taklit örnekleri geldiğinde `tables/mimic_channels.md` tablosunu üretir. Her kanal (H, DD, UD) için gerçek, zero-effort ve taklit örneklerinin hedefin kayıt ortalamasına uzaklığını ve taklitçilerin "kapattığı aralığı" verir: 0, rastgele birinden farksız demek; 1, kullanıcının kendisi kadar yakın demek.

## 5. Toplanan veri ve demo eşiği

*Bekliyor: `collected.npz`.* Toplanan veride EER, `robustness` tablosuna "Toplanan veride EER" sütunu olarak kendiliğinden eklenir. Demo eşiği `scripts/make_demo_threshold.py` ile `demo/threshold.json` dosyasına yazılır.

## Sınırlılıklar

- Doğrulama kümesi 5, test kümesi 11 kullanıcı. Güven aralıkları geniş ve çoğu fark anlamlı değil.
- Test zero-effort sahteleri, diğer test kullanıcılarının oturum 1'deki ilk 5 tekrarı (sözleşme 4.4). Bu alıştırma tekrarları, doğrulamadaki 50 tekrardan farklı bir dağılımdan geliyor olabilir.
- Bootstrap kullanıcıları yeniden örnekliyor, ama bir kullanıcının örnekleri başka hedeflerde sahte olarak da kullanıldığı için tekrarlar tam bağımsız değil. Güven aralıkları yaklaşık olarak yorumlanmalı.