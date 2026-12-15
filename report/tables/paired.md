| Karşılaştırma (A − B) | Sahte türü | EER A | EER B | Fark | %95 GA (bootstrap) | Kullanıcı başına fark (ort.) | A iyi / B iyi / eşit | Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Siamese LSTM − Manhattan (ölçekli) | Zero-effort | 0.142 | 0.114 | 0.028 | [-0.027, +0.091] | 0.030 | 4 / 6 / 1 | 0.375 |
| Siamese LSTM − Mahalanobis | Zero-effort | 0.142 | 0.158 | -0.016 | [-0.087, +0.060] | 0.005 | 7 / 4 / 0 | 0.765 |
| Siamese LSTM − OCSVM | Zero-effort | 0.142 | 0.144 | -0.002 | [-0.079, +0.075] | 0.003 | 6 / 4 / 1 | 1.000 |
| Siamese GRU − Siamese LSTM | Zero-effort | 0.149 | 0.142 | 0.007 | [-0.032, +0.053] | 0.017 | 6 / 5 / 0 | 0.916 |
| Siamese MLP − Siamese LSTM | Zero-effort | 0.194 | 0.142 | 0.052 | [-0.006, +0.120] | 0.062 | 4 / 7 / 0 | 0.147 |
| Siamese LSTM + savunma − Siamese LSTM | Zero-effort | 0.189 | 0.142 | 0.047 | [-0.014, +0.098] | 0.051 | 3 / 8 / 0 | 0.123 |
| Siamese LSTM + savunma − Siamese LSTM | İstatistiksel sahte | 0.258 | 0.356 | -0.098 | [-0.171, -0.026] | -0.076 | 7 / 4 / 0 | 0.123 |
| Siamese LSTM + savunma − Manhattan (ölçekli) | İstatistiksel sahte | 0.258 | 0.304 | -0.046 | [-0.136, +0.051] | -0.039 | 6 / 5 / 0 | 0.413 |
