| Değişiklik | Val EER | Test EER | Kullanıcı başına EER (test) | Test AUC |
| --- | --- | --- | --- | --- |
| Seçilen model (LSTM, triplet_all) | 0.113 | 0.142 | 0.120 | 0.935 |
| Kodlayıcı: GRU | 0.153 | 0.149 | 0.136 | 0.918 |
| Kodlayıcı: MLP | 0.113 | 0.194 | 0.181 | 0.888 |
| Kayıp: contrastive | 0.309 | 0.227 | 0.217 | 0.854 |
| Kayıp: batch-hard triplet | 0.308 | 0.232 | 0.201 | 0.844 |
