# 200.000 Parametreli Karakter LSTM'i

## Kurulum
    pip install -r requirements.txt

## İlk eğitim
    python train.py
İlk çalıştırmada 200 Türkçe Wikipedia makalesi çeker,
data/wiki.txt olarak kaydeder, sonra ~200.000 parametreli
LSTM'i eğitir. Sonuç: data/model.pt

## Sohbet
    python main.py

## Komutlar
- çıkış / exit / q                 → kapat
- durum                            → vocab + parametre sayısı
- öğret <soru> -> <cevap>          → data/user.json'a ekler
- (sonra python train.py çalıştır) → model güncellenir

## Nasıl çalışır
1. Karakter seviyeli LSTM: her karakter için sonraki karakteri tahmin eder.
2. Eğitim verisi "Soru: X\nCevap: Y" formatını da içerir → model bu
   kalıbı taklit ederek cevap üretmeyi öğrenir.
3. Üretim: prompt verilir, sıcaklık + top-k örneklemeyle devam ettirilir,
   "Cevap:" sonrası kesilir.

## Sınırlamalar
- 200.000 parametre çok küçük (GPT-2: 124M). Model kısa ve basit
  cevaplar üretir; uzun diyalogları anlamaz.
- Yeni bilgi eklemek için yeniden eğitim gerekir (online learning yok).
- Eğitim verisi ne kadar iyiyse cevap o kadar iyi.
