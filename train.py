import os
import torch
torch.set_num_threads(2)
import torch.nn as nn

from config import (
    SEQ_LEN, BATCH_SIZE, LR, EPOCHS, CLIP, DATA_DIR, MIN_CHAR_FREQ,
)
from data import build_corpus, CharVocab
from model import CharLSTM


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("[1/3] Veri hazırlanıyor...")
    text = build_corpus()
    vocab = CharVocab(text, min_freq=MIN_CHAR_FREQ)
    vocab.save(os.path.join(DATA_DIR, "vocab.pkl"))
    print(f"  metin: {len(text):,} karakter | vocab: {vocab.size}")

    ids = torch.tensor(vocab.encode(text), dtype=torch.long)
    print(f"  token: {len(ids):,}")

    print("[2/3] Model kuruluyor...")
    model = CharLSTM(vocab.size)
    n = model.count_params()
    print(f"  parametre: {n:,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  cihaz: {device}")
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    print(f"[3/3] Eğitim başlıyor ({EPOCHS} epoch)...")
    total_windows = (len(ids) - SEQ_LEN - 1) // SEQ_LEN
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss, batches = 0.0, 0
        for i in range(0, total_windows, BATCH_SIZE):
            starts = list(range(i, min(i + BATCH_SIZE, total_windows)))
            if not starts:
                continue
            xs = torch.stack([ids[s*SEQ_LEN:s*SEQ_LEN+SEQ_LEN] for s in starts])
            ys = torch.stack([ids[s*SEQ_LEN+1:s*SEQ_LEN+SEQ_LEN+1] for s in starts])
            xs, ys = xs.to(device), ys.to(device)

            h = model.init_hidden(xs.size(0), device)
            logits, _ = model(xs, h)
            loss = loss_fn(logits.reshape(-1, vocab.size), ys.reshape(-1))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()

            epoch_loss += loss.item()
            batches += 1
            if batches % 200 == 0:
                print(f"  epoch {epoch+1} | batch {batches} | loss {epoch_loss/batches:.4f}")

        print(f"  >> epoch {epoch+1}/{EPOCHS} bitti | ort loss: {epoch_loss/max(1,batches):.4f}")

    torch.save(
        {"state": model.state_dict(), "vocab_size": vocab.size},
        os.path.join(DATA_DIR, "model.pt"),
    )
    print("[bitti] data/model.pt kaydedildi.")


if __name__ == "__main__":
    main()
