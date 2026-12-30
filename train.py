import os
import torch
import torch.nn as nn

from config import (
    SEQ_LEN, BATCH_SIZE, ACCUM_STEPS, LR, EPOCHS, CLIP,
    DATA_DIR, MIN_CHAR_FREQ,
)
from data import build_corpus, CharVocab
from model import CharLSTM

# Colab'da Drive, lokalde klasör
try:
    from google.colab import drive
    drive.mount('/content/drive')
    CKPT_DIR = '/content/drive/MyDrive/ai_model_checkpoints'
except Exception:
    CKPT_DIR = os.path.join(DATA_DIR, 'checkpoints')

os.makedirs(CKPT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(CKPT_DIR, 'checkpoint.pt')


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("[1/3] Veri hazırlanıyor...", flush=True)
    text = build_corpus()
    vocab = CharVocab(text, min_freq=MIN_CHAR_FREQ)
    vocab.save(os.path.join(DATA_DIR, "vocab.pkl"))
    print(f"  metin: {len(text):,} | vocab: {vocab.size}", flush=True)

    ids = torch.tensor(vocab.encode(text), dtype=torch.long)
    print(f"  token: {len(ids):,}", flush=True)

    print("[2/3] Model kuruluyor...", flush=True)
    model = CharLSTM(vocab.size)
    n = model.count_params()
    print(f"  parametre: {n:,}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  cihaz: {device}", flush=True)
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} | "
              f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB",
              flush=True)
    model.to(device)

    # Adafactor — düşük bellek (1B için şart)
    try:
        from transformers.optimization import Adafactor
        opt = Adafactor(
            model.parameters(), lr=LR,
            scale_parameter=False, relative_step=False,
            warmup_init=False,
        )
        print("  optimizer: Adafactor", flush=True)
    except ImportError:
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        print("  optimizer: AdamW (UYARI: 1B için sınırda, OOM olabilir)",
              flush=True)

    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    start_epoch = 0
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=device)
        if (ckpt.get("vocab_size") == vocab.size
                and ckpt.get("param_count") == n):
            model.load_state_dict(ckpt["state"])
            if "opt" in ckpt:
                try:
                    opt.load_state_dict(ckpt["opt"])
                except Exception as e:
                    print(f"  opt yüklenemedi: {e}", flush=True)
            start_epoch = ckpt["epoch"] + 1
            print(f"  checkpoint: epoch {start_epoch}'dan devam", flush=True)
        else:
            print("  checkpoint uyumsuz, sıfırdan", flush=True)

    print(f"[3/3] Eğitim ({EPOCHS} epoch, start={start_epoch})...", flush=True)
    total_windows = (len(ids) - SEQ_LEN - 1) // SEQ_LEN
    step = 0

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss, micro = 0.0, 0
        opt.zero_grad()

        for i in range(0, total_windows, BATCH_SIZE):
            starts = list(range(i, min(i + BATCH_SIZE, total_windows)))
            if not starts:
                continue
            xs = torch.stack([ids[s*SEQ_LEN:s*SEQ_LEN+SEQ_LEN] for s in starts]).to(device)
            ys = torch.stack([ids[s*SEQ_LEN+1:s*SEQ_LEN+SEQ_LEN+1] for s in starts]).to(device)

            h = model.init_hidden(xs.size(0), device)

            if scaler:
                with torch.amp.autocast("cuda"):
                    logits, _ = model(xs, h)
                    loss = loss_fn(logits.reshape(-1, vocab.size), ys.reshape(-1))
                loss_scaled = loss / ACCUM_STEPS
                scaler.scale(loss_scaled).backward()
            else:
                logits, _ = model(xs, h)
                loss = loss_fn(logits.reshape(-1, vocab.size), ys.reshape(-1))
                loss_scaled = loss / ACCUM_STEPS
                loss_scaled.backward()

            epoch_loss += loss.item()
            micro += 1

            if micro % ACCUM_STEPS == 0:
                if scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                    opt.step()
                opt.zero_grad()
                step += 1

                if step % 50 == 0:
                    print(f"  epoch {epoch+1} | step {step} | "
                          f"loss {epoch_loss/micro:.4f}", flush=True)

                # ara checkpoint
                if step % 200 == 0:
                    torch.save({
                        "state": model.state_dict(),
                        "opt": opt.state_dict(),
                        "epoch": epoch,
                        "vocab_size": vocab.size,
                        "param_count": n,
                    }, CKPT_PATH)
                    print(f"  [ara ckpt] step {step}", flush=True)

        print(f"  >> epoch {epoch+1}/{EPOCHS} | ort loss: "
              f"{epoch_loss/max(1,micro):.4f}", flush=True)
        torch.save({
            "state": model.state_dict(),
            "opt": opt.state_dict(),
            "epoch": epoch,
            "vocab_size": vocab.size,
            "param_count": n,
        }, CKPT_PATH)

    torch.save({
        "state": model.state_dict(),
        "vocab_size": vocab.size,
    }, os.path.join(DATA_DIR, "model.pt"))
    print("[bitti]", flush=True)


if __name__ == "__main__":
    main()
