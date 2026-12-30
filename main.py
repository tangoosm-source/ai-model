import os
import torch

from config import DATA_DIR
from data import CharVocab
from model import CharLSTM
from engine import Engine


def _find_model_file():
    """Öncelik sırası: data/model.pt → checkpoints → Drive."""
    candidates = [
        os.path.join(DATA_DIR, "model.pt"),
        os.path.join(DATA_DIR, "checkpoints", "checkpoint.pt"),
        "/content/drive/MyDrive/ai_model_checkpoints/checkpoint.pt",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_model():
    vocab_path = os.path.join(DATA_DIR, "vocab.pkl")
    if not os.path.exists(vocab_path):
        print("vocab.pkl yok")
        raise SystemExit(1)
    vocab = CharVocab.load(vocab_path)

    model_path = _find_model_file()
    if not model_path:
        print("Model dosyası bulunamadı")
        raise SystemExit(1)
    print(f"[model] {model_path}")

    ckpt = torch.load(model_path, map_location="cpu")
    model = CharLSTM(ckpt.get("vocab_size", vocab.size))
    state = ckpt.get("state", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model, vocab


def main():
    model, vocab = load_model()
    engine = Engine(model, vocab)
    print(f"[yüklendi] vocab: {vocab.size} | params: {model.count_params():,}")
    print("-" * 50)

    while True:
        try:
            text = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("çıkış", "exit", "q"):
            break
        cevap, kaynak = engine.respond(text)
        print(f"AI [{kaynak}]: {cevap}")


if __name__ == "__main__":
    main()
