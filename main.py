import os
import torch

from config import DATA_DIR
from data import CharVocab
from model import CharLSTM
from engine import Engine


def load_model():
    vocab_path = os.path.join(DATA_DIR, "vocab.pkl")
    model_path = os.path.join(DATA_DIR, "model.pt")
    if not os.path.exists(model_path):
        print("Model bulunamadı. Önce: python train.py")
        raise SystemExit(1)

    vocab = CharVocab.load(vocab_path)
    ckpt = torch.load(model_path, map_location="cpu")
    model = CharLSTM(ckpt["vocab_size"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, vocab


def main():
    model, vocab = load_model()
    engine = Engine(model, vocab)
    print(f"[yüklendi] vocab: {vocab.size} | params: {model.count_params():,}")
    print("Komutlar: çıkış | öğret <soru> -> <cevap> | durum")
    print("-" * 50)

    while True:
        try:
            text = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue

        low = text.lower()
        if low in ("çıkış", "exit", "q"):
            break
        if low == "durum":
            print(f"vocab: {vocab.size} | params: {model.count_params():,} | "
                  f"diyalog: {len(engine.dialogues)}")
            continue
        if low.startswith("öğret "):
            try:
                rest = text[len("öğret "):]
                s, c = [x.strip() for x in rest.split("->", 1)]
                engine.teach(s, c)
                print(f"[kayıt] '{s}' -> '{c}'")
            except ValueError:
                print("Format: öğret <soru> -> <cevap>")
            continue

        cevap, kaynak = engine.respond(text)
        print(f"AI [{kaynak}]: {cevap}")


if __name__ == "__main__":
    main()
