import os
import json
import pickle
from collections import Counter

from config import DATA_DIR, WIKI_COUNT, MIN_CHAR_FREQ

DEFAULT_DIALOGUES = {
    "selam": "Selam!",
    "merhaba": "Merhaba!",
    "nasılsın": "İyiyim, teşekkürler!",
    "adın ne": "Ben küçük bir yapay zekayım.",
    "ne yapıyorsun": "Seninle konuşuyorum.",
    "teşekkürler": "Rica ederim!",
    "görüşürüz": "Görüşürüz!",
    "iyi geceler": "İyi geceler!",
    "günaydın": "Günaydın!",
    "naber": "İyidir, senden?",
    "kaç yaşındasın": "Yaşım yok, sadece kodum var.",
    "nerelisin": "Bilgisayarımda yaşıyorum.",
    "ne yapabilirsin": "Sohbet edebilirim.",
    "yardım": "Sana yardımcı olmaya çalışırım.",
}


def load_user_dialogues():
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "user.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_DIALOGUES, f, ensure_ascii=False, indent=2)
        return dict(DEFAULT_DIALOGUES)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_user_dialogues(d):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "user.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def fetch_wiki(count):
    import wikipedia
    wikipedia.set_lang("tr")
    try:
        titles = wikipedia.random(count)
    except Exception as e:
        print(f"[wiki] hata: {e}")
        return []
    texts = []
    for i, t in enumerate(titles):
        try:
            page = wikipedia.page(t, auto_suggest=False)
            texts.append(page.summary)
            print(f"  [{i+1}/{count}] {t}")
        except Exception:
            continue
    return texts


def build_corpus():
    parts = []
    wiki_path = os.path.join(DATA_DIR, "wiki.txt")
    if os.path.exists(wiki_path):
        with open(wiki_path, encoding="utf-8") as f:
            parts.append(f.read())
    else:
        print("[veri] Wikipedia'dan Türkçe makale çekiliyor...")
        texts = fetch_wiki(WIKI_COUNT)
        joined = "\n\n".join(texts)
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(wiki_path, "w", encoding="utf-8") as f:
            f.write(joined)
        parts.append(joined)

    dialogues = load_user_dialogues()
    # Diyalogları 5 kez tekrarla → model "Soru:/Cevap:" yapısını daha iyi öğrenir
    dia_lines = []
    for _ in range(5):
        for s, c in dialogues.items():
            dia_lines.append(f"Soru: {s}\nCevap: {c}\n")
    parts.append("\n".join(dia_lines))
    return "\n".join(parts)


class CharVocab:
    def __init__(self, text, min_freq=1):
        c = Counter(text)
        chars = sorted(ch for ch, n in c.items() if n >= min_freq)
        self.chars = chars
        self.stoi = {ch: i + 1 for i, ch in enumerate(chars)}
        self.itos = {i + 1: ch for i, ch in enumerate(chars)}
        self.itos[0] = ""   # bilinmeyen/atla
        self.size = len(chars) + 1

    def encode(self, s):
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids):
        return "".join(self.itos.get(int(i), "") for i in ids)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
