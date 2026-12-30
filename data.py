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
    "kimsin": "Ben bir yapay zekayım.",
    "ne haber": "İyidir, senden?",
    "hava nasıl": "Pencereden bakamıyorum.",
    "saat kaç": "Saati bilmiyorum.",
    "seni seviyorum": "Ben de seni!",
    "üzgünüm": "Sorun değil.",
    "iyi": "Harika!",
    "kötü": "Üzüldüm.",
    "anladım": "Tamam.",
    "evet": "Anladım.",
    "hayır": "Tamam.",
    "tamam": "Tamam!",
    "peki": "Tamam.",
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
    try:
        import wikipedia
    except ImportError:
        print("[wiki] wikipedia paketi yok")
        return []
    wikipedia.set_lang("tr")
    try:
        titles = wikipedia.random(count)
    except Exception as e:
        print(f"[wiki] hata: {e}")
        return []
    texts = []
    for i, t in enumerate(titles):
        try:
            texts.append(wikipedia.page(t, auto_suggest=False).summary)
            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{count}] {t}")
        except Exception:
            continue
    return texts


def build_corpus():
    parts = []
    wiki_path = os.path.join(DATA_DIR, "wiki.txt")

    if os.path.exists(wiki_path):
        with open(wiki_path, encoding="utf-8") as f:
            wiki = f.read()
        print(f"[veri] wiki.txt: {len(wiki):,} karakter")
    else:
        print("[veri] Wikipedia çekiliyor...")
        texts = fetch_wiki(WIKI_COUNT)
        wiki = "\n\n".join(texts)
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(wiki_path, "w", encoding="utf-8") as f:
            f.write(wiki)
        print(f"[veri] wiki.txt yazıldı: {len(wiki):,}")
    parts.append(wiki)

    # Kendi sözlerin (varsa, 20x tekrarlı)
    kendi_path = os.path.join(DATA_DIR, "kendi_sozlerim.txt")
    if os.path.exists(kendi_path):
        with open(kendi_path, encoding="utf-8") as f:
            kendi = f.read()
        if kendi.strip():
            parts.append(kendi * 20)
            print(f"[veri] kendi sözlerim: {len(kendi):,} × 20")

    # Diyaloglar (50x tekrarlı → model kalıbı öğrensin)
    dialogues = load_user_dialogues()
    dia = []
    for _ in range(50):
        for s, c in dialogues.items():
            dia.append(f"Soru: {s}\nCevap: {c}\n")
    parts.append("\n".join(dia))
    print(f"[veri] diyalog: {len(dialogues)} × 50")

    result = "\n".join(parts)
    print(f"[veri] toplam: {len(result):,} karakter")
    return result


class CharVocab:
    def __init__(self, text, min_freq=1):
        c = Counter(text)
        chars = sorted(ch for ch, n in c.items() if n >= min_freq)
        self.chars = chars
        self.stoi = {ch: i + 1 for i, ch in enumerate(chars)}
        self.itos = {i + 1: ch for i, ch in enumerate(chars)}
        self.itos[0] = ""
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
