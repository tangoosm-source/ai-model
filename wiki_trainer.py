import re


def train_from_wikipedia(memory,
                         count=100,
                         sentences_per_article=20,
                         lang="tr",
                         min_len=20,
                         max_len=500,
                         progress=None):
    """
    Wikipedia'dan rastgele makaleler çeker, özet cümlelerini
    belleğe 'bilgi' olarak yazar.
    Döner: öğrenilen cümle sayısı.
    """
    try:
        import wikipedia
    except ImportError:
        print("wikipedia paketi kurulu değil. Çalıştır: pip install wikipedia")
        return 0

    wikipedia.set_lang(lang)
    trained = 0

    try:
        titles = wikipedia.random(pages=count)
    except Exception as e:
        print(f"Wikipedia'dan makale listesi alınamadı: {e}")
        return 0

    for i, title in enumerate(titles):
        if progress:
            progress(i + 1, count, title)
        try:
            page = wikipedia.page(title, auto_suggest=False)
            summary = page.summary
        except Exception:
            continue

        sentences = re.split(r'(?<=[.!?])\s+', summary)
        for s in sentences[:sentences_per_article]:
            s = s.strip()
            if len(s) < min_len or len(s) > max_len:
                continue
            memory.put(s, s, source="wikipedia")
            trained += 1

    return trained
