import difflib


def find_best(text, entries, threshold=0.75):
    """
    entries: (input, output) çiftleri üzerinde en benzer kaydı bulur.
    Uzunluk farkı çok olanları hızlıca eler (performans için).
    """
    text_l = text.lower()
    n = len(text_l)
    best_score, best_out = 0.0, None

    for inp, out in entries:
        inp_l = inp.lower()
        # hızlı eleme
        if abs(len(inp_l) - n) > max(5, n // 2):
            continue
        score = difflib.SequenceMatcher(None, text_l, inp_l).ratio()
        if score > best_score:
            best_score, best_out = score, out
            if score == 1.0:
                break

    if best_score >= threshold:
        return best_out
    return None
