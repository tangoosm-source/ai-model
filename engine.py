import difflib
import torch

from config import TEMPERATURE, TOP_K, MAX_GEN_LEN, REPETITION_PENALTY
from data import load_user_dialogues, save_user_dialogues


def _fuzzy(text, keys, threshold=0.75):
    best_s, best_k = 0.0, None
    t = text.lower()
    for k in keys:
        s = difflib.SequenceMatcher(None, t, k.lower()).ratio()
        if s > best_s:
            best_s, best_k = s, k
    return best_k if best_s >= threshold else None


class Engine:
    def __init__(self, model, vocab):
        self.model = model
        self.vocab = vocab
        self.dialogues = load_user_dialogues()

    def _generate(self, prompt, max_len=MAX_GEN_LEN,
                  temperature=TEMPERATURE, top_k=TOP_K,
                  repetition_penalty=REPETITION_PENALTY):
        ids = self.vocab.encode(prompt) or [1]
        x = torch.tensor([ids], dtype=torch.long)
        device = next(self.model.parameters()).device
        x = x.to(device)
        h = self.model.init_hidden(1, device)
        out = []

        with torch.no_grad():
            for _ in range(max_len):
                logits, h = self.model(x, h)
                logits = logits[0, -1] / temperature

                if repetition_penalty > 1.0 and out:
                    for tok in set(out):
                        if logits[tok] > 0:
                            logits[tok] /= repetition_penalty
                        else:
                            logits[tok] *= repetition_penalty

                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = float("-inf")
                nxt = torch.multinomial(torch.softmax(logits, -1), 1).item()
                if nxt == 0:
                    nxt = 1
                out.append(nxt)
                x = torch.tensor([[nxt]], dtype=torch.long, device=device)

        return self.vocab.decode(out)

    def respond(self, text):
        if text in self.dialogues:
            return self.dialogues[text], "exact"
        k = _fuzzy(text, self.dialogues.keys())
        if k:
            return self.dialogues[k], "fuzzy"

        prompt = f"Soru: {text}\nCevap: "
        gen = self._generate(prompt)
        if "Cevap:" in gen:
            cevap = gen.split("Cevap:")[-1].split("\n")[0].strip()
        else:
            cevap = gen.strip()
        return cevap[:300] or "(boş)", "lstm"

    def teach(self, soru, cevap):
        self.dialogues[soru] = cevap
        save_user_dialogues(self.dialogues)
