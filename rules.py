import re


class RuleEngine:
    def __init__(self, rules):
        self.rules = [(re.compile(p, re.IGNORECASE), y) for p, y in rules]

    def match(self, text):
        for pattern, yanit in self.rules:
            if pattern.search(text):
                return yanit
        return None


DEFAULT_RULES = [
    (r'\bselam\b',     'Selam!'),
    (r'\bmerhaba\b',   'Merhaba!'),
    (r'\bnasılsın\b',  'İyiyim, teşekkürler!'),
    (r'\badın ne\b',   'Ben kural tabanlı bir zekayım.'),
    (r'\bteşekkür',    'Rica ederim!'),
    (r'\bgörüşürüz\b', 'Görüşürüz!'),
]
