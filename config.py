# Model — ~251M parametre
EMB_DIM = 400
HIDDEN_DIM = 4500
NUM_LAYERS = 2

# Eğitim — T4 16GB için rahat
SEQ_LEN = 40
BATCH_SIZE = 4        # 1B'de 1'di, 250M'de 4 rahat
ACCUM_STEPS = 8       # efektif batch = 32
LR = 1e-3
EPOCHS = 20           # 5→20, artık sığar
CLIP = 1.0

# Üretim
TEMPERATURE = 0.5     # 0.6'dan düştü — daha kararlı
TOP_K = 8
REPETITION_PENALTY = 1.2
MAX_GEN_LEN = 80

# Veri
WIKI_LANG = "tr"
WIKI_COUNT = 5000
DATA_DIR = "data"
MIN_CHAR_FREQ = 5
