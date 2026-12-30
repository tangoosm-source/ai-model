# Model — ~1.04B parametre
EMB_DIM = 512
HIDDEN_DIM = 9216
NUM_LAYERS = 2

# Eğitim — T4 16GB için optimize
SEQ_LEN = 40
BATCH_SIZE = 1
ACCUM_STEPS = 32      # efektif batch = 32
LR = 1e-3
EPOCHS = 5
CLIP = 1.0

# Üretim
TEMPERATURE = 0.6
TOP_K = 10
REPETITION_PENALTY = 1.2
MAX_GEN_LEN = 80

# Veri
WIKI_LANG = "tr"
WIKI_COUNT = 5000
DATA_DIR = "data"
MIN_CHAR_FREQ = 5
