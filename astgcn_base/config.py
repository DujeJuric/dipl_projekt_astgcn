import torch

# --- STAZA DO PODATAKA ---
DATA_PATH = "data/vel.csv"
ADJ_PATH = "data/adj.npz"

# --- UREĐAJ ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- PARAMETRI TRENIRANJA ---
BATCH_SIZE = 64
EPOCHS = 20           # Vrati na 20-50 za pravo učenje, 2 za brzi test
LEARNING_RATE = 0.001

# --- PARAMETRI MODELA (ASTGCN Arhitektura) ---
# Ovi parametri moraju biti ISTI kod treniranja i testiranja!
NUM_NODES = 228       # Broj senzora (PeMSD7)
LEN_INPUT = 12        # Povijest (12 * 5min = 1 sat)
NUM_FOR_PREDICT = 12  # Budućnost (12 * 5min = 1 sat)
IN_CHANNELS = 1       # Brzina

# Ako koristiš "Turbo mod" za testiranje, smanji ove brojeve.
# Za pravi diplomski rad, vrati ih na originalne (Block=2, K=3, Filters=64)
NB_BLOCK = 2          
K = 3                 
NB_CHEV_FILTER = 64
NB_TIME_FILTER = 64
TIME_STRIDES = 1