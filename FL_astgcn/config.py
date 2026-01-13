import torch

DATA_PATH = "data/vel.csv"                 # csv putanja do podataka
ADJ_PATH = "data/adj.npz"                  # putanja do matrice susjedstva
LOCATIONS_PATH = "data/locations-raw.csv"  # putanja do lokacija senzora

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  

BATCH_SIZE = 64        
EPOCHS = 20          
LEARNING_RATE = 0.001 

NUM_NODES = 228       # Broj čvorova u grafu
LEN_INPUT = 12        # Duljina ulaznog vremenskog prozora, 12 * 5min = 1 sat
NUM_FOR_PREDICT = 12  # Duljina izlaznog vremenskog prozora za predviđanje, 12 * 5min = 1 sat
IN_CHANNELS = 1       # Broj ulaza po čvoru
NUM_CLIENTS = 3       # Broj klijenata za federativno učenje

NB_BLOCK = 2          # Broj ASTGCN blokova
K = 3                 # Red Chebyshev polinoma 
NB_CHEV_FILTER = 64   # Broj filtera u graf konvoluciji 
NB_TIME_FILTER = 64   # Broj filtera u vremenskoj konvoluciji 
TIME_STRIDES = 1      # Stride u vremenskoj konvoluciji
