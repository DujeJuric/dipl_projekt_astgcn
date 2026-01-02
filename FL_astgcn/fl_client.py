import flwr as fl
import torch
import torch.nn as nn
from model import make_model
from utils import load_traffic_data, load_graph_data, scaled_Laplacian, get_chebyshev_polynomials

# ---- PARAMETRI ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = "data/vel.csv"
ADJ_PATH = "data/adj.npz"

NUM_CLIENTS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001

NUM_NODES = 228
LEN_INPUT = 12
NUM_FOR_PREDICT = 12
NB_BLOCK = 1
IN_CHANNELS = 1
K = 1
NB_CHEV_FILTER = 16
NB_TIME_FILTER = 16
TIME_STRIDES = 1

class ASTGCNClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.device = DEVICE

        # ---- GRAF ----
        adj = load_graph_data(ADJ_PATH)
        L = scaled_Laplacian(adj)
        cheb = get_chebyshev_polynomials(L, K)
        cheb = [torch.FloatTensor(c).to(self.device) for c in cheb]

        # ---- MODEL ----
        self.net = make_model(
            self.device, NB_BLOCK, IN_CHANNELS, K,
            NB_CHEV_FILTER, NB_TIME_FILTER,
            TIME_STRIDES, cheb,
            NUM_FOR_PREDICT, LEN_INPUT, NUM_NODES
        ).to(self.device)

        # ---- PODACI ----
        self.train_loader, self.test_loader, _, _ = load_traffic_data(
            DATA_PATH,
            BATCH_SIZE,
            LEN_INPUT,
            NUM_FOR_PREDICT,
            client_id=int(cid),
            num_clients=NUM_CLIENTS
        )

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.MSELoss()

    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.net.state_dict().values()]

    def set_parameters(self, parameters):
        state = dict(zip(self.net.state_dict().keys(),
                         [torch.tensor(p) for p in parameters]))
        self.net.load_state_dict(state, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.net.train()

        for x, y in self.train_loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            out = self.net(x).transpose(1, 2)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()

        return self.get_parameters(config), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.net.eval()
        loss = 0.0

        with torch.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.net(x).transpose(1, 2)
                loss += self.criterion(out, y).item()

        return loss / len(self.test_loader), len(self.test_loader.dataset), {}

def main():
    import sys
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=ASTGCNClient(sys.argv[1])
    )

if __name__ == "__main__":
    main()
