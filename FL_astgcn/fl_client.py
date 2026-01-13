import flwr as fl
import torch
import torch.nn as nn
from model import make_model
from utils import load_traffic_data, load_graph_data, scaled_Laplacian, get_chebyshev_polynomials
from config import *
from splitData import split_dataset

class ASTGCNClient(fl.client.NumPyClient):
    def __init__(self, cid, data_path, adj_path):
        self.device = DEVICE

        adj = load_graph_data(adj_path)
        L = scaled_Laplacian(adj)
        cheb = get_chebyshev_polynomials(L, K)
        cheb = [torch.FloatTensor(c).to(self.device) for c in cheb]

        train_loader, test_loader, _, _ = load_traffic_data(
            data_path,
            BATCH_SIZE,
            LEN_INPUT,
            NUM_FOR_PREDICT,
            client_id=0,
            num_clients=NUM_CLIENTS
        )

        for x, y in train_loader:
            num_nodes_client = x.shape[2]
            break

        num_nodes_client = 228 # IZBRIŠI NAKON ISPRAVKA

        self.net = make_model(
            self.device, NB_BLOCK, IN_CHANNELS, K,
            NB_CHEV_FILTER, NB_TIME_FILTER,
            TIME_STRIDES, cheb,
            NUM_FOR_PREDICT, LEN_INPUT, num_nodes_client
        ).to(self.device)

        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.MSELoss()

        num_samples = len(self.train_loader.dataset)
        print(f"[DEBUG] Client {cid} loaded dataset: {num_nodes_client} nodes, {num_samples} samples")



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

    split_dataset(base_dir="data")

    client_id = int(sys.argv[1])
    client_data_path = f"data/client_{client_id}/vel.csv"
    client_adj_path = f"data/client_{client_id}/adj.npz"

    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=ASTGCNClient(client_id, data_path=client_data_path, adj_path=client_adj_path)
    )

if __name__ == "__main__":
    main()
