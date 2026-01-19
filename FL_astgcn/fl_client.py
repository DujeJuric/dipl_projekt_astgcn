import flwr as fl
import torch
import torch.nn as nn
from model import make_model
from utils import load_traffic_data, load_graph_data, scaled_Laplacian, get_chebyshev_polynomials
from config import *
from torch_geometric.utils import k_hop_subgraph
import numpy as np

class ASTGCNClient(fl.client.NumPyClient):
    def __init__(self, cid, data_path, adj_path):
        self.device = DEVICE

        adj = load_graph_data(ADJ_PATH)
        L = scaled_Laplacian(adj)
        cheb = get_chebyshev_polynomials(L, K)
        cheb = [torch.FloatTensor(c).to(self.device) for c in cheb]

        self.net = make_model(
            self.device, NB_BLOCK, IN_CHANNELS, K,
            NB_CHEV_FILTER, NB_TIME_FILTER,
            TIME_STRIDES, cheb,
            NUM_FOR_PREDICT, LEN_INPUT, NUM_NODES
        ).to(self.device)

        # Load this client's local node ids
        cln_nodes = np.load(f"data/client_{cid}/nodes.npy")
        self.cln_nodes = torch.tensor(cln_nodes, dtype=torch.long).to(self.device)

        # Build k-hop subgraph
        edge_index = torch.tensor(adj.nonzero(), dtype=torch.long).to(self.device)

        H = NB_BLOCK * (K - 1)

        self.sub_nodes, self.sub_edge_index, self.node_map, _ = k_hop_subgraph(
            node_idx=self.cln_nodes,
            num_hops=H,
            edge_index=edge_index,
            relabel_nodes=True,
            num_nodes=NUM_NODES
        )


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
            out_local = out[:, self.node_map, :]
            y_local = y[:, self.cln_nodes, :]
            loss = self.criterion(out_local, y_local)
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

    client_id = int(sys.argv[1])
    client_data_path = f"data/vel.csv"
    client_adj_path = f"data/adj.npz"

    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=ASTGCNClient(client_id, data_path=client_data_path, adj_path=client_adj_path)
    )

if __name__ == "__main__":
    main()
