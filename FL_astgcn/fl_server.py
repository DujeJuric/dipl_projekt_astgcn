import flwr as fl
import torch
from model import make_model
from utils import load_graph_data, scaled_Laplacian, get_chebyshev_polynomials

# ---- ASTGCN PARAMETRI ----
DEVICE = torch.device("cpu")

NUM_NODES = 228
LEN_INPUT = 12
NUM_FOR_PREDICT = 12
NB_BLOCK = 1
IN_CHANNELS = 1
K = 1
NB_CHEV_FILTER = 16
NB_TIME_FILTER = 16
TIME_STRIDES = 1
ADJ_PATH = "data/adj.npz"

NUM_ROUNDS = 5

class SaveFinalModelStrategy(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def aggregate_fit(self, rnd, results, failures):
        aggregated = super().aggregate_fit(rnd, results, failures)

        if aggregated is not None and rnd == NUM_ROUNDS:
            params, _ = aggregated

            adj = load_graph_data(ADJ_PATH)
            L = scaled_Laplacian(adj)
            cheb = get_chebyshev_polynomials(L, K)
            cheb = [torch.FloatTensor(c) for c in cheb]

            net = make_model(
                DEVICE, NB_BLOCK, IN_CHANNELS, K,
                NB_CHEV_FILTER, NB_TIME_FILTER,
                TIME_STRIDES, cheb,
                NUM_FOR_PREDICT, LEN_INPUT, NUM_NODES
            )

            state_dict = dict(
                zip(net.state_dict().keys(),
                    [torch.tensor(p) for p in fl.common.parameters_to_ndarrays(params)])
            )

            net.load_state_dict(state_dict, strict=True)
            torch.save(net.state_dict(), "astgcn_model.pth")
            print("Spremljen konačni model: astgcn_model.pth")

        return aggregated

# ---- pokretanje servera ----
strategy = SaveFinalModelStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,   
    min_available_clients=3
)

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=strategy,
)