import flwr as fl
import torch
from model import make_model
from utils import load_graph_data, scaled_Laplacian, get_chebyshev_polynomials
from config import *
from splitDataKralj import partition_nodes_to_cloudlets_by_range_proximity, get_cloudlet_location_info_from_json
import os
import json
import numpy as np

NUM_ROUNDS = 5

# Load cloudlets from JSON
cloudlet_json_path = os.path.join("data", "cloudlets.json")
with open(cloudlet_json_path) as f:
    cloudlet_info_json = json.load(f)

experiment_name = CLOUDLET_EXP
cloudlets, radius_km = get_cloudlet_location_info_from_json(experiment_name, cloudlet_info_json)

# Partition nodes
client_nodes_list = partition_nodes_to_cloudlets_by_range_proximity(
    cloudlets, radius_km, dataset_name=""
)

# Remove old client node data
data_dir = "data"
for name in os.listdir(data_dir):
    if name.startswith("client_"):
        client_path = os.path.join(data_dir, name)
        if os.path.isdir(client_path):
            for f in os.listdir(client_path):
                os.remove(os.path.join(client_path, f))
            os.rmdir(client_path)

# Save nodes for each client
for cid, nodes in enumerate(client_nodes_list):
    client_dir = os.path.join("data", f"client_{cid}")
    os.makedirs(client_dir, exist_ok=True)
    np.save(os.path.join(client_dir, "nodes.npy"), np.array(nodes))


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

strategy = SaveFinalModelStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=NUM_CLIENTS,   
    min_available_clients=NUM_CLIENTS
)

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=strategy,
)