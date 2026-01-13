import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import haversine_distances
import os
from scipy.sparse import csr_matrix, save_npz
from config import NUM_NODES, ADJ_PATH, DATA_PATH, NUM_CLIENTS, LOCATIONS_PATH

def split_dataset(vel_path=DATA_PATH, adj_path=ADJ_PATH, locations_path=LOCATIONS_PATH, base_dir="data"):
    
    # Čitanje podataka
    vel = pd.read_csv(vel_path, header=None)
    locations = pd.read_csv(locations_path)
    loader = np.load(adj_path)
    adj_sparse = csr_matrix(
        (loader["data"], loader["indices"], loader["indptr"]),
        shape=loader["shape"]
    )
    adj = adj_sparse.toarray()
    coords = locations[["Latitude", "Longitude"]].values


    dv = (vel.diff().dropna().values - vel.diff().dropna().values.mean(axis=0)) / \
         (vel.diff().dropna().values.std(axis=0) + 1e-6)  # standardizirane razlike brzina
    D_traffic = 1 - np.abs(np.corrcoef(dv.T)) # matrica udaljenosti na temelju korelacije promjena brzina
    np.fill_diagonal(D_traffic, 1.0)

    coords_rad = np.radians(coords)
    D_geo = haversine_distances(coords_rad) # udaljenost u radijanima
    D_geo /= D_geo.max() # normalizacija na [0, 1]

    alfa = 0.75
    D = alfa * D_traffic + (1 - alfa) * D_geo

    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, NUM_CLIENTS, criterion="maxclust") - 1

    def rebalance(labels, D, k, tolerance=1):
        sizes = np.bincount(labels, minlength=k)
        while sizes.max() - sizes.min() > tolerance:
            big = np.argmax(sizes)
            small = np.argmin(sizes)
            candidates = np.where(labels == big)[0]
            p = min(candidates, key=lambda i: D[i, labels == small].mean())
            labels[p] = small
            sizes[big] -= 1
            sizes[small] += 1
        return labels

    labels = rebalance(labels, D, NUM_CLIENTS)
    locations["client_id"] = labels

    os.makedirs(base_dir, exist_ok=True)
    for cid in range(NUM_CLIENTS):
        client_dir = os.path.join(base_dir, f"client_{cid}")
        os.makedirs(client_dir, exist_ok=True)
        client_locs = locations[locations["client_id"] == cid]
        client_sensor_idx = client_locs.index.values

        # client_vel = np.zeros_like(vel.values)
        # client_vel[:, client_sensor_idx] = vel.iloc[:, client_sensor_idx].values
        pd.DataFrame(vel.values).to_csv(os.path.join(client_dir, "vel.csv"), index=False, header=False)


        pd.DataFrame(locations[["Latitude", "Longitude", "client_id"]]).to_csv(
            os.path.join(client_dir, "locations-raw.csv"), index=False
        )
        save_npz(os.path.join(client_dir, "adj.npz"), csr_matrix(adj))

        print(f"[DEBUG] Client {cid} dataset created: {len(client_sensor_idx)} active nodes, {NUM_NODES} total nodes")
