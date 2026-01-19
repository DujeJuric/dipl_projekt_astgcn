import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from splitDataKralj import get_cloudlet_location_info_from_json
from config import LOCATIONS_PATH, CLOUDLET_EXP, CLOUDLET_LOC_JSON

# pomoćni py program za iscrtavanje lokacija senzora i cloudleta

# -------- load data --------
locations = pd.read_csv(LOCATIONS_PATH)

with open(CLOUDLET_LOC_JSON) as f:
    cloudlet_info_json = json.load(f)

experiment_name = CLOUDLET_EXP
cloudlets, radius_km = get_cloudlet_location_info_from_json(
    experiment_name, cloudlet_info_json
)

# -------- plot --------
plt.figure(figsize=(10, 8))

# plot sensors
plt.scatter(
    locations["Longitude"],
    locations["Latitude"],
    s=20,
    label="Sensors"
)

# annotate sensor IDs
for idx, row in locations.iterrows():
    plt.text(
        row["Longitude"],
        row["Latitude"],
        str(idx),
        fontsize=8,
        alpha=0.7
    )

# plot cloudlets
for name, cl in cloudlets.items():
    lat = cl["lat"]
    lon = cl["lon"]
    cid = cl["id"]

    plt.scatter(lon, lat, marker="x", s=100, label=f"Cloudlet {cid}")

    # draw radius (approximate: 1 deg ≈ 111 km)
    radius_deg = radius_km / 111.0
    circle = plt.Circle(
        (lon, lat),
        radius_deg,
        fill=False,
        linestyle="--",
        alpha=0.6
    )
    plt.gca().add_patch(circle)

# -------- formatting --------
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Sensor locations and cloudlets")
plt.legend()
plt.grid(True)
plt.axis("equal")

plt.show()
