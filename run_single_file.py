import numpy as np
import pandas as pd
import time
import os

from main import main
from calculateMetrics import calculateMetrics
from Find_Neighbors import Find_Neighbors
from Center_Points import center_Points

# ======================================================
# LOAD YOUR FILE HERE
# ======================================================
file_name = "balance.txt"   # 👈 Mam wali file ka naam

if not os.path.exists(file_name):
    print("File not found:", file_name)
    exit()

# ======================================================
# SAFE DATA LOADING (Auto Delimiter Detection)
# ======================================================
try:
    # First try comma separated
    data_full = np.loadtxt(file_name, delimiter=',')
except:
    try:
        # If fails, try space separated
        data_full = np.loadtxt(file_name)
    except Exception as e:
        print("Error loading file:", e)
        exit()

print("Data Loaded Successfully ✅")
print("Shape:", data_full.shape)

# ======================================================
# Separate features and labels
# ======================================================
X = data_full[:, :-1]
lable_true = data_full[:, -1]

row = X.shape[0]
k = len(np.unique(lable_true))

# Multi-view format
data = [X]
number_viwe = 1

# ======================================================
# Parameters
# ======================================================
t_max = 100
NR = 5
alpha1 = 1
landa = [np.ones(X.shape[1])]
q = 2
gama = 1

np.random.seed(1373)

# ======================================================
# Neighbor calculation
# ======================================================
Neig, dm = Find_Neighbors(NR, data, landa, number_viwe)

center_points = {}
sample_weight = {}
viewpoint = {}

for i in range(number_viwe):
    col = data[i].shape[1]
    center_points[i], viewpoint[i] = center_Points(
        data[i], dm[i], k, col, row, landa[i]
    )

    distance = np.zeros([row, k])
    for j in range(k):
        distance[:, j] = np.sum(
            (data[i] - center_points[i][j, :]) ** 2,
            axis=1
        )

    sample_weight[i] = np.sum(distance, axis=1) / k

# ======================================================
# Run Algorithm
# ======================================================
print("Running clustering algorithm...")

start_time = time.time()

Cluster_elem = main(
    viewpoint, data, center_points, k, t_max,
    NR, alpha1, landa, q, gama,
    Neig, number_viwe, row, sample_weight
)

end_time = time.time()
runtime = end_time - start_time

print("Clustering Done ✅")

lable_pre = Cluster_elem.argmax(axis=0)

# ======================================================
# Metrics
# ======================================================
ans = calculateMetrics(lable_pre, lable_true, row, data)

# ======================================================
# Create Excel
# ======================================================
results = pd.DataFrame({
    "Dataset": [file_name],
    "Accuracy": [ans[0]],
    "NMI": [ans[1]],
    "ARI": [ans[2]],
    "Silhouette": [ans[3]],
    "Runtime (sec)": [round(runtime, 4)]
})

excel_name = f"result_{file_name.replace('.txt','')}.xlsx"
results.to_excel(excel_name, index=False)

print("Excel generated successfully 🎉")
print("File name:", excel_name)
