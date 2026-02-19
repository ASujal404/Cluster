# This demo shows how to call the Viewpoint-Based Collaborative Feature-Weighted
# Multi-View Intuitionistic Fuzzy Clustering Using Neighborhood Information 

import numpy as np
import pandas as pd
from main import main
from calculateMetrics import calculateMetrics
from parameters import parameters
from Find_Neighbors import Find_Neighbors
from Center_Points import center_Points
import time

# ========================================================
# Load the dataset
# ========================================================
dataset = 'prokaryotic'

# Algorithm parameters
k, t_max, NR, alpha1, landa, q, gama, lable_true, number_viwe, data, row = parameters(dataset)

# Initializations
np.random.seed(1373)
center_points = {}
sample_weight = {}
viewpoint = {}

Neig, dm = Find_Neighbors(NR, data, landa, number_viwe)

print('========================================================')
print('Proposed Algorithm: start.')

# ========================================================
# Initialize cluster centers
# ========================================================
for i in range(number_viwe):
    col = data[i].shape[1]
    center_points[i], viewpoint[i] = center_Points(data[i], dm[i], k, col, row, landa[i])

    distance = np.zeros([row, k])
    for j in range(k):
        distance[:, j] = np.sum(
            np.exp((-1 * np.tile(landa[i], (row, 1))) *
                   ((data[i] - np.tile(center_points[i][j, :], (row, 1))) ** 2))
        )

    sample_weight[i] = np.sum(distance, 1) / k

# ========================================================
# Execute algorithm
# ========================================================
start_time = time.time()

Cluster_elem = main(viewpoint, data, center_points, k, t_max, NR,
                    alpha1, landa, q, gama, Neig,
                    number_viwe, row, sample_weight)

end_time = time.time()
RunTime_repeat = end_time - start_time

lable_pre = Cluster_elem.argmax(axis=0)

# ========================================================
# Evaluation Metrics
# ========================================================
if Cluster_elem is not None and len(np.unique(lable_pre)) == k:

    ans = calculateMetrics(lable_pre, lable_true, row, data)

    ACC_repeat = ans[0]
    NMI_repeat = ans[1]
    ARI_repeat = ans[2]
    SIL_repeat = ans[3]

    print(f'Accuracy: {ACC_repeat}')
    print(f'NMI: {NMI_repeat}')
    print(f'ARI: {ARI_repeat}')
    print(f'Silhouette: {SIL_repeat}')
    print(f'Runtime: {RunTime_repeat}')
    print('========================================================')

    # ====================================================
    # Save Results to Excel
    # ====================================================
    results = pd.DataFrame({
        "Dataset": [dataset],
        "Accuracy": [ACC_repeat],
        "NMI": [NMI_repeat],
        "ARI": [ARI_repeat],
        "Silhouette": [SIL_repeat],
        "Runtime (sec)": [RunTime_repeat]
    })

    file_name = f"result_{dataset}.xlsx"
    results.to_excel(file_name, index=False)

    print(f'Excel file "{file_name}" generated successfully!')

else:
    print('Clustering failed. Metrics are NaN.')
    print(f'Runtime: {RunTime_repeat}')
    print('========================================================')
