def main(viewpoint, data, center_points, k, t_max, NR, alpha1, landa, q, gama, Neig, number_viwe, row, sample_weight):
    import numpy as np
    import math
    from object_fun import object_fun

    # -----------------------------------------------------------------------------------------
    Iter = 1
    E_w_old = math.inf

    # 🔥 FIX 1: Initialize beta and alpha2 safely
    beta = 2          # must be >1 (important for 1/(beta-1))
    alpha2 = 1 / row  # initial value

    # Initialize feature weights
    z = {}
    for i in range(number_viwe):
        z[i] = np.ones([k, data[i].shape[1]]) / data[i].shape[1]

    # Initialize view weights
    w = np.ones([number_viwe]) / number_viwe

    # Initialize clusters
    Cluster_elem = {}
    Cluster_elem_star = {}
    for i in range(number_viwe):
        Cluster_elem[i] = np.ones([k, row]) / k
        Cluster_elem_star[i] = np.ones([k, row]) / k

    dNK = np.zeros([row, k])
    dNK_neig = np.zeros([row, k])
    part1 = np.zeros([k])
    dv = np.zeros([number_viwe])
    pi = {}

    print('Start of Viewpoint-Based Collaborative Feature-Weighted Multi-View Intuitionistic Fuzzy Clustering iterations')
    print('----------------------------------')

    while True:

        # 🔥 FIX 2: Always define beta properly
        alpha2 = Iter / row
        beta = max(2, Iter / number_viwe)   # ensure beta > 1

        # ------------------ CLUSTER UPDATE ------------------
        for i in range(number_viwe):
            col = data[i].shape[1]
            distance = np.zeros([k, row, col])
            phi = np.zeros([k, row])

            for ii in range(number_viwe):
                if ii != i:
                    phi += Cluster_elem_star[i] - (Cluster_elem[ii] + Cluster_elem_star[ii]) + 1

            phi = (1 + (phi * alpha2))

            for j in range(k):
                distance[j, :, :] = (1 - np.exp((-1 * np.tile(landa[i], (row, 1))) *
                                     ((data[i] - np.tile(center_points[i][j, :], (row, 1))) ** 2)))

                WBETA = (z[i][j, :] ** q)
                WBETA[np.isinf(WBETA)] = 0

                dNK[:, j] = np.matmul(distance[j], WBETA)

                cc = (1 - Cluster_elem[i][j, :]) ** 2
                dNK_neig[:, j] = (dNK[:, j] * phi[j, :]) + (alpha1 / NR) * np.sum(cc[Neig[i]], 1)

            tmp1 = np.zeros([row, k])
            for j in range(k):
                denom = dNK_neig[:, j]
                denom[denom == 0] = 1e-10
                tmp2 = (dNK_neig / denom.reshape(-1, 1))
                tmp2[np.isnan(tmp2)] = 0
                tmp2[np.isinf(tmp2)] = 0
                tmp1 += tmp2

            tmp1[tmp1 == 0] = 1e-10
            Cluster_elem[i] = (1 / tmp1).T
            Cluster_elem[i][np.isnan(Cluster_elem[i])] = 1 / k

            Cluster_elem_star[i] = 1 - ((1 - (Cluster_elem[i] ** gama)) ** (1 / gama))
            pi[i] = Cluster_elem_star[i] - Cluster_elem[i]

        # ------------------ OBJECTIVE ------------------
        E_w = object_fun(row, col, k, Cluster_elem, center_points,
                         data, z, number_viwe, w, beta, alpha2,
                         Cluster_elem_star, pi, q, alpha1,
                         NR, Neig, landa, sample_weight)

        if not math.isnan(E_w):
            print(f'E_w = {E_w}')

        if (not math.isnan(E_w)) and (not math.isnan(E_w_old)) and \
           (abs(1 - E_w / E_w_old) < 1e-6 or Iter >= t_max):

            print(f'Converged after {Iter} iterations')
            final = np.zeros([k, row])

            for i in range(number_viwe):
                final += w[i] * Cluster_elem[i]

            return final

        E_w_old = E_w
        Iter += 1
