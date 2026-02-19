def calculateMetrics(lable_pre, lable_true, row, data):

    import numpy as np
    import itertools
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        rand_score,
        adjusted_rand_score,
        fowlkes_mallows_score,
        jaccard_score,
        silhouette_score
    )
    from sklearn.metrics.cluster import v_measure_score

    cluster_names = np.unique(lable_pre)

    ACC_score = 0
    NMI_score = 0
    F_score = 0
    AR_index = 0
    SI_score = -1   # Default silhouette

    [a] = np.unique(lable_true).shape
    permut = itertools.permutations(np.unique(lable_true))
    perm = np.empty((0, a))

    for p in permut:
        perm = np.append(perm, np.atleast_2d(p), axis=0)

    [pN, pM] = perm.shape

    for i in range(pN):
        flipped_labels = np.zeros([row])

        if cluster_names.size > 1:
            for cl in range(pM):
                flipped_labels[lable_pre == cluster_names[cl]] = perm[i, cl]
        else:
            flipped_labels[:] = cluster_names

        testAcc = accuracy_score(lable_true, flipped_labels)
        testNMI = v_measure_score(lable_true, flipped_labels)
        testf1s = f1_score(lable_true, flipped_labels, average='macro')
        testARI = adjusted_rand_score(lable_true, flipped_labels)

        if testf1s > F_score:
            ACC_score = testAcc
            NMI_score = testNMI
            F_score = testf1s
            AR_index = testARI

    # ---------------------------------------------------
    # Proper Silhouette for Multi-View Data
    # ---------------------------------------------------
    if len(np.unique(lable_pre)) > 1:
        try:
            # If multi-view (list), use first view
            if isinstance(data, list):
                SI_score = silhouette_score(data[0], lable_pre)
            else:
                SI_score = silhouette_score(data, lable_pre)
        except:
            SI_score = -1

    ans = np.array([
        ACC_score,
        NMI_score,
        AR_index,
        SI_score
    ])

    return ans
