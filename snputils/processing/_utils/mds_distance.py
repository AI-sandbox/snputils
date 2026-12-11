# Library Importation
import inspect
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils._mask import _get_mask
from sklearn.metrics.pairwise import check_pairwise_arrays
from sklearn.metrics.pairwise import is_scalar_nan
import time
import warnings
import logging
warnings.simplefilter("ignore", category=RuntimeWarning)
from sklearn.impute import SimpleImputer


def demean(S, w):
    w_sum = np.matmul(w, S)
    w_rowsum = w_sum.reshape((1, S.shape[0]))
    w_colsum = w_sum.reshape((S.shape[0], 1))
    w_totalsum = np.dot(w_sum, w)
    S -= (w_rowsum + w_colsum) -  w_totalsum
    return S

def weighted_cmdscale(D, weights, num_dims):
    n = len(D)
    H = np.eye(n) - np.ones((n, n))/n
    S = -H.dot(D**2).dot(H)/2
    weights_normalized = weights / weights.sum()
    S = demean(S, weights_normalized)
    scale = np.sqrt(weights)
    if np.any(scale == 0):
        raise np.linalg.LinAlgError("Singular matrix")
    WSW = (scale[:, None] * S) * scale
    svd = TruncatedSVD(num_dims, algorithm="arpack")
    svd.fit(WSW)
    dist_transformed = svd.components_.T / scale[:, None]
    return dist_transformed


def _check_pairwise_arrays_allow_nan(X, Y, missing_values=np.nan):
    finite_arg = 'allow-nan' if is_scalar_nan(missing_values) else True
    kwargs = {"accept_sparse": False}
    if "ensure_all_finite" in inspect.signature(check_pairwise_arrays).parameters:
        kwargs["ensure_all_finite"] = finite_arg
    else:
        kwargs["force_all_finite"] = finite_arg
    return check_pairwise_arrays(X, Y, **kwargs)

def nan_manhattan_distances(X, Y=None):    
    missing_values=np.nan
    X, Y = _check_pairwise_arrays_allow_nan(X, Y, missing_values=missing_values)
    missing_X = _get_mask(X, missing_values)
    missing_Y = missing_X if Y is X else _get_mask(Y, missing_values)
    
    if X is Y:
        X_is_Y = True
    else:
        X_is_Y = False

    X[missing_X] = 0
    Y[missing_Y] = 0

    distances = manhattan_distances(X, Y)

    X = np.abs(X)
    Y = np.abs(Y)
    Y = Y.T
    distances -= np.dot(X, missing_Y.T)
    distances -= np.dot(missing_X, Y)

    np.clip(distances, 0, None, out=distances)

    if X_is_Y:
        np.fill_diagonal(distances, 0.0)

    present_X = ~missing_X
    present_Y = present_X if X_is_Y else ~missing_Y
    X = present_X.astype(np.float32)
    Y = present_Y.T.astype(np.float32)
    present_count = np.dot(X, Y)
    distances[present_count == 0] = np.nan
    np.maximum(1, present_count, out=present_count)
    distances /= present_count

    return distances

def nan_rms_distances(X, Y=None):    
    missing_values=np.nan
    X, Y = _check_pairwise_arrays_allow_nan(X, Y, missing_values=missing_values)
    missing_X = _get_mask(X, missing_values)
    missing_Y = missing_X if Y is X else _get_mask(Y, missing_values)

    if X is Y:
        X_is_Y = True
    else:
        X_is_Y = False
    
    X[missing_X] = 0
    Y[missing_Y] = 0

    distances = euclidean_distances(X, Y, squared=True)

    X = X * X
    Y = Y * Y
    Y = Y.T
    distances -= np.dot(X, missing_Y.T)
    distances -= np.dot(missing_X, Y)

    np.clip(distances, 0, None, out=distances)

    if X_is_Y:
        np.fill_diagonal(distances, 0.0)

    present_X = ~missing_X
    present_Y = present_X if X_is_Y else ~missing_Y
    X = present_X.astype(np.float32)
    Y = present_Y.T.astype(np.float32)
    present_count = np.dot(X, Y)
    distances[present_count == 0] = np.nan
    np.maximum(1, present_count, out=present_count)
    distances /= present_count
    
    np.sqrt(distances, out=distances)

    return distances

def nan_ap_distances(X, Y=None):
    missing_values=np.nan
    X, Y = _check_pairwise_arrays_allow_nan(X, Y, missing_values=missing_values)
    missing_X = _get_mask(X, missing_values)
    missing_Y = missing_X if Y is X else _get_mask(Y, missing_values)
    
    if X is Y:
        X_is_Y = True
    else:
        X_is_Y = False
    
    X[missing_X] = 0
    Y[missing_Y] = 0

    present_X = ~missing_X
    present_Y = present_X if X_is_Y else ~missing_Y
    
    singlerow_X = np.dot(X, present_Y.T)
    singlerow_Y = np.dot(Y, present_X.T)
    Y = Y.T
    distances = singlerow_X - 2 * np.dot(X, Y) + singlerow_Y.T
    
    if X_is_Y:
        np.fill_diagonal(distances, 0.0)
    
    X = present_X.astype(np.float32)
    Y = present_Y.T.astype(np.float32)
    present_count = np.dot(X, Y)    
    distances[present_count == 0] = np.nan
    np.maximum(1, present_count, out=present_count)
    distances /= present_count
    
    return distances

def distance_mat(first, second=None, dist_func = 'AP'):
    """                                                                                       
    Distance Matrix Computation Function between two different arrays.
    
    Parameters                                                                                
    ----------                                                                                
    first       : (m, n1) array
                  First genome matrix for a chosen ancestry. Indicates which genetic encoding
                  is present for individual n at position m, or NaN if position is masked.
                  
    second      : (m, n2) array
                  Second genome matrix for a chosen ancestry. Indicates which genetic encoding
                  is present for individual n at position m, or NaN if position is masked.
                  
    dist_func   : string
                  Distance function utilized in computation. Defaulted to be 'AP'.
                  Options to choose from are: 'Manhattan', 'RMS', 'AP'
                                                                                
    Returns                                                                                   
    -------                                                                                   
    distance   : (n1, n2) array                                                                       
                 Computed distance between two individuals i of first and j of second provided at entry (i, j).
    """
    start = time.time()
    first = first.T
    first = first.astype(np.float32)
    
    if second is not None:
        second = second.T
        second = second.astype(np.float32)
        if second.shape[0] == 0:
            logging.info("Distance Matrix building: --- %s seconds ---" % (time.time() - start))
            return np.array([[]] * first.shape[0])
        if first.shape[0] == 0:
            logging.info("Distance Matrix building: --- %s seconds ---" % (time.time() - start))
            return np.array([[]] * second.shape[0]).T
        
    if first.shape[0] == 0:
        logging.info("Distance Matrix building: --- %s seconds ---" % (time.time() - start))
        return np.array([[]]).T.dot(np.array([[]]))
    
    if (dist_func == 'Manhattan'):
        distance = nan_manhattan_distances(first, second)   
        
    elif (dist_func == 'RMS'):
        distance = nan_rms_distances(first, second)
        
    elif (dist_func == 'AP'):
        distance = nan_ap_distances(first, second)
            
    else:
        logging.info("Distance Function Undefined -- Defaulted to AP Distance")
        distance = nan_ap_distances(first, second)
    logging.info("Distance Matrix building: --- %s seconds ---" % (time.time() - start))
    
    return distance


def intersection(lst1, lst2):
    second_set = set(lst2)
    return [item for item in lst1 if item in second_set]  

def binary_intersection(rs_ID_list):
    """                                                                                       
    Intersecting Positions Calculation between two arrays:
    
    Parameters                                                                                
    ----------                                                                                
    rs_ID_list  : (num_arrays, ) list 
        List of rs IDs for each of the processed arrays.
                                                                                
    Returns                                                                                   
    -------                                                                                   
    binary   : (num_arrays, num_arrays) list                                                                      
        Entry (i, j) contains an array of intersecting rs IDs between array i,
        and array j.
    """
    binary = []
    for i in range(0,len(rs_ID_list)):
        binary.append([1]*(i+1))
        first = list(rs_ID_list[i])
        for j in range(i+1, len(rs_ID_list)):
            second = list(rs_ID_list[j])
            intersect = intersection(first, second)
            binary[i].append(intersect)
            
    for i in range(len(binary)):
        logging.info("Array %s", i+1)
        for j in range(i+1,len(binary[i])):
            logging.info("Intersect with %s : %s", j+1, len(binary[i][j]))
            
    return binary

def build_overlap(overlap, array1_ID, array2_ID, array1, array2):
    '''
    Build Overlap Function.
    
    Parameters                                                                                
    ----------                                                                                
    overlap  : List of rs IDs in common between the two arrays.
    array1_ID: List of all rs IDs in the first array.
    array2_ID: List of all rs IDs in the second array.
    array1   : Masked genetic matrix for the first array.
    array2   : Masked genetic matrix for the second array.

    Returns                                                                                   
    -------                                                                                   
    overlap_mat   : array representing the combined genetic matrix of 
                    individuals in both arrays across their common snps.
    '''
    overlap_set = set(overlap)
    id_to_idx2 = {}
    for idx, vid in enumerate(array2_ID):
        if vid not in id_to_idx2:
            id_to_idx2[vid] = idx
    seen = set()
    index_1 = []
    index_2 = []
    for idx1, vid in enumerate(array1_ID):
        if vid in overlap_set and vid in id_to_idx2 and vid not in seen:
            seen.add(vid)
            index_1.append(idx1)
            index_2.append(id_to_idx2[vid])
    idx1_arr = np.asarray(index_1, dtype=np.intp)
    idx2_arr = np.asarray(index_2, dtype=np.intp)
    return [array1[idx1_arr], array2[idx2_arr]]


def _as_id_array(ids, ref_ids):
    ref_arr = np.asarray(ref_ids)
    if ref_arr.dtype == object:
        arr = np.empty(len(ids), dtype=object)
        arr[:] = list(ids)
        return arr
    return np.asarray(ids)


def overlap_blocks(
    ancestry,
    ref_col,
    ref_row,
    num_arrays,
    rs_ID_list,
    binary,
    masks,
):
    """                                                                                       
    Binary Intersection Array Computation:
    
    Parameters                                                                                
    ---------- 
    ancestry    : integer
                  Ancestry of interest to perform distance matrix computation on.
    ref_col     : integer
                  Column of reference for conversion calculation.
    ref_row     : integer
                  Row of reference for conversion calculation.
    num_arrays  : integer
                  Number of arrays in dataset.
    rs_ID_list  : (num_arrays, ) list 
                  List of rs IDs for each of the processed arrays.
    binary      : (num_arrays, num_arrays) list                                                                      
                  Entry (i, j) contains an array of intersecting rs IDs between array i,
                  and array j.
    masks       : (num_arrays, ) list                                                                          
                  List of masked matrices for each ancestries at each given array.
                                                                   
    Returns                                                                                   
    -------                                                                                   
    overlap   : (num_arrays, num_arrays) list
                Sets of overlapping matrices between two arrays across common snps
    """    
    overlap = []
    for i in range(num_arrays):
        overlap.append([1] * i)
        for j in range(i, num_arrays):
            if j == 0:
                ind = np.where(np.isin(rs_ID_list[j], _as_id_array(binary[ref_row][ref_col], rs_ID_list[j])))[0]
                overlap[i].append(masks[j][ancestry][ind, :])
            elif j == i:
                ind = np.where(np.isin(rs_ID_list[j], _as_id_array(binary[ref_row][j], rs_ID_list[j])))[0]
                overlap[i].append(masks[j][ancestry][ind, :])
            else:
                overlap[i].append(
                    build_overlap(
                        binary[i][j],
                        rs_ID_list[i],
                        rs_ID_list[j],
                        masks[i][ancestry],
                        masks[j][ancestry],
                    )
                )
    return overlap


def convert(overlap_1, overlap_2, array, rs_IDs, distance_type):
    '''
    Build Overlap Function.
    
    Parameters                                                                                
    ----------                                                                                
    overlap_1      : First set of overlapping positions between two arrays.
    overlap_2      : Second set of overlapping positions between two arrays.
    array          : Combined matrix of two arrays individuals across common snps.
    rs_IDs         : List of all positions present in array. 
    distance_type  : Distance function utilized in computation. Defaulted to be 'AP'.
                     Options to choose from are: 'Manhattan', 'RMS', 'AP'

    Returns                                                                                   
    -------                                                                                   
    [reg.coef_, reg.intercept_]   : conversion matrix for distance matrix.
    
    '''
    ind1 = np.where(np.isin(rs_IDs, _as_id_array(overlap_1, rs_IDs)))[0]
    ind2 = np.where(np.isin(rs_IDs, _as_id_array(overlap_2, rs_IDs)))[0]   
    
    logging.info("--- Number of overlapping positions: --- %s", len(ind1))
    logging.info("--- array shape: %s, array[ind1] shape: %s, array[ind2] shape: %s ---",
                 array.shape, array[ind1].shape, array[ind2].shape)
    dist1 = distance_mat(first=array[ind1], dist_func=distance_type)
    dist2 = distance_mat(first=array[ind2], dist_func=distance_type)

    dist1 = np.reshape(dist1, (dist1.size, 1)).flatten()
    dist2 = np.reshape(dist2, (dist2.size, 1)).flatten()
    
    remove1 = np.argwhere(np.isnan(dist1)).flatten()
    remove2 = np.argwhere(np.isnan(dist2)).flatten()
    remove = np.array(list(set(remove1) | set(remove2)), dtype = np.int32)
    
    dist1 = np.delete(dist1, remove)
    dist2 = np.delete(dist2, remove)
    
    dist1 = np.reshape(dist1, (dist1.size, 1))
    dist2 = np.reshape(dist2, (dist2.size, 1))

    reg = LinearRegression().fit(dist1, dist2)
    
    coef = float(np.asarray(reg.coef_).reshape(-1)[0])
    intercept = float(np.asarray(reg.intercept_).reshape(-1)[0])
    score = float(reg.score(dist1, dist2))
    return [coef, intercept, score]

def conversion_metrics(
    ancestry,
    ref_col,
    ref_row,
    num_arrays,
    rs_ID_list,
    binary,
    masks,
    distance_type,
):
    """                                                                                       
    Conversion Matrix Computation Function:
    
    Parameters                                                                                
    ---------- 
    ancestry       : integer
                    Ancetry of interest to perform distance matrix computation on.
    ref_col        : integer
                    Column of reference for conversion calculation.
    ref_row        : integer
                     Row of reference for conversion calculation.
    num_arrays     : integer
                     Number of arrays in dataset.
    rs_ID_list     : (num_arrays, ) list 
                     List of rs IDs for each of the processed arrays.
    binary         : (num_arrays, num_arrays) list                                                                      
                    Entry (i, j) contains an array of intersecting rs IDs between array i,
                    and array j.
    masks          : (num_arrays, ) list                                                                          
                     List of masked matrices for each ancestries at each given array.
    distance_type  : string
                     Distance function utilized in computation. Defaulted to be 'AP'.
                     Options to choose from are: 'Manhattan', 'RMS', 'AP'
                                                                   
    Returns                                                                                   
    -------                                                                                   
    conversion  : (num_arrays, num_arrays) list
                  Conversion coefficients for each of the arrays in our dataset.
    intercept   : (num_arrays, num_arrays) list
                  Conversion intercepts for each of the arrays in our dataset.
    """
    conversion = np.ones((num_arrays, num_arrays))
    intercept = np.zeros((num_arrays, num_arrays))

    for j in range(ref_col + 1, num_arrays):
        for i in range(j + 1):
            if i == ref_col:
                conv_list = convert(
                    binary[i][j],
                    binary[ref_row][ref_col],
                    masks[i][ancestry],
                    rs_ID_list[i],
                    distance_type,
                )
                conversion[i][j] = conv_list[0]
                intercept[i][j] = conv_list[1]
            elif i == ref_row:
                conv_list = convert(
                    binary[i][j],
                    binary[ref_row][ref_col],
                    masks[i][ancestry],
                    rs_ID_list[i],
                    distance_type,
                )
                conversion[i][j] = conv_list[0]
                intercept[i][j] = conv_list[1]
            elif i != j:
                conv_list = convert(
                    binary[i][j],
                    binary[ref_row][j],
                    masks[j][ancestry],
                    rs_ID_list[j],
                    distance_type,
                )
                conversion[i][j] = conv_list[0]
                intercept[i][j] = conv_list[1]
            else:
                conversion[i][j] = conversion[ref_row][j]
                intercept[i][j] = intercept[ref_row][j]

    # Symmetric:
    for i in range(conversion.shape[0]):
        for j in range(conversion.shape[1]):
            conversion[j][i] = conversion[i][j]
            intercept[j][i] = intercept[i][j]

    return conversion, intercept

def distance_overlap(ref_col, ref_row, num_arrays, overlap, conversion, intercept, distance_type):
    """                                                                                       
    Binary Intersection Distance Matrix Computation:
    
    Parameters                                                                                
    ---------- 
    ref_col     : integer
                  Column of reference for conversion calculation.
    ref_row     : integer
                  Row of reference for conversion calculation.
    num_arrays  : integer
                  Number of arrays in dataset.
    overlap     : (num_arrays, num_arrays) list
                  Sets of overlapping matrices between two arrays across common snps
    conversion  : (num_arrays, num_arrays) list
                  Conversion coefficient estimated from linear fit, to account for the 
                  difference in chosen snps between any two arrays, and the reference
                  arrays determined with a row and column.
    intercept   : (num_arrays, num_arrays) list
                  Conversion intercept estimated from linear fit, to account for the 
                  difference in chosen snps between any two arrays, and the reference
                  arrays determined with a row and column.
    distance_type : string
                  Distance function utilized in computation. Defaulted to be 'AP'.
                  Options to choose from are: 'Manhattan', 'RMS', 'AP'
                                                                                
    Returns                                                                                   
    -------                                                                                   
    dist_lis   : (num_arrays, num_arrays) list                                                                      
        Entry (i, j) contains a distance matrix array of intersecting rs IDs between array i,
        and array j.
    """
    distance_list = []
    for i in range(len(overlap)):
        distance_row = []
        for j in range(len(overlap[0])):
            if (j > i):
                distance_row.append(distance_mat(first=overlap[i][j][0], second=overlap[i][j][1], dist_func=distance_type))
            elif (i == j):
                distance_row.append(distance_mat(first=overlap[i][j], dist_func=distance_type))
            else:
                distance_row.append(1)
        distance_list.append(distance_row)

    # Make distance_list symmetric
    for i in range(len(distance_list)):
        for j in range(len(distance_list[0])):
            if (j < i):
                distance_list[i][j] = distance_list[j][i]
                
#     dist_lis = [[distance_list[0][0],distance_list[0][1]],[distance_list[1][0],distance_list[1][1]], [1, 1], [1, 1, 1]]
    dist_lis = [[distance_list[0][0],distance_list[0][1]],[distance_list[1][0],distance_list[1][1]]]
    for i in range(2,num_arrays):
        dist_lis.append(i*[1])
        
    for j in range(ref_col+1, num_arrays):
        for i in range(j+1):
            if (i == ref_col) or (i == ref_row):
                dist_lis[i].append(conversion[i][j]*distance_list[i][j] + intercept[i][j])
            elif (i != j):
                dist_lis[i].append((distance_list[i][j]*conversion[i][j] + intercept[i][j])*conversion[ref_row][j]+intercept[ref_row][j])
            else:
                dist_lis[i].append(conversion[ref_row][j]*distance_list[i][j] + intercept[ref_row][j])

    # Make distance_list symmetric
    for i in range(len(dist_lis)):
        for j in range(len(dist_lis[0])):
            if (j < i):
                dist_lis[i][j] = dist_lis[j][i].T  
                
    return dist_lis

def combine_dist_mat(distance_list):
    """                                                                                       
    Combine Distance Matrix Function:
    
    Parameters                                                                                
    ---------- 
    distance_list: (num_arrays, num_arrays) list 
                   List of computed distances on individuals of two intersecting arrays 
                   over the same set of snp's.
                                                                                
    Returns                                                                                   
    -------                                                                                   
    dist_mat     : (m, m)                                                                     
                   Combined and converted distance matrix of all individuals in the dataset.
    """
    # Construct Full Distance Matrix over selected individuals of overlap
    dist_mat = distance_list[0][0]
    for i in range(1,len(distance_list[0])):
        dist_mat = np.hstack((dist_mat, distance_list[0][i]))#*conversion[0][i]))

    for i in range(1,len(distance_list)):
        dist_row = distance_list[i][0]
        for j in range(1,len(distance_list[i])):
            if (i == j): 
                dist_row = np.hstack((dist_row, distance_list[i][j]))
            elif (i < j):
                dist_row = np.hstack((dist_row, distance_list[i][j]))
            else: 
                dist_row = np.hstack((dist_row, distance_list[i][j]))
        dist_mat = np.vstack((dist_mat, dist_row))
    return dist_mat

def mean_impute(d):
    d = np.array(d, dtype=float, copy=True)
    if not np.isnan(d).any():
        return d
    n_rows, n_cols = d.shape
    if n_rows == n_cols and n_rows > 1:
        diag_idx = np.arange(n_rows)
        diag_vals = d[diag_idx, diag_idx].copy()
        work = d.copy()
        work[diag_idx, diag_idx] = np.nan
        valid_any = np.isfinite(work)
        global_mean = float(np.nanmean(work)) if np.any(valid_any) else 0.0
        col_means = np.where(
            np.any(valid_any, axis=0),
            np.nanmean(work, axis=0),
            global_mean,
        )
        row_means = np.where(
            np.any(valid_any, axis=1),
            np.nanmean(work, axis=1),
            global_mean,
        )
        both_observed = np.isfinite(work) & np.isfinite(work.T)
        is_symmetric = not np.any(both_observed) or np.allclose(
            work[both_observed], work.T[both_observed], rtol=1e-6, atol=1e-8
        )
        missing = np.isnan(d)
        missing[diag_idx, diag_idx] = False
        if np.any(missing):
            if is_symmetric:
                sym_fill = 0.5 * (row_means[:, None] + col_means[None, :])
                mirror = d.T
                d[missing] = np.where(np.isfinite(mirror[missing]), mirror[missing], sym_fill[missing])
            else:
                fill_matrix = np.broadcast_to(col_means[None, :], d.shape)
                d[missing] = fill_matrix[missing]
        if np.isnan(diag_vals).any():
            d[diag_idx, diag_idx] = np.where(np.isnan(diag_vals), 0.0, diag_vals)
        return d
    imp = SimpleImputer(missing_values=np.nan, strategy='mean')
    imp.fit(d)
    return imp.transform(d)

def additive_impute(d):
    num_missing = np.isnan(d).sum()
    n = d.shape[0]
    while True:
        old_num_missing = num_missing
        for i in range(n):
            for j in range(n):
                if np.isnan(d[i,j]):
                    MinMax = np.nanmax(d)
                    fill_d = False
                    for k in range(n):
                        for l in range(n):
                            if (np.isnan([d[i,k], d[j,k], d[i,l], d[j,l], d[k,l]]) == False).all():
                                fill_d = True
                                Max = max((d[i,k] + d[j,l]), (d[i,l] + d[j,k])) - d[k,l]
                                if Max < MinMax:
                                    MinMax = Max
                    if fill_d:
                        d[i,j] = MinMax
                        num_missing -= 1
        if num_missing == old_num_missing:
            break
    return d

def remove_individuals(dist_mat, groups, weights, ind_IDs):
    n = dist_mat.shape[0]
    if dist_mat.shape[1] != n:
        raise ValueError(f"Distance matrix must be square, got shape {dist_mat.shape}")
    if len(groups) != n or len(weights) != n or len(ind_IDs) != n:
        raise ValueError(
            f"Size mismatch: dist_mat.shape[0]={n}, but groups={len(groups)}, "
            f"weights={len(weights)}, ind_IDs={len(ind_IDs)}"
        )

    if n > 1:
        offdiag_mask = ~np.eye(n, dtype=bool)
        all_offdiag_nan = np.all(np.isnan(dist_mat) | ~offdiag_mask, axis=0)
        keep_inds = np.flatnonzero(~all_offdiag_nan)
    else:
        keep_inds = np.flatnonzero(~np.isnan(dist_mat[:, 0]))

    if len(keep_inds) == 0:
        raise ValueError("No valid individuals remaining after filtering (all have NaN distances)")

    dist_mat = dist_mat[keep_inds, :][:, keep_inds]
    groups = groups[keep_inds]
    weights = weights[keep_inds]
    ind_IDs = ind_IDs[keep_inds]
    return dist_mat, groups, weights, ind_IDs

def mds_transform(
    distance_list,
    groups,
    weights,
    ind_ID_list,
    num_dims,
    num_arrays=1,
    imputation_method="mean",
    return_metadata=False,
):
    """                                                                                       
    Multi-Dimensional Scaling (MDS) Function:
    
    Parameters                                                                                
    ---------- 
    distance_list: (num_arrays, num_arrays) list 
                   List of computed distances on all individuals in the dataset. 
    groups       : (n,) array
                   Corresponding groups for each individual in the dataset.
                   Order is consistent with the order of individuals in the distance matrix.
    weights      : (n,) array
                   Weight assigned to each individual when performing weighted classical MDS.
    ind_ID_list  : list of str
                   List of individual IDs for each of the processed arrays.
    num_dims     : int
                   Number of MDS dimensions to return.
    num_arrays   : int
                   Total number of arrays in the dataset.
                                                                                 
    Returns                                                                                   
    -------                                                                                   
    np.ndarray of shape (n, num_dims)
        The MDS embedding for the n individuals across the requested dimensions.
    """
    if num_arrays == 1 and not isinstance(ind_ID_list, (list, tuple)):
        ind_IDs = np.asarray(ind_ID_list)
        ind_id_arrays = [ind_IDs]
    else:
        ind_id_arrays = [np.asarray(ids) for ids in ind_ID_list]
        ind_IDs = ind_id_arrays[0]
        for i in range(1, num_arrays):
            ind_IDs = np.hstack((ind_IDs, ind_id_arrays[i]))

    dist_mat = combine_dist_mat(distance_list)
    dist_mat, groups, weights, ind_IDs = remove_individuals(dist_mat, groups, weights, ind_IDs)

    if imputation_method == "mean":
        dist_mat = mean_impute(dist_mat)
    elif imputation_method == "additive":
        dist_mat = additive_impute(dist_mat)
    else:
        raise ValueError(
            f"Invalid imputation method: {imputation_method}. "
            "Expected 'mean' or 'additive'."
        )

    dist_transformed = weighted_cmdscale(dist_mat, weights, num_dims)

    if num_arrays == 1:
        array_labels = np.ones(ind_IDs.shape[0], dtype=int)
    else:
        array_labels = np.zeros(ind_IDs.shape[0], dtype=int)
        for i in range(num_arrays):
            in_this_array = np.isin(ind_IDs, ind_id_arrays[i])
            array_labels[in_this_array] = i + 1

    if return_metadata:
        return dist_transformed[:, :num_dims], ind_IDs, groups, array_labels
    return dist_transformed[:, :num_dims]
