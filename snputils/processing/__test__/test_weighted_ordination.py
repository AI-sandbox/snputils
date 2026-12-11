import numpy as np
import pytest
from sklearn.decomposition import TruncatedSVD

from snputils.processing._utils.mds_distance import demean, weighted_cmdscale
from snputils.processing.mdpca import mdPCA


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_mds_handles_asymmetric_distances(dtype):
    rng = np.random.default_rng(45)
    distances = rng.uniform(0.1, 1.0, (24, 24)).astype(dtype)
    np.fill_diagonal(distances, 0)
    weights = np.linspace(0.2, 3.0, 24)
    center = np.eye(24) - np.ones((24, 24)) / 24
    centered = demean(-center @ (distances ** 2) @ center / 2, weights / weights.sum())
    scaling = np.diag(np.sqrt(weights))
    model = TruncatedSVD(4, algorithm="arpack", random_state=59).fit(scaling @ centered @ scaling)
    expected = np.linalg.solve(scaling, model.components_.T)
    actual = weighted_cmdscale(distances, weights, 4)
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, rtol=1e-6, atol=1e-8)


def test_weighted_pca_nonuniform_weights_and_missingness(tmp_path):
    rng = np.random.default_rng(27)
    x = rng.random((16, 37))
    x[rng.random(x.shape) < .18] = np.nan
    weights = np.linspace(.5, 3., 16)
    model = mdPCA()
    c, _, _ = model._cov(np.ma.masked_invalid(x))
    c = model._demean(c, weights / weights.sum())
    scale = np.diag(np.sqrt(weights))
    svd = TruncatedSVD(3, algorithm="arpack", random_state=7).fit(scale @ c @ scale)
    expected = np.linalg.solve(scale, svd.components_.T) * np.sqrt(svd.singular_values_)
    path = tmp_path / "cov.npy"
    actual = model._weighted_cov_pca(x, weights, path, 3)
    np.testing.assert_allclose(np.load(path), c, atol=1e-7)
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, atol=1e-7)


def test_zero_weight_remains_singular_in_weighted_ordination():
    rng = np.random.default_rng(15)
    data = rng.normal(size=(8, 30))
    distances = np.linalg.norm(data[:, None, :] - data[None, :, :], axis=2)
    weights = np.ones(8)
    weights[3] = 0
    with pytest.raises(np.linalg.LinAlgError):
        weighted_cmdscale(distances, weights, 2)
    with pytest.raises(np.linalg.LinAlgError):
        mdPCA()._weighted_cov_pca(data, weights, None, 2)
