import numpy as np
from snputils import PCA, SNPObject

def test_ordered_noncontiguous_subset():
    rng = np.random.default_rng(42)
    data = rng.integers(0,2,(140,60,2),dtype=np.int8)
    samples = np.array([f"x{i}" for i in range(60)])
    full = SNPObject(genotypes=data,samples=samples)
    si = [4,0,7,3,1]
    vi = [81,2,119,15,3,80]
    full.genotypes[22,22] = -1
    p = PCA(n_components=3)
    p.fit_transform(full,samples_subset=si,snps_subset=vi)
    np.testing.assert_array_equal(p.X_,data[vi][:,si].mean(axis=2).T)
    np.testing.assert_array_equal(p.samples_,samples[si])
