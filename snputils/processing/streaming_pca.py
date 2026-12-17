"""Exact, variant-block PCA for cohorts with many more variants than samples."""

import hashlib
import operator
from collections import Counter

import numpy as np
from pandas import NA, NaT

from .pca import PCA, _PCAInput
from snputils._utils.genotypes import _genotype_exclusions
from snputils.snp.genobj.snpobj import _is_missing_variant_id
from snputils.snp.io.read.pgen import PGENReader

_ASCII_SPACE_STR = " \t\n\x0b\x0c\r\x1c\x1d\x1e\x1f"
_ASCII_SPACE_BYTES = b" \t\n\x0b\x0c\r\x1c\x1d\x1e\x1f"
_FINGERPRINT_DTYPE = np.dtype([("hi", "<u8"), ("lo", "<u8")])
_DIGEST_VERSION = 2


class StreamingPCA:
    """Fit exact PCs from repeatable readers yielding variant-major SNPObject blocks.

    The fit makes two passes over the same variants. Working memory includes
    a square sample (or haplotype) Gram matrix, one genotype block, and the
    retained variant means and loadings. Projection needs one pass. Use
    reader options to select the same variants and genotype mode on each
    pass. Chunks must include unique sample IDs (or unique family and individual
    ID pairs) and variant IDs or genomic loci.
    The combined ID, locus and allele fields must distinguish each variant.
    Projection requires nonmissing REF and ALT for every variant in both
    the fitted and projected cohorts. Fitting alone can omit those fields.
    With average_haplotypes=False, fitting and projection check the phase of
    selected PGEN heterozygotes by default. Set assume_uniform_phase=True only
    for inputs known to be fully phased.
    The first pass stores one temporary identity fingerprint per variant.
    The Gram solver supports components with numerically positive variance.
    """

    def __init__(self, n_components=2, average_haplotypes=True):
        self.n_components = operator.index(n_components)
        if self.n_components < 1:
            raise ValueError("n_components must be positive.")
        self.average_haplotypes = average_haplotypes

    def _blocks(self, reader, chunk_size, reader_options, variants):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if not self.average_haplotypes and isinstance(reader, PGENReader):
            reader_options = {"assume_uniform_phase": False, **reader_options}
        prep = PCA()
        samples = None
        for chunk in reader.iter_read(chunk_size=chunk_size, **reader_options):
            if chunk.genotypes is None and self.average_haplotypes and getattr(chunk, "calldata_gp", None) is not None:
                chunk = chunk._with_probability_calls()
            if chunk.genotypes is None:
                raise ValueError("Each PCA block must contain genotype calls.")
            excluded = _genotype_exclusions(chunk.genotypes, getattr(chunk, "calldata_ploidy", None))
            if excluded is not None and excluded.any():
                raise ValueError("PCA does not support missing genotype values.")
            if len(chunk.genotypes) == 0:
                continue
            if chunk.samples is None:
                raise ValueError("Streaming PCA requires sample IDs.")
            if np.ma.is_masked(chunk.samples):
                raise ValueError("Streaming PCA requires nonmissing sample IDs.")
            ids = np.asarray(chunk.samples)
            if ids.shape != (chunk.genotypes.shape[1],):
                raise ValueError("Sample IDs must match the genotype sample axis.")
            if ids.dtype == object and any(iid is np.ma.masked for iid in ids):
                raise ValueError("Streaming PCA requires nonmissing sample IDs.")
            fids = chunk.sample_fid
            if fids is not None and np.shape(fids) != ids.shape:
                raise ValueError("Family IDs must match the genotype sample axis.")
            if fids is not None:
                fids = np.array(
                    [None if fid is np.ma.masked or _is_missing_variant_id(fid) else fid for fid in fids],
                    dtype=object,
                )
            if samples is None:
                if any(_is_missing_variant_id(iid) for iid in ids):
                    raise ValueError("Streaming PCA requires nonmissing sample IDs.")
                keys = ids if fids is None else zip(fids, ids)
                if len(set(keys)) != len(ids):
                    raise ValueError("Sample identities must be unique. Supply family IDs for repeated individual IDs.")
                if fids is not None and any(fid is None for fid in fids):
                    counts = Counter(ids)
                    if any(fid is None and counts[iid] > 1 for fid, iid in zip(fids, ids)):
                        raise ValueError("Repeated individual IDs require unique, nonmissing family IDs.")
                samples = ids.copy()
                families = None if fids is None else fids.copy()
                haplotype_shape = chunk.genotypes.shape[2:]
            elif (haplotype_shape != chunk.genotypes.shape[2:] or not np.array_equal(samples, ids)
                  or not np.array_equal(families, fids)):
                raise ValueError("Sample order or genotype mode changed between blocks.")
            variants.update(chunk)
            matrix = prep._prepare_matrix(_PCAInput(chunk, self.average_haplotypes, None, None))
            yield np.asarray(matrix), samples, families, haplotype_shape

    def fit_transform(self, reader, *, chunk_size=1024, **reader_options):
        """Fit and return training scores. The reader must support two identical passes."""
        first = _VariantDigest(check_unique=True)
        gram = None
        n_variants = 0
        values = hashlib.sha256()
        for matrix, samples, families, haplotype_shape in self._blocks(reader, chunk_size, reader_options, first):
            if gram is None:
                fit_samples, fit_families, fit_haplotype_shape = samples, families, haplotype_shape
                gram = np.zeros((len(matrix), len(matrix)), dtype=np.float64)
            n_variants += matrix.shape[1]
            values.update(matrix.T.tobytes())
            _center_training_block(matrix)
            gram += matrix @ matrix.T
        first.verify_unique()
        fitted_identity = first.digest()
        has_complete_alleles = first.has_complete_alleles
        del first  # Release the uniqueness buffer before the eigensolve and second pass.
        if gram is None:
            raise ValueError("No variants in the PCA input.")
        k = self.n_components
        if k > min(n_variants, len(gram) - 1):
            raise ValueError("n_components exceeds the maximum centered matrix rank.")
        eigenvalues, basis = np.linalg.eigh(gram)
        eigenvalues = eigenvalues[-k:][::-1]
        if eigenvalues[-1] <= np.finfo(float).eps * max(gram.shape[0], n_variants) * eigenvalues[0]:
            raise ValueError("Requested PCs exceed the numerical rank of the genotype matrix.")
        singular = np.sqrt(eigenvalues)
        basis = basis[:, -k:][:, ::-1].copy()
        loadings = np.empty((k, n_variants))
        means = np.empty(n_variants)
        offset = 0
        second = _VariantDigest()
        second_values = hashlib.sha256()
        for matrix, samples, families, haplotype_shape in self._blocks(reader, chunk_size, reader_options, second):
            stop = offset + matrix.shape[1]
            if (stop > n_variants or haplotype_shape != fit_haplotype_shape
                    or not np.array_equal(fit_samples, samples) or not np.array_equal(fit_families, families)):
                raise ValueError("PCA input changed between fitting passes.")
            second_values.update(matrix.T.tobytes())
            means[offset:stop] = _center_training_block(matrix)
            loadings[:, offset:stop] = (basis.T @ matrix) / singular[:, None]
            offset = stop
        if (offset != n_variants or fitted_identity != second.digest()
                or values.digest() != second_values.digest()):
            raise ValueError("PCA input changed between fitting passes.")

        # Use the sign of the largest loading to orient each component.
        sign = np.sign(loadings[np.arange(k), np.argmax(np.abs(loadings), axis=1)])
        self.components_ = loadings * sign[:, None]
        self.mean_ = means
        self.singular_values_ = singular
        self.explained_variance_ = eigenvalues / (len(gram) - 1)
        self._haplotype_shape = fit_haplotype_shape
        self._average_haplotypes = self.average_haplotypes
        self._variants = fitted_identity
        self._has_complete_alleles = has_complete_alleles
        self._digest_version = _DIGEST_VERSION
        self.samples_ = fit_samples
        self.sample_fid_ = fit_families
        if fit_haplotype_shape and not self.average_haplotypes:
            self.samples_ = np.repeat(fit_samples, fit_haplotype_shape[0])
            if fit_families is not None:
                self.sample_fid_ = np.repeat(fit_families, fit_haplotype_shape[0])
        return basis * (singular * sign)

    def transform(self, reader, *, chunk_size=1024, **reader_options):
        """Project a cohort with matching variant identity, order, and nonmissing REF and ALT."""
        if not hasattr(self, "components_"):
            raise ValueError("Fit the PCA model before projecting.")
        if getattr(self, "_digest_version", None) != _DIGEST_VERSION:
            raise ValueError("Refit this PCA model to verify variant metadata.")
        # Older fits can still verify alleles by matching the complete projection digest.
        if not getattr(self, "_has_complete_alleles", all(self._variants[0][-2:])):
            raise ValueError("Refit the PCA model with nonmissing REF and ALT for every variant before projecting.")
        variants = _VariantDigest()
        offset = 0
        scores = None
        for matrix, _, _, haplotype_shape in self._blocks(reader, chunk_size, reader_options, variants):
            if not variants.has_complete_alleles:
                raise ValueError("Projection requires nonmissing REF and ALT for every variant.")
            stop = offset + matrix.shape[1]
            if (stop > len(self.mean_) or haplotype_shape != self._haplotype_shape or
                    self.average_haplotypes != self._average_haplotypes):
                raise ValueError("Projection genotype mode or variant count differs from the fit.")
            if scores is None:
                scores = np.zeros((len(matrix), len(self.components_)))
            matrix -= self.mean_[offset:stop]
            scores += matrix @ self.components_[:, offset:stop].T
            offset = stop
        if offset != len(self.mean_) or variants.digest() != self._variants:
            raise ValueError("Projection variants must match the fitted variants in identity and order, including REF and ALT.")
        return scores


def _center_training_block(matrix):
    means = matrix.mean(axis=0)
    if len(matrix):
        # A rounded mean of repeated fractional dosages can invent a nonzero PC.
        constant = matrix.min(axis=0) == matrix.max(axis=0)
        means[constant] = matrix[0, constant]
    matrix -= means
    return means


def _escape_field_bytes(raw):
    if b"\x02" in raw:
        raw = raw.replace(b"\x02", b"\x02\x02")
    if b"\x00" in raw:
        raw = raw.replace(b"\x00", b"\x02\x00")
    if b"\x01" in raw:
        raw = raw.replace(b"\x01", b"\x02\x01")
    return raw


def _encode_variant_scalar(value):
    """Canonical tag/escape encoding for one metadata field value."""
    if value is np.ma.masked or value is NA or value is NaT:
        return b"\x01", False
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if _is_missing_variant_id(value):
        return b"\x01", False
    encoded = (value if isinstance(value, str) else str(value)).encode("utf-8")
    return b"\x00" + _escape_field_bytes(encoded), True


def _encode_variant_column(column, n, *, need_rows):
    """Encode a present metadata column into canonical bytes matching `_encode_variant_scalar`."""
    if n == 0:
        return b"", True, ("str" if need_rows else None), ([] if need_rows else None)

    is_masked = isinstance(column, np.ma.MaskedArray)
    if is_masked and not np.ma.is_masked(column):
        column = np.asarray(column)
        is_masked = False

    if not is_masked:
        arr = np.asarray(column)
        kind = arr.dtype.kind
        if kind in "iu":
            vals = list(map(str, arr.tolist()))
            payload = ("\x00" + "\x00".join(vals)).encode("ascii")
            return payload, True, ("str" if need_rows else None), (vals if need_rows else None)
        if kind in "UO":
            vals = arr.tolist()
            try:
                joined = "\x00" + "\x00".join(vals)
            except TypeError:
                pass
            else:
                if vals[0] == "." and len(joined) == 2 * n and joined == "\x00." * n:
                    return b"\x01" * n, False, ("missing" if need_rows else None), None
                if (joined.count("\x00") == n
                        and "\x01" not in joined and "\x02" not in joined
                        and "\x00\x00" not in joined and vals[-1] != ""
                        and "\x00.\x00" not in joined and vals[-1] != "."
                        and joined.isascii()
                        and not any(ch in joined for ch in _ASCII_SPACE_STR)):
                    return (joined.encode("ascii"), True,
                            ("str" if need_rows else None), (vals if need_rows else None))
        elif kind == "S":
            vals = arr.tolist()
            joined = b"\x00" + b"\x00".join(vals)
            if vals[0] == b"." and len(joined) == 2 * n and joined == b"\x00." * n:
                return b"\x01" * n, False, ("missing" if need_rows else None), None
            if (joined.count(b"\x00") == n
                    and b"\x01" not in joined and b"\x02" not in joined
                    and b"\x00\x00" not in joined and vals[-1] != b""
                    and b"\x00.\x00" not in joined and vals[-1] != b"."
                    and joined.isascii()
                    and not any(ch in joined for ch in _ASCII_SPACE_BYTES)):
                return (joined, True,
                        ("bytes" if need_rows else None), (vals if need_rows else None))

    encoded_fields = []
    known = np.empty(n, dtype=bool)
    for i in range(n):
        field_bytes, is_known = _encode_variant_scalar(column[i])
        encoded_fields.append(field_bytes)
        known[i] = is_known
    payload = b"".join(encoded_fields)
    if known.all():
        known_out = True
    elif not known.any():
        known_out = False
    else:
        known_out = known
    return (payload, known_out,
            ("encoded" if need_rows else None), (encoded_fields if need_rows else None))


class _VariantDigest:
    """Hash variant fields by column so changing block boundaries is harmless."""

    fields = ("variants_id", "variants_chrom", "variants_pos", "variants_ref", "variants_alt")

    def __init__(self, *, check_unique=False):
        self.check_unique = check_unique
        self.columns = [hashlib.sha256() for _ in self.fields]
        self.present = None
        self.has_complete_alleles = True
        self._fingerprints = bytearray() if check_unique else None

    def update(self, chunk):
        n = len(chunk.genotypes)
        columns = []
        for field in self.fields:
            column = getattr(chunk, field, None)
            shape = np.shape(column)
            if n and shape == (0,):
                column = None
            elif column is not None and shape != (n,):
                raise ValueError("Each variant field must have one value per genotype row.")
            columns.append(column)
        present = tuple(column is not None for column in columns)
        if self.present is None:
            self.present = present
        elif present != self.present:
            raise ValueError("Variant metadata fields changed between blocks.")
        known_specs = []
        row_specs = []
        for h, column in zip(self.columns, columns):
            if column is None:
                known_specs.append(False)
                continue
            payload, known_spec, row_kind, row_data = _encode_variant_column(
                column, n, need_rows=self.check_unique
            )
            h.update(payload)
            known_specs.append(known_spec)
            if self.check_unique:
                row_specs.append((row_kind, row_data))

        self.has_complete_alleles &= known_specs[3] is True and known_specs[4] is True
        k0, k1, k2 = known_specs[0], known_specs[1], known_specs[2]
        if k0 is True or (k1 is True and k2 is True):
            pass
        elif k0 is False and (k1 is False or k2 is False):
            if n > 0:
                raise ValueError("Each variant requires an ID or a complete genomic locus.")
        else:
            m0 = np.full(n, k0, dtype=bool) if isinstance(k0, bool) else k0
            m1 = np.full(n, k1, dtype=bool) if isinstance(k1, bool) else k1
            m2 = np.full(n, k2, dtype=bool) if isinstance(k2, bool) else k2
            if not np.all(m0 | (m1 & m2)):
                raise ValueError("Each variant requires an ID or a complete genomic locus.")

        if self.check_unique and n > 0:
            self._append_row_fingerprints(row_specs, n)

    def _append_row_fingerprints(self, row_specs, n):
        b2 = hashlib.blake2b
        if all(kind == "str" for kind, _ in row_specs):
            str_cols = [data for _, data in row_specs]
            if len(str_cols) == 1:
                self._fingerprints.extend(
                    b"".join(b2(("\x00" + v).encode("ascii"), digest_size=16).digest() for v in str_cols[0])
                )
            elif len(str_cols) == 5:
                c0, c1, c2, c3, c4 = str_cols
                self._fingerprints.extend(
                    b"".join(
                        b2(f"\x00{v0}\x00{v1}\x00{v2}\x00{v3}\x00{v4}".encode("ascii"), digest_size=16).digest()
                        for v0, v1, v2, v3, v4 in zip(c0, c1, c2, c3, c4)
                    )
                )
            else:
                self._fingerprints.extend(
                    b"".join(
                        b2(("\x00" + "\x00".join(row)).encode("ascii"), digest_size=16).digest()
                        for row in zip(*str_cols)
                    )
                )
            return

        if (len(row_specs) == 5 and row_specs[0][0] == "missing"
                and all(kind == "str" for kind, _ in row_specs[1:])):
            _, c1, c2, c3, c4 = (data for _, data in row_specs)
            self._fingerprints.extend(
                b"".join(
                    b2(f"\x01\x00{v1}\x00{v2}\x00{v3}\x00{v4}".encode("ascii"), digest_size=16).digest()
                    for v1, v2, v3, v4 in zip(c1, c2, c3, c4)
                )
            )
            return

        byte_cols = []
        for kind, data in row_specs:
            if kind == "encoded":
                byte_cols.append(data)
            elif kind == "str":
                byte_cols.append([b"\x00" + s.encode("ascii") for s in data])
            elif kind == "bytes":
                byte_cols.append([b"\x00" + b for b in data])
            else:
                byte_cols.append([b"\x01"] * n)
        self._fingerprints.extend(
            b"".join(b2(b"".join(row), digest_size=16).digest() for row in zip(*byte_cols))
        )

    def verify_unique(self):
        if self._fingerprints is None or len(self._fingerprints) <= 16:
            return
        arr = np.frombuffer(self._fingerprints, dtype=_FINGERPRINT_DTYPE)
        arr.sort()
        if np.any(arr[1:] == arr[:-1]):
            raise ValueError("Duplicate variant identity. Supply distinguishing IDs, loci or alleles.")

    def digest(self):
        return self.present, tuple(h.digest() for h in self.columns)
