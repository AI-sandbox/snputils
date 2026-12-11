<p align="center">
  <a href="https://snputils.org">
    <img src="https://raw.githubusercontent.com/AI-sandbox/snputils/refs/heads/main/assets/logo.png" width="300" alt="snputils logo">
  </a>
</p>

# snputils: A Python Library for Processing Genetic Variation and Population Structure

[![License BSD-3](https://img.shields.io/pypi/l/snputils.svg?color=green)](https://github.com/ai-sandbox/snputils/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/snputils.svg?color=green)](https://pypi.org/project/snputils)
[![Python Version](https://img.shields.io/pypi/pyversions/snputils.svg?color=green)](https://python.org)
[![Test, Docs & Publish](https://github.com/AI-sandbox/snputils/actions/workflows/ci-cd.yml/badge.svg?event=release)](https://github.com/AI-sandbox/snputils/actions/workflows/ci-cd.yml)

**snputils** is a Python package designed to ease the processing and analysis of genomic datasets, while handling all the complexities of different genome formats and operations very efficiently. The library provides robust tools for handling sequencing and ancestry data, with a focus on performance, ease of use, and advanced visualization capabilities.

[Read the paper](https://doi.org/10.1093/molbev/msag291) in *Molecular Biology and Evolution*.

Developed in collaboration between Stanford University's Department of Biomedical Data Science, UC Santa Cruz Genomics Institute, and more collaborators worldwide.

**snputils** is stable and ready for production workflows. The core API is documented, tested, and suitable for day-to-day genomic analysis. The project is actively maintained: we ship regular releases, welcome contributions, and continue to extend format support, analyses, and performance.

## Why snputils?

- One API across genotype, local ancestry, global ancestry, phenotype, and IBD data
- Fast readers and writers for common population-genetics formats
- In-memory Python workflows and file-backed CLI workflows in the same package
- Ancestry-aware analyses including PCA and advanced alternatives, admixture mapping, and ancestry-specific allele frequencies
- Built-in plotting for embeddings, local ancestry, admixture, and association results

## Quickstart

Start with a fully self-contained synthetic dataset—no external files or downloads required:

```python
import snputils as su

snp = su.build_synthetic_snp_dataset(
    n_samples=30,
    n_snps=100,
    seed=42,
)

af = snp.allele_freq()
pcs = su.PCA(n_components=2).fit_transform(snp)

print(snp.n_samples, snp.n_snps)
print(af[:5])
print(pcs.shape)
```

### Working with your own files

For file-backed workflows, `read_snp` detects the genotype format from its extension and the other readers load ancestry, phenotype, and IBD data:

```python
import snputils as su

snp = su.read_snp("cohort.vcf.gz")                    # VCF, BCF, BGEN, BED, PGEN
snp = snp.filter_biallelic_variants()
snp.save("cohort.pgen")                               # convert to PGEN

lai = su.read_lai("local_ancestry.msp")               # MSP, FLARE, or .lanc local ancestry
adm = su.read_admixture("admixture_prefix")           # ADMIXTURE-style global ancestry
pheno = su.read_pheno("phenotypes.tsv", col="trait")
ibd = su.read_ibd("segments.hapibd")

pcs = su.PCA(n_components=2).fit_transform(snp)
afr_af = snp.allele_freq(ancestry="AFR", laiobj=lai)
gwas = su.run_gwas(pheno, snp)
admix = su.run_admixture_mapping(pheno, lai)

su.viz.scatter(pcs, "labels.tsv", save_path="pca.png", show=False)
su.viz.chromosome_painting(lai, "chr_paintings/")
su.viz.qq_plot(gwas)
su.viz.manhattan_plot(admix)
```

## Installation

Basic installation using pip:
```bash
pip install snputils
```

### Bioconda

```bash
conda install -c conda-forge -c bioconda snputils

# or

pixi add bioconda::snputils
```

Optionally, for PyTorch-backed features, install with the `[torch]` extra:
```bash
pip install 'snputils[torch]'
```

Optional extras:

- `pip install 'snputils[tests]'` for the test stack
- `pip install 'snputils[docs]'` for local documentation builds
- `pip install 'snputils[demos]'` for notebook demos

## Key Features

### File Format Support

**snputils** provides high-level dispatchers like `read_snp`, `read_lai`, `read_admixture`, `read_pheno`, and `read_ibd`, plus explicit reader and writer classes when you need finer control.

- **VCF**: Support for `.vcf` files
- **BCF**: Read support for `.bcf` files
- **BGEN**: Support for `.bgen` files
- **PLINK1**: Support for `.bed`, `.bim`, `.fam` filesets
- **PLINK2**: Support for `.pgen`, `.pvar`, `.psam` filesets
- **GRG**: Read and write graph-based genome representation files
- **Local Ancestry**: Handle `.msp` (RFMix, Gnomix), FLARE, and admix-kit `.lanc` local ancestry formats
- **Global Ancestry / ADMIXTURE**: Read and write `.Q` and `.P` files
- **IBD**: Read `hap-IBD` and `ancIBD` outputs into a unified object

See the [file I/O guide](docs/user_guide/file-io.md)
for the complete format and compression table.

### Data Objects and Utilities

- **SNPObject** for genotype data, including filtering, saving, allele-frequency helpers, and genotype QC
- **LocalAncestryObject** and **GlobalAncestryObject** for ancestry-aware workflows
- **PhenotypeObject**, **MultiPhenotypeObject**, and **CovariateObject** for trait data
- **IBDObject** for segment filtering and ancestry-restricted trimming
- Synthetic dataset builders for SNP, mdPCA, maasMDS, chromosome-painting, admixture, and GRG examples
- Conversion helpers such as VCF-to-GRG workflows

### Processing & Analysis Tools

- **Basic manipulation**
  - Filter variants and samples, correct SNP flips, and filter ambiguous SNPs
  - Compute cohort and ancestry-specific allele frequencies via `SNPObject.allele_freq(...)`
  - Stream allele frequencies with `snputils.stats.allele_freq_stream(...)` and single-pass window-level local-ancestry allele frequencies with `snputils.stats.ancestry_allele_freq_stream(...)` for memory efficiency
  - Run common genotype QC from `SNPObject`: duplicate sample/variant checks, call-rate filters, MAF/MAC filters, HWE, LD pruning, heterozygosity/inbreeding reports, imputation quality filters, relatedness pruning, and differential missingness by phenotype, cohort, or batch
  - Infer genetic sex from chromosome-X zygosity distributions with the integrated Zigo model via `snputils.sex_check(...)` or `snputils sex-check`

- **Dimensionality reduction**
  - Standard PCA with optional PyTorch acceleration (`PCA`, `TorchPCA`) and exact variant-block streaming PCA (`StreamingPCA`)
  - Missing-data PCA (`mdPCA`)
  - Multi-array ancestry-specific MDS (`maasMDS`)

- **Population-genetic statistics**
  - Compute $D$, $f_2$, $f_3$, $f_4$, the $f_4$-ratio, and $F_{ST}$ (Hudson, Weir-Cockerham, and Tsallis $F_{q}$)
  - Block jackknife standard errors where applicable
  - Optional ancestry masking in relevant workflows

- **Association analysis**
  - GWAS on SNP dosages for binary and quantitative traits
  - Admixture mapping from local ancestry dosage
  - Built-in Manhattan and Q–Q plotting utilities

- **IBD and ancestry-aware trimming**
  - Unified IBD ingestion from common upstream tools
  - Segment filtering and ancestry-restricted trimming using local ancestry

- **Simulation**
  - Lightweight haplotype-based simulation of admixed mosaics from founder haplotypes

### Visualization

- Scatter plots for PCA, mdPCA, and maasMDS embeddings
- Global ancestry bar plots
- Local ancestry visualization
  - Chromosome painting
  - Dataset-level cohort summaries
- Association plots
  - Manhattan plots
  - Q–Q plots

<p align="center">
    <img src="https://raw.githubusercontent.com/AI-sandbox/snputils/refs/heads/main/assets/snputils_composite.png" width="800">
</p>


### Performance

- Fast file I/O through built-in methods or optimized wrappers (e.g., [Pgenlib](https://pypi.org/project/Pgenlib/) for PLINK files)
- Memory-efficient operations using [NumPy](https://numpy.org) and [Polars](https://pola.rs), including streaming workflows
- Optional GPU acceleration via [PyTorch](https://pytorch.org) for computationally intensive tasks
- Support for large-scale genomic datasets through efficient memory management

Our benchmark demonstrates superior performance compared to existing tools:

<p align="center">
    <img src="https://raw.githubusercontent.com/AI-sandbox/snputils/refs/heads/main/benchmark/readers_benchmark.png" width="800">
</p>

*Reading time and peak-memory comparison for chromosome 22 data across different tools. See the [benchmark directory](https://github.com/AI-sandbox/snputils/tree/main/benchmark) for detailed methodology and results.*

## Command-Line Interface

Installing the package provides a `snputils` command for common file-backed workflows:

```bash
snputils --help
snputils --version
```

Available subcommands include:

- `pca`: run standard PCA and save coordinates/components and a scatter plot.
- `mdpca`: run missing-data PCA and save an embedding table.
- `maasmds`: run ancestry-specific MDS and save an embedding table.
- `admixture-map`: run admixture mapping from phenotype and local ancestry files.
- `gwas`: run variant-level association testing from phenotype and genotype files.
- `simulate`: simulate admixed haplotype batches from phased founder haplotypes.
- `plot-manhattan` and `plot-qq`: render association result visualizations.

The Python API remains the full surface for low-level readers/writers, object manipulation, IBD filtering and trimming, f-statistics, allele-frequency helpers, custom visualizations, and notebook-oriented workflows. Use the CLI when a workflow naturally starts from files and produces files; use Python when you need programmatic composition or in-memory objects.

## Public API Highlights

Top-level imports include:

- Readers and objects: `read_snp`, `read_lai`, `read_admixture`, `read_ibd`, `read_pheno`, `SNPObject`, `LocalAncestryObject`, `GlobalAncestryObject`, `IBDObject`
- Analysis: `PCA`, `StreamingPCA`, `mdPCA`, `maasMDS`, `sex_check`, `run_sex_check`, `run_gwas`, `run_admixture_mapping`, `allele_freq_stream`, `ancestry_allele_freq_stream`
- Datasets: `load_dataset`, `available_datasets_list`, `build_synthetic_*`
- Visualization namespace: `snputils.viz`

## Documentation and Examples

- **Documentation**: [docs.snputils.org](https://docs.snputils.org)
- **Quickstart**: [Quickstart guide](https://docs.snputils.org/quickstart.html)
- **Tutorials**: PCA, mdPCA, maasMDS, SNP objects, allele frequency, local ancestry visualization, admixture mapping, and GRG workflows
- **API Reference**: Readers, writers, data objects, processing classes, statistics, datasets, and visualization helpers
- **Issues and feature requests**: [GitHub Issues](https://github.com/AI-sandbox/snputils/issues)

## Citation

<details>
<summary>Cite Zigo for sex checks</summary>

If you use the integrated sex-check functionality, please also cite
[Zigo: Sex checking by zygosity distributions](https://doi.org/10.64898/2026.03.15.711924).

```bibtex
@article{zigo2026,
    author  = {Molina-Sedano, Oscar and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
    title   = {Sex checking by zygosity distributions},
    year    = {2026},
    doi     = {10.64898/2026.03.15.711924},
    url     = {https://www.biorxiv.org/content/10.64898/2026.03.15.711924},
    journal = {bioRxiv},
}
```

</details>

<details>
<summary>Cite multi-array ancestry-specific multidimensional scaling (maasMDS)</summary>

If you use maasMDS, please also cite the [maasMDS paper](https://doi.org/10.1093/bioadv/vbag284).

```bibtex
@article{maasmds2026,
    title     = {{maasMDS}: Multi-array ancestry-specific multidimensional scaling for fine-scale structure in admixed genomes},
    author    = {Aounallah, Khaled and Bonet, David and Barrab{\'e}s, M{\'i}riam and Agrawal, Devang and Rodr{\'i}guez Rodr{\'i}guez, Juan Esteban and Ioannidis, Alexander G.},
    journal   = {Bioinformatics Advances},
    pages     = {vbag284},
    year      = {2026},
    doi       = {10.1093/bioadv/vbag284},
    url       = {https://doi.org/10.1093/bioadv/vbag284},
    publisher = {Oxford University Press},
}
```

</details>

If you use **snputils** in your research, please cite [our paper](https://doi.org/10.1093/molbev/msag291):

```bibtex
@article{snputils2026,
    title   = {{snputils}: A High-Performance Python Library for Genetic Variation and Population Structure},
    author  = {Bonet, David and Comajoan Cara, Mar{\c{c}}al and Barrab{\'e}s, M{\'i}riam and Smeriglio, Riccardo and Geleta, Margarita and Dominguez Mantes, Albert and Thomassin, Christophe and Agrawal, Devang and Shanks, Cole and Huang, Edward C. and Aounallah, Khaled and Franquesa Mon{\'e}s, Marc and Luis, Aina and Saurina, Joan and Perera, Maria and L{\'o}pez, Cayetana and Jaras, Ainel and Oriol Sabat, Benet and Abante, Jordi and Moreno-Grau, Sonia and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
    journal = {Molecular Biology and Evolution},
    year    = {2026},
    doi     = {10.1093/molbev/msag291},
    url     = {https://doi.org/10.1093/molbev/msag291},
}
```

## Acknowledgments

We would like to thank the open-source packages that make **snputils** possible.
