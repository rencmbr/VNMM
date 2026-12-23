# Publications & Manuscripts (`paper/`)

This directory contains the LaTeX source documents, citation bibliographies, cover letters, and submission artifacts for scientific journal publications resulting from the Vector Nodal Meshless Method (VNMM) research project.

---

## 1. Directory Structure

```text
paper/
├── README.md                   # This document
│
├── VNMM2D-EABE/                # Submission & 1st major revision package for EABE (Elsevier, EABE-D-26-01553)
│   ├── stable-vnmm2d.tex       # Revised manuscript source (10 figures, 16 tables, continuous line numbering)
│   ├── stable-vnmm2d-v1-submitted.tex # Archived original v1 submission source
│   ├── stable-vnmm2d-changes-marked.tex # Marked-up diff comparing v1 and revised manuscript
│   ├── Response_to_Reviewers_EABE_D_26_01553.tex # Detailed point-by-point response to Reviewers 1 & 2
│   ├── Response_Reviewer{1,2}_PlainText.txt # Plain-text responses for Editorial Manager fields
│   ├── Cover_Letter_Resubmission_EABE_D_26_01553.tex # Resubmission cover letter
│   ├── Declaration_of_Competing_Interests_EABE_D_26_01553.tex # Elsevier competing interests statement
│   ├── Highlights.txt          # Revised Elsevier highlights (≤ 85 characters per bullet)
│   ├── references.bib          # Primary BibTeX citation database (updated for revision)
│   ├── elsarticle.cls          # Elsevier LaTeX document class
│   └── elsarticle-num.bst      # Elsevier numerical citation style
│
├── mlpg-vnmm/                  # Truly Cell-Free VNMM-MLPG 2D Manuscript (Wiley IJNME)
│   ├── main-vnmm-mlpg-eigenvalues.tex # Main manuscript source for the truly cell-free MLPG eigenvalue formulation
│   ├── generate_mlpg_figures.py # Dedicated script generating all 7 publication figures (PDF)
│   ├── references.bib          # BibTeX citation database
│   ├── USG.cls                 # Wiley journal LaTeX document class
│   ├── WileyNJD-VANCOUVER.bst  # Wiley Vancouver numerical citation style
│   └── images/                 # Wiley / ORCID / Open Access logos
│
└── HybridVNMM-EFEM/            # Manuscript on conforming Hybrid Edge-FEM + VNMM coupling
    ├── main-acoplamento-vnmm-efem.tex # Article source detailing domain decomposition and interface coupling
    └── references-acoplamento-vnmm-efem.bib # Specialized bibliography on hybrid numerical methods
```

---

## 2. Manuscript Summaries

### 2.1 Pure VNMM 2D Paper ([`VNMM2D-EABE/`](VNMM2D-EABE/))
- **Title:** *A Stabilized Vector Nodal Meshless Method for $H(\mathbf{curl})$ 2D Electromagnetic Problems on Irregular Point Clouds*
- **Journal Target:** *Engineering Analysis with Boundary Elements* (Elsevier, Manuscript `EABE-D-26-01553`, 1st Major Revision resubmitted)
- **Key Focus:** Establishes the stabilized 2D meshless formulation using the complete polynomial space $\mathcal{P}^1$, individual Gauss-point support selection, the scale-invariant dimensionless placement criterion $\widehat{\mathrm{Tol}} = 0.80$, and Ritz-Galerkin div-curl regularization. The revised package adds extended MMS, quadrature convergence, transition-skeleton tangential jump diagnostics, MAC+$R_{\mathrm{div}}$ branch tracking, multi-seed/graded/anisotropic clouds, non-square and circular cavities with *a priori* $s_{\mathrm{div}}$ transfer, and VNMM vs. Edge FEM accuracy--cost benchmarks (reproducible via [`2D/scripts/eabe_revision/`](../2D/scripts/eabe_revision/) and [`rencmbr/vnmm2d-eabe`](https://github.com/rencmbr/vnmm2d-eabe)).

### 2.2 Truly Cell-Free VNMM-MLPG Paper ([`mlpg-vnmm/`](mlpg-vnmm/))
- **Title:** *A Truly Cell-Free Vector Nodal Meshless Method via Meshless Local Petrov--Galerkin for Two-Dimensional Electromagnetic Eigenvalue Problems*
- **Journal Target:** *International Journal for Numerical Methods in Engineering* (Wiley, IJNME)
- **Key Focus:** Develops the first truly cell-free VNMM formulation by completely eliminating background integration cells. Constructs directional shape functions via Vector Point Interpolation (PIM) with exact Kronecker-delta projection, employs closed-form analytical integration over autonomous circular subdomains $\Omega_s^I$, introduces a **Symmetric Subdomain Galerkin Assembly** ensuring strictly symmetric positive-semidefinite operators, resolves localized rank-2 stiffness deficiency via a **Dimensionless Orthogonal Energy Stabilization** ($\alpha_{\mathrm{stab}} \propto h^2$) with superlinear penalty scaling ($s_{\mathrm{div}} \propto h^{-1.5}$) restoring quadratic convergence, and establishes a universal subdomain radius scaling standard $\alpha_s = 0.80$.

### 2.3 Hybrid Coupling Paper ([`HybridVNMM-EFEM/`](HybridVNMM-EFEM/))
- **Title:** *Conforming Hybrid Edge Finite Element and Vector Nodal Meshless Formulation for 2D Electromagnetics*
- **Key Focus:** Formulates direct master-slave coupling between Whitney edge finite elements (Edge-FEM) and interior VNMM nodal clouds across an arbitrary interface $\Gamma_{\mathrm{int}}$, achieving seamless tangential continuity without zero-mass saddle-point indefiniteness or Lagrange multipliers.

---

## 3. Compilation Guide

To compile any manuscript locally using `tectonic` (recommended) or `pdflatex`:

```bash
# Compile Truly Cell-Free VNMM-MLPG manuscript (Wiley IJNME):
cd paper/mlpg-vnmm
tectonic --keep-intermediates main-vnmm-mlpg-eigenvalues.tex
# or using pdflatex / bibtex:
# pdflatex main-vnmm-mlpg-eigenvalues.tex && bibtex main-vnmm-mlpg-eigenvalues && pdflatex main-vnmm-mlpg-eigenvalues.tex && pdflatex main-vnmm-mlpg-eigenvalues.tex

# Compile VNMM 2D EABE revised manuscript & resubmission documents:
cd ../VNMM2D-EABE
tectonic --keep-intermediates stable-vnmm2d.tex
tectonic --keep-intermediates stable-vnmm2d-changes-marked.tex
tectonic --keep-intermediates Response_to_Reviewers_EABE_D_26_01553.tex
tectonic --keep-intermediates Cover_Letter_Resubmission_EABE_D_26_01553.tex
tectonic --keep-intermediates Declaration_of_Competing_Interests_EABE_D_26_01553.tex

# Compile Hybrid Coupling manuscript:
cd ../HybridVNMM-EFEM
pdflatex main-acoplamento-vnmm-efem.tex
bibtex main-acoplamento-vnmm-efem
pdflatex main-acoplamento-vnmm-efem.tex
pdflatex main-acoplamento-vnmm-efem.tex
```

---

## 4. Policy on Binary Artifacts

In accordance with repository configuration:
- Compiled binaries (`.pdf`, `.png`) are excluded from Git tracking via [`.gitignore`](../.gitignore).
- All vector figures included in the papers can be regenerated on demand by executing the corresponding scripts in [`2D/scripts/`](../2D/scripts/).
