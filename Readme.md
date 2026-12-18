# Vector Nodal Meshless Method (VNMM)
### *A Stabilized Computational Electromagnetics Research Platform in 2D and 3D*

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Computational Scope](https://img.shields.io/badge/scope-2D%20%7C%203D-blue.svg)](#)
[![Unit Tests](https://img.shields.io/badge/tests-41%20passed-brightgreen.svg)](2D/tests/)
[![Paper EABE Stabilized](https://img.shields.io/badge/paper-EABE%20(Stabilized%20R1)-orange.svg)](paper/VNMM2D-EABE/)
[![Paper IJNME MLPG](https://img.shields.io/badge/paper-IJNME%20(Cell--Free%20MLPG)-darkgreen.svg)](paper/mlpg-vnmm/)
[![Paper Hybrid](https://img.shields.io/badge/paper-Hybrid%20FEM--VNMM-blueviolet.svg)](paper/HybridVNMM-EFEM/)
[![Repository](https://img.shields.io/badge/GitHub-VNMM-blue.svg)](https://github.com/rencmbr/VNMM)

---

## 1. Overview

This repository hosts the central scientific computing platform, numerical libraries, and research datasets for the **Vector Nodal Meshless Method (VNMM)**, developing advanced mesh-free and hybrid discretization techniques for vector electromagnetic field problems in $H(\mathbf{curl}; \Omega)$.

Rather than serving solely as a companion to a single publication, this repository functions as an **active, multi-dimensional research platform** dedicated to the continuous theoretical and computational advancement of the VNMM in both **two dimensions (2D)** and **three dimensions (3D)**:

- **Two-Dimensional Formulations ([`2D/`](2D/)):**
  - **Stabilized VNMM 2D (Cell-Based Gauss):** Complete linear vector polynomial basis $\mathcal{P}^1$ ($M_{\text{supp}} = 6$), scale-invariant dimensionless placement criterion $\widehat{\mathbf{A}}$ ($\widehat{\mathrm{Tol}} = 0.80$), Gauss-point-based support selection, and Ritz-Galerkin div-curl regularization ($s_{\text{div}} = 6.0$).
  - **Truly Cell-Free VNMM-MLPG 2D (Meshless Local Petrov--Galerkin):** Truly meshless, cell-free formulation eliminating Cartesian background grids entirely. Employs Vector Point Interpolation (PIM) with exact Kronecker-delta projection, autonomous circular disk subdomains $\Omega_s^I$ ($r_s^I = \alpha_s h_I$), exact closed-form analytical integration without numerical quadrature, a novel **Symmetric Subdomain Galerkin Assembly** restoring discrete coercivity and symmetry, a **Dimensionless Orthogonal Energy Stabilization** ($\alpha_{\mathrm{stab}} = c_{\mathrm{stab}}(h/L)^2$) with superlinear penalty scaling ($s_{\mathrm{div}} \propto h^{-1.5}$) eliminating discrete mode softening and recovering quadratic convergence ($p = 2.15$, fine-grid error $1.29\%$), and a universal subdomain scaling standard $\alpha_s = 0.80$ bounded by geometric domain coverage ($\ge \sqrt{2}/2 \approx 0.7071$) and support containment limits ($\le 1.15$).
  - **Conforming Hybrid Edge-FEM + VNMM 2D:** Direct master-slave domain decomposition coupling lowest-order Whitney edge finite elements to interior VNMM clouds via exact trace continuity without auxiliary Lagrange multipliers.
- **Three-Dimensional Formulations ([`3D/`](3D/)):**
  - **VNMM 3D Platform & Roadmap:** Development space for 3D vector meshless solvers, extending the stabilized framework to 3D high-frequency waveguiding and radiation problems with 12-dimensional polynomial spaces ($\mathcal{P}^1$ in 3D), 3D dimensionless stencil selection, and tetrahedral Whitney edge coupling.
- **Scientific Publications ([`paper/`](paper/)):**
  - **EABE Elsevier Resubmission ([`paper/VNMM2D-EABE/`](paper/VNMM2D-EABE/)):** *"A Stabilized Vector Nodal Meshless Method for $H(\mathbf{curl})$ 2D Electromagnetic Problems on Irregular Point Clouds"*, 1st major revision resubmitted to *Engineering Analysis with Boundary Elements* (`EABE-D-26-01553`; companion public code repository at [`rencmbr/vnmm2d-eabe`](https://github.com/rencmbr/vnmm2d-eabe)).
  - **Truly Cell-Free VNMM-MLPG Manuscript ([`paper/mlpg-vnmm/`](paper/mlpg-vnmm/)):** *"A Truly Cell-Free Vector Nodal Meshless Method via Meshless Local Petrov--Galerkin for Two-Dimensional Electromagnetic Eigenvalue Problems"*, prepared for *International Journal for Numerical Methods in Engineering* (Wiley, IJNME).
  - **Hybrid Coupling Manuscript ([`paper/HybridVNMM-EFEM/`](paper/HybridVNMM-EFEM/)):** *"Conforming Hybrid Edge Finite Element and Vector Nodal Meshless Formulation for 2D Electromagnetics"*.

---

## 2. Repository Architecture

```text
VNMM/
├── requirements.txt            # Scientific Python dependencies (numpy, scipy, matplotlib, pandas)
├── .gitignore                  # Git exclusion rules for Python caches, venvs, and LaTeX build logs
├── Readme.md                   # Main documentation, theoretical overview, and execution guide
│
├── 2D/                         # Two-Dimensional Vector Nodal Meshless Method (VNMM 2D)
│   ├── README.md               # Scope, foundations, and structure of the 2D formulation
│   ├── src/                    # Core 2D numerical libraries
│   │   ├── vnmm_assembler_2d.py       # Vector matrix assembler with Gauss point-based support (EFG-style)
│   │   ├── mlpg_assembler_2d.py       # Truly cell-free MLPG assembler: closed-form disk integration, orthogonal stabilization, and CSR assembly
│   │   ├── mlpg_subdomains.py         # Subdomain geometry, active area/truncation calculations, and support search
│   │   ├── fem_edge_2d.py             # Lowest-order Nédélec edge finite element solver (Whitney 1-forms)
│   │   ├── fem_vnmm_hybrid_2d.py      # Coupled hybrid Edge-FEM + VNMM 2D solver with direct trace continuity
│   │   ├── eigen_solver_cavity_2d.py  # Generalized eigenvalue solver for resonant PEC cavities
│   │   ├── cavity_mesh_2d.py          # Nodal cloud generators with tangential boundary directors
│   │   └── gauss_quadrature_2d.py     # 1D and tensor-product 2D Gauss-Legendre quadrature schemes
│   │
│   ├── scripts/                # Executable research scripts, benchmarks, and figure generators (67 scripts total)
│   │   ├── eabe_revision/             # EABE 1st major revision campaign (11 scripts: exp1–exp7, diagnostics, figures)
│   │   ├── generate_*_2d.py           # Publication-quality figure generators for the baseline EABE benchmarks
│   │   ├── galerkin_*_2d.py           # Variational patch test and Method of Manufactured Solutions (MMS)
│   │   ├── dimensionless_*_2d.py      # Dimensionless placement matrix A_hat and scale-invariant stencil search
│   │   ├── comparative_*_2d.py        # Systematic convergence benchmarks: VNMM 2D vs. Edge FEM
│   │   ├── hybrid_*_2d.py             # Coupled hybrid FEM-VNMM solver across regular and irregular meshes
│   │   ├── parametric_*_2d.py         # Parametric tolerance sweeps and spatial density studies
│   │   ├── mlpg_patch_test_2d.py      # MLPG Galerkin patch test across 7 affine vector modes (~10^-15 precision)
│   │   ├── mlpg_source_problem_2d.py  # MLPG asymptotic convergence (MMS) under Dirichlet and mixed Dirichlet-Neumann
│   │   ├── mlpg_cavity_eigenvalues_2d.py # MLPG resonant cavity eigensolver, spectral purification, and benchmark vs. Gauss
│   │   ├── study_*_2d.py              # MLPG parameter studies (alpha/gamma/beta2, eigenfunction accuracy, fine-mesh c_stab)
│   │   ├── test_mlpg_boundary_flux_mms.py # Boundary-flux MMS verification for MLPG
│   │   └── parametric_analysis_alpha_s_mlpg_2d.py # Parametric sweep of subdomain scaling factor alpha_s in [0.30, 2.00]
│   │
│   ├── tests/                  # Automated unit test suite (41 passing tests across 9 modules)
│   │   ├── test_mlpg_assembler_2d.py          # Unit tests for MLPG closed-form integration, stabilization, and assembly
│   │   ├── test_mlpg_cavity_eigenvalues_2d.py # Unit tests for MLPG cavity eigensolver, s_div purification, and speedup
│   │   ├── test_mlpg_patch_test_2d.py         # Unit tests for MLPG patch test across 7 modes on regular and jitter clouds
│   │   ├── test_mlpg_source_problem_2d.py     # Unit tests for MLPG MMS monotonic convergence (Dirichlet & Mixed)
│   │   ├── test_mlpg_subdomains_2d.py         # Unit tests for subdomain construction, coverage, and truncated geometry
│   │   ├── test_eigen_cavity_2d.py            # Tests for cavity mesh, PEC boundaries, and eigenvalue accuracy
│   │   ├── test_patch_test_galerkin_2d.py     # Unit tests for Galerkin patch test under affine vector modes
│   │   ├── test_galerkin_source_problem_2d.py # Unit tests for MMS driven source problem
│   │   └── test_hybrid_fem_vnmm_2d.py         # Unit tests for direct hybrid Edge-FEM + VNMM coupling
│   │
│   └── meshes/                 # Benchmark point cloud and mesh datasets (.csv)
│       ├── dense_mesh_2d.csv          # Standard dense test cloud
│       ├── dense_mesh_1928_2d.csv     # High-density 1,928-node benchmark cloud
│       ├── medium_mesh_416_2d.csv     # Intermediate 416-node cloud
│       └── mesh_2d.csv                # Baseline unstructured point cloud
│
├── 3D/                         # Three-Dimensional Vector Nodal Meshless Method (VNMM 3D - Future Extension)
│   ├── README.md               # Scope and architectural roadmap for the 3D formulation
│   ├── src/                    # Future 3D core modules (tetrahedral/cloud support, 3D Whitney FEM)
│   ├── scripts/                # Future 3D execution and validation scripts
│   ├── meshes/                 # Future 3D point clouds and tetrahedral benchmark meshes
│   └── tests/                  # Future automated test suite for 3D solvers
│
├── paper/                      # LaTeX publication sources and submissions
│   ├── README.md               # Overview of scientific manuscripts, compilation instructions, and policies
│   ├── VNMM2D-EABE/            # Elsevier EABE submission & 1st major revision package (EABE-D-26-01553)
│   │   ├── stable-vnmm2d.tex   # Revised manuscript source (10 figures, 16 tables)
│   │   ├── stable-vnmm2d-v1-submitted.tex # Archived original v1 submission source
│   │   ├── stable-vnmm2d-changes-marked.tex # Marked-up revision diff source (v1 vs. revised)
│   │   ├── Response_to_Reviewers_EABE_D_26_01553.tex # Point-by-point response to Reviewers 1 & 2
│   │   ├── Response_Reviewer{1,2}_PlainText.txt # Plain-text responses for Editorial Manager
│   │   ├── Cover_Letter_Resubmission_EABE_D_26_01553.tex # Resubmission cover letter
│   │   ├── Declaration_of_Competing_Interests_EABE_D_26_01553.tex # Elsevier competing interests statement
│   │   ├── Highlights.txt      # Research highlights (≤ 85 characters per bullet point)
│   │   └── references.bib      # BibTeX citation database
│   │
│   ├── mlpg-vnmm/              # Truly Cell-Free VNMM-MLPG 2D Manuscript (Wiley IJNME)
│   │   ├── main-vnmm-mlpg-eigenvalues.tex # Main manuscript source (Wiley USG.cls template)
│   │   ├── generate_mlpg_figures.py # Script generating all 7 publication figures (PDF)
│   │   ├── USG.cls / WileyNJD-VANCOUVER.bst # Wiley IJNME LaTeX class and bibliography style
│   │   └── references.bib      # BibTeX citation database
│   │
│   └── HybridVNMM-EFEM/        # Manuscript sources for hybrid Edge-FEM + VNMM coupling
│       ├── main-acoplamento-vnmm-efem.tex # Main manuscript source for hybrid formulation
│       └── references-acoplamento-vnmm-efem.bib # BibTeX citation database
│
└── reports/                    # In-depth technical reports, derivations, and historical notes (27 files)
    ├── plano_implementacao_base_P1.md # Conceptual and algebraic blueprint of the complete P1 basis
    └── *.md                    # Detailed Markdown reports on interpolation, coupling, and quadrature
```

---

## 3. Installation & Getting Started

### 3.1 Prerequisites
- **Python**: Version 3.10 or higher.
- **TeX Live / Tectonic** *(optional)*: Only required if recompiling the manuscript in [`paper/VNMM2D-EABE/`](paper/VNMM2D-EABE/).

### 3.2 Environment Setup
Clone the repository and set up a dedicated virtual environment:

```bash
# Clone the repository
git clone https://github.com/rencmbr/VNMM.git
cd VNMM

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3.3 Running Unit Tests
Validate the entire numerical suite (41 unit tests across 9 modules covering mesh generation, eigenvalue solvers, patch tests, MMS convergence, subdomains, MLPG assembly, and hybrid coupling):

```bash
python3 -m unittest discover 2D/tests -v
# or from inside the 2D directory:
cd 2D && python3 -m unittest discover tests -v
```

---

## 4. Theoretical Formulations & Key Contributions

The VNMM 2D approximates $H(\mathbf{curl})$ vector fields by distributing $M$ nodes throughout a domain $\Omega$ and its boundary $\partial\Omega$. Each node $\mathbf{x}_i$ is assigned a single unit vector director $\vec{t}_i = [t_{ix}, t_{iy}]^T$. On PEC boundaries and material interfaces, $\vec{t}_i$ is aligned tangentially ($\vec{t}_i \parallel \partial\Omega$), enabling exact Dirichlet boundary condition enforcement by directly eliminating boundary degrees of freedom.

Vector shape functions $\vec{N}_i(\mathbf{x})$ satisfy the **vector Kronecker delta projection property**:
$$
\vec{N}_i(\mathbf{x}_k) \cdot \vec{t}_k = \delta_{ik} \implies \mathbf{A} \boldsymbol{\beta}_i = \mathbf{L}_i \quad \therefore \quad \vec{E}^h(\mathbf{x}) = \sum_{i=1}^{M_{\text{supp}}} \vec{N}_i(\mathbf{x}) e_i
$$

### 4.1 Resolution of Derivative Modal Aliasing: Incomplete $\mathcal{L}^1$ vs. Complete $\mathcal{P}^1$ Basis
- **The Incomplete $\mathcal{L}^1$ Bottleneck (3 Support Nodes):** The solenoidal 3-term basis $\mathcal{L}^1 = \langle [1,0]^T, [0,1]^T, [y,-x]^T \rangle$ artificially constrains longitudinal derivatives to zero ($\partial E_x/\partial x = \partial E_y/\partial y = 0$). On unconstrained point clouds—where closed-contour boundary circulation cancellation is absent—these unrepresented modes leak into the rotational degree of freedom, triggering an **$\mathcal{O}(1)$ curl error plateau** ($\approx 15\%$ error persisting under spatial refinement).
- **The Complete $\mathcal{P}^1$ Solution (6 Support Nodes):** Replacing $\mathcal{L}^1$ with the complete linear polynomial vector space $\mathcal{P}_1 \times \mathcal{P}_1$:
  $$
  \mathcal{P}^1 = \left\langle \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \begin{bmatrix} x \\ 0 \end{bmatrix}, \begin{bmatrix} y \\ 0 \end{bmatrix}, \begin{bmatrix} 0 \\ x \end{bmatrix}, \begin{bmatrix} 0 \\ y \end{bmatrix} \right\rangle
  $$
  captures all four components of the field Jacobian tensor $\mathbf{J} = \nabla\vec{E}$, eliminating derivative aliasing and delivering **observed first-order $\mathcal{O}(h)$ curl convergence** and **second-order $\mathcal{O}(h^2)$ electric field interpolation**.

### 4.2 Scale-Invariant Support Selection via the Dimensionless Matrix $\widehat{\mathbf{A}}$
In physical coordinates, the local moment matrix determinant decays as the fourth power of nodal spacing ($\det(\mathbf{A}) \sim \mathcal{O}(h^4)$). Under spatial refinement ($h \to 0$), fixed absolute tolerances trigger unphysical support dilation.  
By normalizing local coordinates by the local length scale $h_{\text{local}}$:
$$
\hat{x} = \frac{x - x_P}{h_{\text{local}}}, \quad \hat{y} = \frac{y - y_P}{h_{\text{local}}} \implies |\det(\widehat{\mathbf{A}})| = \frac{|\det(\mathbf{A})|}{h_{\text{local}}^4}
$$
the dimensionless placement matrix $\widehat{\mathbf{A}}$ becomes $\mathcal{O}(1)$. Coupled with $k$-d tree spatial queries, a transferable threshold $\widehat{\text{Tol}} = 0.80$ reliably rejects ill-conditioned and directional singularities (e.g., parallel directors, concurrent lines of action) while maintaining compact neighborhoods ($K_{\text{avg}} \approx 10\text{--}11$ nodes) even under $25\%$ stochastic disorder.

### 4.3 Spectral Purification: Non-Conformity and Variational Div-Curl Regularization
Although local VNMM shape functions exhibit exact constructive equivalence to lowest-order Whitney 1-forms on conforming simplices (Local Dual Equivalence Theorem), unconstrained clouds with dynamically shifting stencils produce a globally non-conforming approximation ($V_h \not\subset H(\mathbf{curl}; \Omega)$).  
This breaks the discrete de Rham complex exactness ($\operatorname{Im}(\nabla) \not\subset \ker(\nabla\times)$), allowing irrotational gradient nullspace modes to leak into the physical spectrum.  
We resolve this via a Ritz-Galerkin weak formulation regularized by a div-curl penalty:
$$
\int_{\Omega} (\nabla \times \vec{W})_z (\nabla \times \vec{E})_z \, d\Omega + s_{\text{div}} \int_{\Omega} (\nabla \cdot \vec{W}) (\nabla \cdot \vec{E}) \, d\Omega = \lambda \int_{\Omega} \vec{W} \cdot \vec{E} \, d\Omega
$$
Setting $s_{\text{div}} = 6.0$ selectively stiffens gradient modes ($\nabla \cdot \vec{E} \neq 0$), shifting them outside the operational frequency window ($\lambda_{\text{spur}} > 10$) while preserving solenoidal physical cavity modes ($\nabla \cdot \vec{E} \equiv 0$).

### 4.4 Conforming Hybrid Edge-FEM + VNMM 2D Coupling
For problems with geometrically complex boundaries or subdomains with established triangular edge finite elements, the repository provides direct master-slave hybrid coupling ([`2D/scripts/hybrid_fem_vnmm_convergence_comparison_2d.py`](2D/scripts/hybrid_fem_vnmm_convergence_comparison_2d.py)). By positioning VNMM interface nodes at the midpoints of adjacent Whitney edges and setting the exact dimensional scaling $c_k = e_k / \Delta y$, interface continuity is enforced directly without auxiliary Lagrange multipliers, preserving positive-definiteness and eliminating zero-mass saddle-point indefiniteness.

### 4.5 Truly Cell-Free VNMM-MLPG via Meshless Local Petrov--Galerkin
The latest formulation developed on this platform eliminates background integration cells entirely by combining the VNMM with a **Meshless Local Petrov--Galerkin (MLPG)** framework ([`2D/src/mlpg_assembler_2d.py`](2D/src/mlpg_assembler_2d.py), [`2D/src/mlpg_subdomains.py`](2D/src/mlpg_subdomains.py)):
- **Vector Point Interpolation Method (Vector PIM):** Shape functions are constructed via directional polynomial point interpolation over 6-node stencils $\Omega_u^I$ ($\mathcal{P}^1$), preserving the strict vector Kronecker-delta projection property.
- **Breakdown of Classical MLPG1 Test Functions:** We proved analytically that standard weight test functions vanishing on subdomain boundaries cause the bilinear forms to vanish identically by Stokes' and Gauss' theorems on linear vector fields, necessitating the Local Galerkin variation (MLPG6).
- **Exact Closed-Form Disk Integrals:** Stiffness and mass matrices are integrated analytically over circular disk subdomains $\Omega_s^I$ ($V_0 = \pi (r_s^I)^2, I_2 = \frac{\pi}{4}(r_s^I)^4$), totally eliminating numerical quadrature error and intra-cell stencil switching.
- **Symmetric Subdomain Galerkin Assembly:** Testing against the complete local polynomial space on each disk overcomes the historical asymmetry and loss of coercivity of row-by-row MLPG/LPIM schemes, guaranteeing strictly symmetric positive-semidefinite global operators.
- **Dimensionless Orthogonal Energy Stabilization:** An analytical rank analysis reveals that evaluating linear vector fields on circular disks produces a localized rank-2 deficiency in local stiffness operators ($\mathbf{K}_{\mathrm{curl}}^I$ and $\mathbf{K}_{\mathrm{div}}^I$ have rank 1, whereas $\mathbf{M}^I$ has rank 6), causing discrete algebraic modes to soften under spatial refinement. We resolve this via a Dimensionless Orthogonal Energy Stabilization operator:
  $$
  \mathbf{K}_{\mathrm{stab}}^I = \alpha_{\mathrm{stab}}(h) \mathbf{M}^I (\mathbf{I} - \boldsymbol{\Pi}_{\mathrm{const}}^I), \qquad \alpha_{\mathrm{stab}}(h) = c_{\mathrm{stab}} \left(\frac{h_{\mathrm{local}}}{L}\right)^2,
  $$
  derived from Variational Multiscale (VMS) subgrid modeling, coupled with superlinear divergence penalty scaling $s_{\mathrm{div}} = s_0 (h_0/h)^{1.5}$. Setting $c_{\mathrm{stab}} = 70$ completely eliminates mode softening, restoring optimal asymptotic quadratic convergence ($p = 2.15$) with fine-mesh error down to $1.29\%$ on $49\times 49$.
- **Universal Parameter Standardization ($\alpha_s = 0.80$):** Sizing of the disk radius $r_s^I = \alpha_s h_I$ is governed by two geometric bounds:
  $$\alpha_s \ge \frac{\sqrt{2}}{2} \approx 0.7071 \quad \text{(full domain coverage)}, \qquad \alpha_s \le 1.15\text{--}1.20 \quad \text{(support domain containment: } r_s^I \le r_u^I\text{)}.$$
  The universal standard $\alpha_s = 0.80$ resides centrally in the optimal window $[0.75, 0.85]$, eliminating empirical tuning and establishing parameter symmetry with the stencil threshold $\widehat{\mathrm{Tol}} = 0.80$.

### 4.6 Architectural Roadmap for Three-Dimensional Extension (VNMM 3D)
Extending the stabilized vector nodal meshless methodology to three dimensions ([`3D/`](3D/)) addresses full 3D vector electromagnetic boundary-value and eigenvalue problems:
- **3D Complete Polynomial Space ($\mathcal{P}^1$ in 3D):** Requires $M_{\text{supp}} = 12$ support nodes per stencil to span the 12-dimensional vector polynomial space $\mathcal{P}_1 \times \mathcal{P}_1 \times \mathcal{P}_1$, completely capturing the 9-component 3D displacement gradient tensor $\mathbf{J} = \nabla\vec{E}$ and eliminating 3D curl stagnation.
- **3D Scale-Invariant Placement Matrix ($\widehat{\mathbf{A}}_{12 \times 12}$):** Extends dimensionless coordinate normalization to 3D spherical neighborhoods, establishing reliable conditioning thresholds against 3D coplanar, concurrent, and degenerated director stencils.
- **3D Variational Div-Curl Regularization:** Incorporates 3D divergence penalization ($\int_{\Omega} s_{\text{div}} (\nabla \cdot \vec{W})(\nabla \cdot \vec{E})\, d\Omega$) to stiffen the 3D discrete gradient nullspace across unconstrained volumetric point clouds.
- **Coupling with 3D Tetrahedral Whitney Elements:** Establishes master-slave trace coupling with tetrahedral Whitney 1-forms on boundary-fitted conformal interfaces.

---

## 5. Scripts Catalog & Execution Guide

All execution scripts for the 2D formulation are located in [`2D/scripts/`](2D/scripts/) and can be run directly from the repository root.

### 5.1 Reproduction of Manuscript Figures & Tables (EABE Revision `EABE-D-26-01553`)

The revised EABE manuscript (10 figures, 16 tables) combines baseline scripts in [`2D/scripts/`](2D/scripts/) with the dedicated 11-script revision campaign in [`2D/scripts/eabe_revision/`](2D/scripts/eabe_revision/) (also mirrored in the companion repository [`rencmbr/vnmm2d-eabe`](https://github.com/rencmbr/vnmm2d-eabe)):

| Script | Location | Scientific Topic / Output in Revised Manuscript |
| :--- | :--- | :--- |
| [`generate_dual_whitney_vnmm_equivalence_figure_2d.py`](2D/scripts/generate_dual_whitney_vnmm_equivalence_figure_2d.py) | `2D/scripts/` | **Fig. 1:** Geometric and numerical proof of exact local dual equivalence between VNMM $\mathcal{L}^1$ and Whitney edge elements. |
| [`generate_matrix_a_singularities_figure_2d.py`](2D/scripts/generate_matrix_a_singularities_figure_2d.py) | `2D/scripts/` | **Fig. 2:** Classification of the 4 pathological singularity configurations of matrix $\mathbf{A}$, geometric decoupling, and admissible support. |
| [`generate_efem_vs_vnmm_l1_figure_2d.py`](2D/scripts/generate_efem_vs_vnmm_l1_figure_2d.py) | `2D/scripts/` | **Fig. 3:** Conforming-simplex convergence verifying numerical identity between Edge FEM and VNMM $\mathcal{L}^1$. |
| [`generate_convergence_l1_vs_p1_pi_figure_2d.py`](2D/scripts/generate_convergence_l1_vs_p1_pi_figure_2d.py) | `2D/scripts/` | **Fig. 4:** Vector interpolation benchmark: $\mathcal{O}(1)$ curl stagnation in $\mathcal{L}^1$ vs. restored $\mathcal{O}(h)$ curl convergence in $\mathcal{P}^1$. |
| [`generate_manuscript_results_figures_2d.py`](2D/scripts/generate_manuscript_results_figures_2d.py) | `2D/scripts/` | **Figs. 5 and 10:** Stochastic conditioning/robustness under disorder and systematic VNMM vs. Edge FEM convergence. |
| [`galerkin_patch_test_2d.py`](2D/scripts/galerkin_patch_test_2d.py) | `2D/scripts/` | **Table 5:** Variational patch test across 7 affine vector modes (machine precision $\le 7.4 \times 10^{-14}$ for $\mathcal{P}^1$). |
| [`exp1_quadrature_convergence.py`](2D/scripts/eabe_revision/exp1_quadrature_convergence.py) | `2D/scripts/eabe_revision/` | **Table 10:** Quadrature order ($2\times 2$ to $5\times 5$) and background integration cell density sensitivity. |
| [`exp2_mms_extended.py`](2D/scripts/eabe_revision/exp2_mms_extended.py) | `2D/scripts/eabe_revision/` | **Tables 6–7 & Fig. 6:** Extended MMS convergence ($N = 9$ to $45$) on regular and jittered clouds. |
| [`exp3_tangential_jumps_and_pec_trace.py`](2D/scripts/eabe_revision/exp3_tangential_jumps_and_pec_trace.py) | `2D/scripts/eabe_revision/` | **Table 11:** Transition-skeleton tangential/normal jumps, PEC trace error, and penalty-only IPDG comparison. |
| [`exp4_mode_branch_tracking.py`](2D/scripts/eabe_revision/exp4_mode_branch_tracking.py) | `2D/scripts/eabe_revision/` | **Table 9 & Fig. 7:** MAC + $R_{\mathrm{div}}$ mode branch tracking and $s_{\mathrm{div}}$ sensitivity on regular and jittered clouds. |
| [`exp5_multiseed_and_graded_clouds.py`](2D/scripts/eabe_revision/exp5_multiseed_and_graded_clouds.py) | `2D/scripts/eabe_revision/` | **Tables 12–13 & Fig. 8:** 10-seed stochastic clouds, smoothly graded clouds, and anisotropic clouds. |
| [`exp6_complex_geometry_and_sdiv_transfer.py`](2D/scripts/eabe_revision/exp6_complex_geometry_and_sdiv_transfer.py) | `2D/scripts/eabe_revision/` | **Tables 14–15 & Fig. 9:** Non-square ($2{:}1$ rectangle) and curved circular (unit disk) cavities with *a priori* $s_{\mathrm{div}}$ transfer. |
| [`exp7_cost_benchmark_vnmm_vs_efem.py`](2D/scripts/eabe_revision/exp7_cost_benchmark_vnmm_vs_efem.py) | `2D/scripts/eabe_revision/` | **Table 16 & Fig. 10:** Accuracy--assembly-cost benchmarking (VNMM 2D vs. lowest-order Nédélec Edge FEM). |
| [`generate_revision_figures.py`](2D/scripts/eabe_revision/generate_revision_figures.py) | `2D/scripts/eabe_revision/` | Generates revision figures (Figs. 6–10) from the cached JSON datasets produced by `exp1`–`exp7`. |

#### Reproduction Quick Commands:
```bash
# 1. Run the Galerkin Patch Test (Table 5):
python3 2D/scripts/galerkin_patch_test_2d.py

# 2. Run any EABE revision benchmark (exp1 through exp7):
python3 2D/scripts/eabe_revision/exp6_complex_geometry_and_sdiv_transfer.py
python3 2D/scripts/eabe_revision/exp7_cost_benchmark_vnmm_vs_efem.py

# 3. Regenerate revision figures from JSON outputs:
python3 2D/scripts/eabe_revision/generate_revision_figures.py
```

---

### 5.2 Dimensionless Formulation & Stability Analysis

| Script in [`2D/scripts/`](2D/scripts/) | Functionality & Role |
| :--- | :--- |
| [`dimensionless_vnmm_6_p1_2d.py`](2D/scripts/dimensionless_vnmm_6_p1_2d.py) | Module implementing the local dimensionless placement matrix $\widehat{\mathbf{A}}$ and scale-invariant stencil qualification. |
| [`dimensionless_matrix_sequence_test_2d.py`](2D/scripts/dimensionless_matrix_sequence_test_2d.py) | Test verifying elimination of the quartic $\mathcal{O}(h^4)$ determinant decay under spatial refinement. |
| [`run_dimensionless_sweep_2d.py`](2D/scripts/run_dimensionless_sweep_2d.py) | Automated parametric sweep across $\widehat{\text{Tol}} \in [0.05, 6.0]$ to identify the stable operating window. |
| [`generate_pi_floor_robustness_study_2d.py`](2D/scripts/generate_pi_floor_robustness_study_2d.py) | Stability study evaluating conditioning and error behavior under $25\%$ directional and positional perturbations. |
| [`dimensionless_cavity_test_2d.py`](2D/scripts/dimensionless_cavity_test_2d.py) | End-to-end cavity eigenvalue benchmark using pure dimensionless support selection. |

---

### 5.3 Comparative Studies & Alternative Formulations

| Script in [`2D/scripts/`](2D/scripts/) | Functionality & Role |
| :--- | :--- |
| [`compare_vnmm_vs_edge_fem_2d.py`](2D/scripts/compare_vnmm_vs_edge_fem_2d.py) | Modewise direct comparison of physical eigenvalues computed by VNMM and Edge FEM in the baseline cavity. |
| [`cavity_convergence_analysis_2d.py`](2D/scripts/cavity_convergence_analysis_2d.py) | Modal convergence analysis across uniform and semi-structured clouds. |
| [`l1_basis_study_2d.py`](2D/scripts/l1_basis_study_2d.py) | Investigates why $\mathcal{L}^1$ cannot be regularized (divergence identically zero: $\mathbf{K}_{\text{div}} \equiv 0$). |
| [`unregularized_vnmm_study_2d.py`](2D/scripts/unregularized_vnmm_study_2d.py) | Demonstrates gradient nullspace contamination when div-curl penalization is inactive ($s_{\text{div}} = 0.0$). |
| [`mimetic_curl_stokes_study_2d.py`](2D/scripts/mimetic_curl_stokes_study_2d.py) | Investigates a mimetic discrete Stokes circulation weak form based on closed boundary contours. |

---

### 5.4 Advanced Research: Coupled Hybrid Edge-FEM + VNMM 2D Solver

| Script in [`2D/scripts/`](2D/scripts/) | Functionality & Role |
| :--- | :--- |
| [`test_fem_vnmm_coupling_2d.py`](2D/scripts/test_fem_vnmm_coupling_2d.py) | Demonstrates the coupled hybrid Edge-FEM + VNMM 2D solver enforcing direct tangential continuity across $\Gamma_{\text{int}}$. |
| [`hybrid_fem_vnmm_convergence_comparison_2d.py`](2D/scripts/hybrid_fem_vnmm_convergence_comparison_2d.py) | Compares accuracy, DoF efficiency, and convergence between hybrid coupling, pure VNMM, and pure Edge FEM. |
| [`hybrid_random_mesh_convergence_analysis_2d.py`](2D/scripts/hybrid_random_mesh_convergence_analysis_2d.py) | Evaluates hybrid coupling under severe stochastic mesh deformation. |

---

### 5.5 Truly Cell-Free VNMM-MLPG 2D Scripts & Benchmarks

| Script | Location | Scientific Contribution / Benchmark |
| :--- | :--- | :--- |
| [`mlpg_patch_test_2d.py`](2D/scripts/mlpg_patch_test_2d.py) | `2D/scripts/` | Verifies the Galerkin patch test across 7 affine vector states on regular and 25% jittered clouds (machine precision $\sim 10^{-15}$). |
| [`mlpg_source_problem_2d.py`](2D/scripts/mlpg_source_problem_2d.py) | `2D/scripts/` | MMS asymptotic convergence order study ($h \to 0$) under pure Dirichlet and mixed Dirichlet--Neumann (PMC) conditions ($\mathcal{O}(h^2)$ in $L^2$, $\mathcal{O}(h)$ in $H(\mathbf{curl})$). |
| [`mlpg_cavity_eigenvalues_2d.py`](2D/scripts/mlpg_cavity_eigenvalues_2d.py) | `2D/scripts/` | 2D PEC resonant cavity eigensolver, spectral purification with $s_{\mathrm{div}}$, cutoff wavenumber comparisons, and CPU assembly benchmarks. |
| [`parametric_analysis_alpha_s_mlpg_2d.py`](2D/scripts/parametric_analysis_alpha_s_mlpg_2d.py) | `2D/scripts/` | Comprehensive sweep of $\alpha_s \in [0.30, 2.00]$ analyzing domain coverage, support containment, MMS accuracy, and cavity eigenvalues. |
| [`study_alpha_gamma_and_beta2_2d.py`](2D/scripts/study_alpha_gamma_and_beta2_2d.py) | `2D/scripts/` | Parametric study of $\alpha_s$, $\gamma$, and $\beta_2$ stabilization scaling in 2D MLPG. |
| [`study_eigenfunction_accuracy_2d.py`](2D/scripts/study_eigenfunction_accuracy_2d.py) | `2D/scripts/` | Modal eigenfunction accuracy and field reconstruction verification for MLPG. |
| [`study_fine_mesh_beta_cstab_2d.py`](2D/scripts/study_fine_mesh_beta_cstab_2d.py) | `2D/scripts/` | Fine-mesh convergence and $c_{\mathrm{stab}}$ / $\beta$ scaling benchmark up to $81\times 81$. |
| [`test_mlpg_boundary_flux_mms.py`](2D/scripts/test_mlpg_boundary_flux_mms.py) | `2D/scripts/` | Boundary-flux MMS consistency verification for VNMM-MLPG. |
| [`generate_mlpg_figures.py`](paper/mlpg-vnmm/generate_mlpg_figures.py) | `paper/mlpg-vnmm/` | Standalone generator reproducing all 7 publication figures (PDF) for the VNMM-MLPG manuscript. |

#### MLPG Execution Quick Commands:
```bash
# Run Galerkin patch test for VNMM-MLPG:
python3 2D/scripts/mlpg_patch_test_2d.py

# Run asymptotic MMS convergence test (Dirichlet & Mixed):
python3 2D/scripts/mlpg_source_problem_2d.py

# Run resonant cavity eigensolver and assembly benchmark:
python3 2D/scripts/mlpg_cavity_eigenvalues_2d.py

# Run parametric sensitivity analysis of alpha_s:
python3 2D/scripts/parametric_analysis_alpha_s_mlpg_2d.py

# Generate all 6 publication figures for the MLPG paper:
python3 paper/mlpg-vnmm/generate_mlpg_figures.py
```

---

## 6. Key Benchmark Results

### 6.1 Baseline PEC Resonant Cavity Benchmark ($TE_z$)
For the standard square cavity $\Omega = [0, \pi]^2$ with $N_x=21, N_y=21$ (361 active internal DoFs), comparison against analytical eigenvalues ($\lambda = n^2 + m^2$) confirms excellent spectral fidelity:

| Mode ($TE_{nm}$) | $\lambda_{\text{analytical}}$ | $k_{c, \text{analytical}}$ | $\lambda_{\text{VNMM } \mathcal{P}^1}$ | $k_{c, \text{VNMM}}$ | Error $k_c$ (%) | Diagnosis |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **$TE_{10}$** | 1.00 | 1.000 | 0.9785 | 0.989 | **1.08%** | Fundamental Physical Mode |
| **$TE_{01}$** | 1.00 | 1.000 | 0.9904 | 0.995 | **0.48%** | Fundamental Physical Mode |
| **$TE_{11}$** | 2.00 | 1.414 | 1.9723 | 1.404 | **0.70%** | Physical Resonance |
| **$TE_{20}$** | 4.00 | 2.000 | 3.9634 | 1.991 | **0.46%** | Physical Resonance |
| **$TE_{02}$** | 4.00 | 2.000 | 4.0152 | 2.004 | **0.19%** | Physical Resonance |
| **$TE_{21}$** | 5.00 | 2.236 | 4.9650 | 2.228 | **0.35%** | Physical Resonance |
| **$TE_{12}$** | 5.00 | 2.236 | 5.0341 | 2.244 | **0.34%** | Physical Resonance |
| **$TE_{22}$** | 8.00 | 2.828 | 7.9734 | 2.824 | **0.17%** | Physical Resonance |
| **$TE_{30}$** | 9.00 | 3.000 | 9.3872 | 3.064 | **2.13%** | Physical Resonance |
| **$TE_{03}$** | 9.00 | 3.000 | 9.4751 | 3.078 | **2.61%** | Physical Resonance |

- **Global mean $k_c$ error:** **$0.85\%$** (Maximum modal error: **$2.61\%$**)
- **Assembly and solution time:** **$\approx 0.13\text{ s}$**

---

### 6.2 Systematic Convergence Comparison

| Grid Refinement | $h$ (m) | DoFs VNMM | Mean $k_c$ Err VNMM | DoFs Hybrid | Mean $k_c$ Err Hybrid | DoFs Edge FEM | Mean $k_c$ Err FEM |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **N1 (Coarse)** | 0.3927 | 49 | **32.42%** | 113 | **3.74%** | 40 | **3.19%** |
| **N2** | 0.2618 | 121 | **10.82%** | 265 | **2.40%** | 133 | **1.05%** |
| **N3** | 0.1963 | 225 | **5.01%** | 481 | **0.71%** | 225 | **0.64%** |
| **N4 (Baseline)** | 0.1571 | **361** | **2.53%** | **761** | **0.53%** | **341** | **0.44%** |
| **N5** | 0.1309 | 529 | **1.31%** | 1105 | **0.22%** | 560 | **0.27%** |
| **N6** | 0.1122 | 729 | **0.79%** | 1513 | **0.36%** | 736 | **0.21%** |
| **N7 (Fine)** | 0.0982 | **961** | **0.50%** | **1985** | **0.26%** | **936** | **0.16%** |

---

### 6.3 Computational Benchmark: Truly Cell-Free VNMM-MLPG vs. Cell-Based VNMM-Gauss

Benchmarking global operator assembly time, matrix non-zero entries (NNZ), and spectral accuracy on the 2D PEC resonant cavity demonstrates the decisive computational and accuracy advantages of stabilized VNMM-MLPG ($c_{\mathrm{stab}} = 70$) with closed-form analytical disk integration compared to numerical Gauss quadrature on background Cartesian cells:

| Grid Resolution | Active DoFs | Assembly Time VNMM-Gauss (s) | Assembly Time VNMM-MLPG (s) | Assembly Speedup | NNZ VNMM-Gauss | NNZ VNMM-MLPG | Sparsity Reduction | Error $k_c$ VNMM-Gauss | Error $k_c$ VNMM-MLPG ($c_{\mathrm{stab}}=70$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$15 \times 15$** | 169 | 0.0528 | **0.0260** | **$2.03\times$** | 3,969 | **3,149** | **$-20.7\%$** | 14.53% | **14.18%** |
| **$21 \times 21$** | 361 | 0.1256 | **0.0523** | **$2.40\times$** | 8,369 | **6,629** | **$-20.8\%$** | 6.97% | **6.33%** |
| **$27 \times 27$** | 625 | 0.2227 | **0.0886** | **$2.51\times$** | 14,881 | **11,729** | **$-21.2\%$** | 4.09% | **3.81%** |
| **$35 \times 35$** | 1,089 | 0.4079 | **0.1555** | **$2.62\times$** | 25,609 | **20,085** | **$-21.6\%$** | 2.55% | **2.31%** |
| **$41 \times 41$** | 1,521 | 0.5960 | **0.2132** | **$2.80\times$** | 35,521 | **27,789** | **$-21.8\%$** | 1.86% | **1.76%** |
| **$49 \times 49$** | 2,209 | 1.1345 | **0.3060** | **$3.71\times$** | 51,073 | **38,817** | **$-24.0\%$** | 1.31% | **1.29%** |

- **Assembly Speedup:** VNMM-MLPG delivers a **$2.0\times\text{--}3.7\times$ speedup** by replacing thousands of bivariate Gauss quadrature points and point-in-cell topological tests with closed-form analytical formulas evaluated directly over $N$ disk subdomains.
- **Matrix Sparsity:** VNMM-MLPG matrices are **$20\%\text{--}24\%$ sparser** because each node interacts strictly within its autonomous 6-node stencil $\Omega_u^I$, rather than coupling with all stencils across overlapping cell quadrature points.
- **Superior Spectral Accuracy & Convergence:** Stabilized VNMM-MLPG ($c_{\mathrm{stab}} = 70$) achieves lower cutoff wavenumber errors than cell-based VNMM-Gauss across all regular resolutions and on coarse perturbed clouds ($11.88\%$ vs. $24.67\%$, a $2.08\times$ error reduction), recovering near-quadratic asymptotic convergence ($p = 2.15$).

---

## 7. Technical Reports & Historical Research Notes

For in-depth mathematical derivations, failure mode analyses, and comprehensive parameter studies, refer to the technical reports in [`reports/`](reports/):

- [Implementation Blueprint for the Complete $\mathcal{P}^1$ Basis](reports/plano_implementacao_base_P1.md)
- [Local Dual Equivalence Theorem: Whitney 1-Forms and VNMM](reports/dual_equivalence_theorem_whitney_vnmm.md)
- [Theoretical Error Analysis: Comparing VNMM and Edge FEM](reports/analise_origem_erros_vnmm_vs_fem.md)
- [Coupled Hybrid FEM-VNMM Formulation Report](reports/relatorio_acoplamento_hibrido_fem_vnmm.md)
- [Theoretical Strategies for Hybrid CEM Coupling](reports/estrategias_acoplamento_fem_vnmm.md)
- [Convergence Analysis of Hybrid Solver on Random Clouds](reports/relatorio_acoplamento_hibrido_malhas_aleatorias.md)
- [Numerical Integration and Gauss Quadrature in the Baseline Cavity](reports/relatorio_estudo_integracao_caso_base.md)
- [Under-Integration Diagnosis and Solutions for Dense Clouds](reports/diagnostico_caso_N25_vnmm.md)
- [Investigation of the Unregularized Formulation ($s_{\text{div}}=0$)](reports/relatorio_sem_regularizacao_divergente.md)
- [Spectral Study of the Incomplete $\mathcal{L}^1$ Basis](reports/relatorio_estudo_base_L1.md)
- [Mimetic Stokes Discrete Curl Formulation Study](reports/relatorio_rotacional_mimetico_stokes.md)

---

## 8. Citation

If this codebase, the stabilized 2D formulation, or the truly cell-free VNMM-MLPG framework contributes to your research, please cite:

```bibtex
@article{mesquita2026stabilized,
  title={A Stabilized Vector Nodal Meshless Method for $H(\mathbf{curl})$ 2D Electromagnetic Problems on Irregular Point Clouds},
  author={Mesquita, Renato C. and da Silva, Elson J. and Gon{\c{c}}alves, B{\'a}rbara M. F. and Ortiz, Luilly A. G.},
  journal={Engineering Analysis with Boundary Elements},
  year={2026},
  note={Under review. Public repository at \url{https://github.com/rencmbr/VNMM}}
}

@article{mesquita2026mlpg,
  title={A Truly Cell-Free Vector Nodal Meshless Method via Meshless Local Petrov--Galerkin for Two-Dimensional Electromagnetic Eigenvalue Problems},
  author={Mesquita, Renato C. and da Silva, Elson J. and Gon{\c{c}}alves, B{\'a}rbara M. F. and Ortiz, Luilly A. G.},
  journal={International Journal for Numerical Methods in Engineering},
  year={2026},
  note={Submitted. Public repository at \url{https://github.com/rencmbr/VNMM}}
}
```

---

## 9. Contact & Support

- **Prof. Renato C. Mesquita** (Corresponding Author): `renato@ufmg.br`  
  *Department of Electrical Engineering, Universidade Federal de Minas Gerais (UFMG)*  
  *Belo Horizonte, MG, Brazil*
