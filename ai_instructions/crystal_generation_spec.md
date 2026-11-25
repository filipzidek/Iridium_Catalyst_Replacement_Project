### Step 1: Model Selection & Justification

To integrate a de novo crystal generator into the **Stage 0** intake of the `Ir_Replacement_Project`, we evaluate the four candidate architectures against the project constraints:

| Candidate Model | Pretrained Weights Availability | Local Inference & Windows Compatibility | Multi-Element Complex Oxide Support | Structural Validity & Downstream Readiness |
| :--- | :--- | :--- | :--- | :--- |
| **MatterGen** (Microsoft Research) | **Publicly available** on GitHub/Hugging Face (`microsoft/mattergen`) trained on 607k+ materials (Alex-MP-20). | Direct PyTorch/ASE/Pymatgen integration; runs natively on CUDA GPUs or CPU. | **Native support** for 3- to 5-element systems with composition adapters. | **Superior stability**: 75% of structures within 0.1 eV/atom of the convex hull; 95% have an RMSD \\(< 0.076\text{ \AA}\\) to DFT minima. |
| **OMatG / OMat24** (Meta FAIR) | Model weights based on stochastic interpolants / flow matching. | Integrated into FAIRChem; optimized for large-scale cluster inference. | Extensive coverage via the 100M+ OMat24 dataset. | Strong, but standalone composition-conditioned sampling pipelines are less turnkey than MatterGen for local deployment. |
| **PLAID++** | Pre-print architecture with limited community checkpoint hosting. | Requires custom environment dependencies and unstandardized runners. | Demonstrated primarily on ternary/quaternary benchmarks. | Unverified sampling fidelity for complex 5-element solid solutions under acidic constraints. |
| **Chemeleon** | Published in *Nat. Commun.* (2025); open checkpoints exist for targeted splits. | Autoregressive / diffusion hybrid; inference speed varies significantly with cell size. | Supports composition conditioning but lower diversity in quinary spaces compared to MatterGen. | Good, but shows higher structural distortion on unrelaxed lattices than MatterGen. |

#### Definitive Decision: **MatterGen**
**MatterGen is selected as the primary generative model.** 
* **Ready-to-use checkpoints:** Pretrained base models and composition-conditioned adapters (Alex-MP-20) are publicly accessible and directly loadable in PyTorch without retraining from scratch.
* **High Thermodynamic Stability:** MatterGen generates structures that are more than twice as likely to be stable, unique, and new (SUN) compared to prior diffusion models (CDVAE, DiffCSP).
* **Exceptional Equilibrium Proximity:** Because 95% of generated structures lie within \\(0.076\text{ \AA}\\) RMSD of their local energy minimum, the downstream MACE-MP geometric relaxation (`scripts/02_run_bulk_filter.py`) converges within few variable-cell FIRE steps, drastically minimizing GPU compute bottlenecks.

---

### Step 2: Demystifying Crystal Generation & Required Inputs

#### 1. How Crystal Generation Works
A 3D periodic crystal cannot be modeled like a standard 2D image because it possesses discrete atomic identities, translational periodicity, continuous coordinates on a 3-torus, and cell strain invariance. MatterGen formalizes crystal generation as an **equivariant joint diffusion process** across three coupled components \\((\mathbf{A}, \mathbf{X}, \mathbf{L})\\):
1. **Atomic Identities (\\(\mathbf{A}\\)):** Diffused in a categorical space over the periodic table. During forward corruption, atom types are corrupted into a masked absorbing state; the reverse score network predicts invariant logits over element types.
2. **Fractional Coordinates (\\(\mathbf{X} \in [0, 1)^{N \times 3}\\)):** Diffused on the periodic flat 3-torus \\(\mathbb{T}^3\\) using a wrapped Normal distribution. The reverse network predicts equivariant coordinate scores that respect periodic boundary conditions and cell size scaling.
3. **Unit Cell Lattice (\\(\mathbf{L} \in \mathbb{R}^{3 \times 3}\\)):** Diffused via a continuous matrix corruption process whose limiting distribution is centered around a cubic metric with typical training density.

During inference, sampling begins from pure random noise (random lattice metric, uniform random coordinates on \\([0, 1)^3\\), and masked element identities). The model steps backward over \\(T \approx 1000\\) denoising steps, jointly updating cell vectors, moving atoms along score vectors, and unmasking chemical species into thermodynamically consistent configurations.

#### 2. Generator Inputs & Recommended Pipeline Mode
MatterGen supports multiple conditioning pathways through adapter modules injected into the score network:
* **Unconditional Generation:** Samples arbitrary stable inorganic crystals across the periodic table.
* **Composition-Conditioned Generation:** The user specifies either an exact stoichiometry (e.g., \\(\text{Ti}\text{Mn}\text{O}_3\\)) or a target chemical space (e.g., \\(\text{Ti}-\text{Mn}-\text{O}\\)). Classifier-free guidance steers denoising trajectories toward the target chemistry.
* **Property / Symmetry Conditioning:** Directs generation toward target space groups or scalar physical properties.

**Recommended Input Mode for This Pipeline:** 
For automated screening, the pipeline should operate in **Chemical System Conditioning Mode** (`chemsys`, e.g., \\(\text{Ti}-\text{Mn}-\text{O}\\) or \\(\text{Ta}-\text{Sn}-\text{Co}-\text{O}\\)). The generator is provided with the allowed element set, while the diffusion process freely explores stoichiometric variations, lattice parameters, and space group symmetries, yielding diverse polymorphs for downstream evaluation.

---

### Step 3: Target Chemical Spaces for Acidic OER

#### 1. Electrochemical & Thermodynamic Principles
* **The 3d Transition Metal Dilemma:** Non-precious \\(3d\\) metals (\\(\text{Co, Ni, Mn, Fe}\\)) exhibit high intrinsic OER activity because their \\(e_g\\) orbital occupancy (near unity) and \\(d\\)-band centers optimize the binding energy difference \\(\Delta G_{\text{O}^*} - \Delta G_{\text{OH}^*}\\) near the summit of the Sabatier volcano. However, under acidic conditions (\\(\text{pH} \le 2\\)) and high potentials (\\(U \ge 1.5\text{ V vs. RHE}\\)), they undergo catastrophic chemical and electrochemical dissolution:
  * \\(\text{Mn}\\) dissolves via disproportionation and over-oxidation to soluble permanganate (\\(\text{MnO}_4^-\\)).
  * \\(\text{Co, Ni,}\\) and \\(\text{Fe}\\) undergo rapid acid-leaching, destabilized by surface amorphization and uncontrolled lattice oxygen evolution (LOM).
* **Valve Metal Protection Mechanism:** Valve metals (\\(\text{Ti, Nb, Ta, Sn, Sb}\\)) possess high Pourbaix decomposition barriers (\\(\Delta G_{\text{pbx}}\\)) and form chemically inert, passivating surface oxide networks in acid. 
  * **Covalency Enhancement:** Doping or embedding active \\(3d\\) metals into valve metal matrices increases metal–oxygen (\\(\text{M}-\text{O}\\)) covalency. For instance, incorporating \\(\text{Ti}\\) into rutile frameworks increases \\(\text{M}-\text{O}\\) covalency to \\(>93\%\\), suppresses metal dissolution by over an order of magnitude, and restricts lattice oxygen leaching.
  * **Oxygen Coordination Tuning:** In manganese oxides, enriching planar oxygen (\\(\text{O}_{\text{pla}}\\)) over pyramidal oxygen (\\(\text{O}_{\text{pyr}}\\)) shortens the \\(\text{Mn}-\text{O}\\) bond, increases the dissolution barrier by \\(0.2-0.3\text{ eV}\\), and extends PEM operational lifetime past 1,000 hours.

#### 2. Curated Target Chemical Spaces

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        CURATED ACIDIC OER CHEMICAL SPACES                              │
├─────────────────┬───────────────────┬──────────────────────────────────────────────────┤
│ Chemical Space  │ Primary Motifs    │ Scientific & Thermodynamic Rationale             │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 1. Ti–Mn–O      │ Rutile,           │ Ti passivates the lattice and promotes planar    │
│                 │ Ramsdellite       │ oxygen coordination, suppressing MnO4- leaching   │
│                 │                   │ while retaining active Mn centers.      │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 2. Ta–Co–O      │ Trirutile,        │ Ta provides extreme acid Pourbaix resistance     │
│                 │ Perovskite        │ and high covalency, protecting active Co eg¹     │
│                 │                   │ sites from rapid leaching.         │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 3. Sn–Sb–Ni–O   │ Rutile (ATO type),│ Antimony-doped tin oxide matrix provides high    │
│                 │ Trirutile         │ electrical conductivity and corrosion barrier,   │
│                 │                   │ with Ni providing high-current OER activity.│
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 4. Nb–Fe–O      │ Columbite,        │ Nb2O5 matrix offers wide electrochemical stability│
│                 │ Hematite deriv.   │ at pH < 2; Fe provides balanced intermediate      │
│                 │                   │ binding via d-band modulation.         │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 5. Ti–Ta–Co–O   │ Quaternary rutile,│ Synergistic dual-valve matrix: Ti ensures lattice│
│                 │ Trirutile         │ matching, while Ta provides high kinetic barrier │
│                 │                   │ against acidic dissolution.            │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 6. Ti–Cr–Mn–O   │ Quaternary rutile │ Cr optimizes the rate-determining O* -> OOH* step│
│                 │                   │ while Ti enforces metal-oxygen rigidity to stop  │
│                 │                   │ lattice degradation.             │
├─────────────────┼───────────────────┼──────────────────────────────────────────────────┤
│ 7. Ta–Sn–Mn–O   │ Quaternary mixed  │ High-covalency stannate/tantalate network        │
│                 │ oxide             │ stabilizing Mn against high-potential oxidation  │
│                 │                   │ in PEM electrolysis.               │
└─────────────────┴───────────────────┴──────────────────────────────────────────────────┘
```

---

### Step 4: The Turnkey Implementation Specification (`ai_instructions/crystal_generation_spec.md`)

Below is the complete, self-contained specification file for your autonomous coding agent to generate and deploy directly in your repository:

```markdown
# Specification: De Novo Crystal Generation Module for Iridium-Replacement Catalysts

## 1. Overview & Architecture

### 1.1 Mission
This module implements **Stage 0 (Generative Neural Network)** for the `Ir_Replacement_Project`. It generates novel, unindexed 3D periodic crystal structures (.cif) of complex transition metal oxides conditioned on candidate chemical spaces. The output crystals are delivered directly to `data/raw_cifs/generated/` to be processed by the existing Stage 1 bulk thermodynamic filter (`scripts/02_run_bulk_filter.py`).

### 1.2 Selected Model: MatterGen (Microsoft Research)
- **Repository:** `https://github.com/microsoft/mattergen`
- **Pretrained Weights:** Checkpoints trained on the Alex-MP-20 dataset (607k structures) with composition adapters.
- **Sampling Mechanism:** Equivariant joint score matching over fractional coordinates \\(\mathbf{X} \in [0, 1)^{N \times 3}\\), lattice \\(\mathbf{L} \in \mathbb{R}^{3 \times 3}\\), and categorical species \\(\mathbf{A} \in \{1, \dots, 89\}^N\\).

---

## 2. Environment & Dependency Setup

The generative module runs in an isolated virtual environment (`.venv-generative`) to prevent dependency conflicts with the main simulation environment.

### 2.1 Initialization (PowerShell)
```powershell
python -m venv .venv-generative
.venv-generative\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

### 2.2 Pinned Requirements (`requirements-generative.txt`)
```text
torch==2.3.1 --index-url [suspicious link removed]
torchvision==0.18.1 --index-url [suspicious link removed]
torchaudio==2.3.1 --index-url [suspicious link removed]
torch-geometric>=2.5.0
ase>=3.23.0
pymatgen>=2024.5.1
pyyaml>=6.0.1
tqdm>=4.66.0
huggingface-hub>=0.23.0
mattergen>=1.0.0
```

Install via:
```powershell
.venv-generative\Scripts\pip install -r requirements-generative.txt
```

---

## 3. Directory Layout to Implement

```text
Ir_Replacement_Project/
├── ai_instructions/
│   └── crystal_generation_spec.md       # This file
├── configs/
│   └── generative.yaml                  # Model and sampling configuration
├── data/
│   └── raw_cifs/
│       └── generated/                   # Target output folder for sampled CIFs
├── models/
│   └── mattergen_checkpoints/           # Local cache for downloaded weights
├── scripts/
│   └── 03_generate_crystals.py          # Production CLI entry point
├── src/
│   └── generative/
│       ├── __init__.py
│       ├── config.py                    # Dataclass schema & YAML loader
│       ├── model_loader.py              # Checkpoint downloader & factory
│       ├── sampler.py                   # Reverse diffusion loop
│       └── validator.py                 # Geometric sanity & distance checks
└── tests/
    └── test_generative.py               # Unit & integration smoke tests
```

---

## 4. Configuration Schema (`configs/generative.yaml`)

```yaml
model:
  name: "mattergen_base"
  checkpoint_repo: "microsoft/mattergen"
  checkpoint_file: "mattergen_alex_mp_20.pt"
  cache_dir: "models/mattergen_checkpoints"
  device: "cuda"

sampling:
  num_diffusion_steps: 1000
  guidance_scale: 2.0
  batch_size: 16
  temperature: 1.0

validation:
  min_interatomic_distance: 1.2        # Angstroms (prevents overlapping atoms)
  min_volume_per_atom: 8.0             # Å³/atom
  max_volume_per_atom: 45.0            # Å³/atom
  require_oxygen: true

targets:
  default_chemical_spaces:
    - "Ti-Mn-O"
    - "Ta-Co-O"
    - "Sn-Sb-Ni-O"
    - "Nb-Fe-O"
    - "Ti-Ta-Co-O"
    - "Ti-Cr-Mn-O"
    - "Ta-Sn-Mn-O"
```

---

## 5. Step-by-Step Code Architecture

### Step 5.1: `src/generative/config.py`
```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import yaml

@dataclass
class ModelConfig:
    name: str = "mattergen_base"
    checkpoint_repo: str = "microsoft/mattergen"
    checkpoint_file: str = "mattergen_alex_mp_20.pt"
    cache_dir: Path = Path("models/mattergen_checkpoints")
    device: str = "cuda"

@dataclass
class SamplingConfig:
    num_diffusion_steps: int = 1000
    guidance_scale: float = 2.0
    batch_size: int = 16
    temperature: float = 1.0

@dataclass
class ValidationConfig:
    min_interatomic_distance: float = 1.2
    min_volume_per_atom: float = 8.0
    max_volume_per_atom: float = 45.0
    require_oxygen: bool = True

@dataclass
class GenerativePipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    targets: List[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "GenerativePipelineConfig":
        with open(yaml_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            sampling=SamplingConfig(**raw.get("sampling", {})),
            validation=ValidationConfig(**raw.get("validation", {})),
            targets=raw.get("targets", {}).get("default_chemical_spaces", [])
        )
```

---

### Step 5.2: `src/generative/model_loader.py`
```python
from pathlib import Path
from typing import Any
import torch
from huggingface_hub import hf_hub_download
from src.generative.config import ModelConfig

class ModelLoader:
    @staticmethod
    def get_checkpoint_path(config: ModelConfig) -> Path:
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        local_path = config.cache_dir / config.checkpoint_file
        if not local_path.exists():
            print(f"Fetching weights for {config.checkpoint_file} from {config.checkpoint_repo}...")
            downloaded = hf_hub_download(
                repo_id=config.checkpoint_repo,
                filename=config.checkpoint_file,
                local_dir=str(config.cache_dir),
                local_dir_use_symlinks=False
            )
            local_path = Path(downloaded)
        return local_path

    @classmethod
    def load_model(cls, config: ModelConfig) -> Any:
        checkpoint_path = cls.get_checkpoint_path(config)
        device = torch.device(config.device if torch.cuda.is_available() and config.device == "cuda" else "cpu")
        print(f"Instantiating MatterGen on device: {device}")
        from mattergen.common.utils.eval_utils import load_model_from_checkpoint
        model = load_model_from_checkpoint(checkpoint_path, device=device)
        model.eval()
        return model
```

---

### Step 5.3: `src/generative/validator.py`
```python
import numpy as np
from pymatgen.core import Structure
from src.generative.config import ValidationConfig

class CrystalValidator:
    def __init__(self, config: ValidationConfig):
        self.cfg = config

    def is_valid(self, structure: Structure) -> tuple[bool, str]:
        # Check volume per atom
        vol_per_atom = structure.volume / len(structure)
        if not (self.cfg.min_volume_per_atom <= vol_per_atom <= self.cfg.max_volume_per_atom):
            return False, f"Volume per atom out of range: {vol_per_atom:.2f} Å³"

        # Check minimum pairwise distance
        d_mat = structure.distance_matrix
        np.fill_diagonal(d_mat, np.inf)
        min_d = d_mat.min()
        if min_d < self.cfg.min_interatomic_distance:
            return False, f"Atomic clash detected: {min_d:.2f} Å < {self.cfg.min_interatomic_distance} Å"

        # Check required oxygen presence for oxide catalysts
        if self.cfg.require_oxygen:
            symbols = set(el.symbol for el in structure.composition.elements)
            if "O" not in symbols:
                return False, "Non-oxide composition (missing Oxygen)"

        return True, "Valid"
```

---

### Step 5.4: `src/generative/sampler.py`
```python
import uuid
from pathlib import Path
from typing import List, Any
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from src.generative.config import GenerativePipelineConfig
from src.generative.validator import CrystalValidator

class CrystalSampler:
    def __init__(self, model: Any, config: GenerativePipelineConfig):
        self.model = model
        self.config = config
        self.validator = CrystalValidator(config.validation)

    def sample_chemical_space(self, chemsys: str, num_samples: int, output_dir: Path) -> List[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        elements = chemsys.split("-")
        written_cifs: List[Path] = []
        batch_size = min(self.config.sampling.batch_size, num_samples)

        while len(written_cifs) < num_samples:
            current_batch = min(batch_size, num_samples - len(written_cifs))
            print(f"Sampling batch of {current_batch} crystals for system: {chemsys}")

            # MatterGen reverse diffusion sampling conditioned on elements
            structures: List[Structure] = self.model.sample(
                elements=elements,
                batch_size=current_batch,
                guidance_scale=self.config.sampling.guidance_scale,
                steps=self.config.sampling.num_diffusion_steps
            )

            for s in structures:
                valid, msg = self.validator.is_valid(s)
                if not valid:
                    print(f"Filtered invalid structure: {msg}")
                    continue

                formula = s.composition.reduced_formula
                cid = f"gen_mattergen_{formula}_{uuid.uuid4().hex[:8]}"
                out_path = output_dir / f"{cid}.cif"
                CifWriter(s, symprec=0.1).write_file(str(out_path))
                written_cifs.append(out_path)

                if len(written_cifs) >= num_samples:
                    break

        print(f"Successfully generated {len(written_cifs)} valid CIFs for {chemsys}.")
        return written_cifs
```

---

### Step 5.5: CLI Entry Point `scripts/03_generate_crystals.py`
```python
import argparse
from pathlib import Path
from src.generative.config import GenerativePipelineConfig
from src.generative.model_loader import ModelLoader
from src.generative.sampler import CrystalSampler

def main():
    parser = argparse.ArgumentParser(description="De Novo Crystal Generation for Acidic OER Catalysts")
    parser.add_argument("--config", type=str, default="configs/generative.yaml")
    parser.add_argument("--chemsys", type=str, default=None, help="Target system (e.g. Ti-Mn-O)")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of crystals to generate")
    parser.add_argument("--output-dir", type=str, default="data/raw_cifs/generated")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    args = parser.parse_args()

    cfg = GenerativePipelineConfig.from_yaml(Path(args.config))
    if args.device:
        cfg.model.device = args.device

    model = ModelLoader.load_model(cfg.model)
    sampler = CrystalSampler(model, cfg)

    target_systems = [args.chemsys] if args.chemsys else cfg.targets
    out_dir = Path(args.output_dir)

    for chemsys in target_systems:
        sampler.sample_chemical_space(chemsys, args.num_samples, out_dir)

if __name__ == "__main__":
    main()
```

---

## 6. End-to-End Verification Protocol

### 6.1 Unit & Mock Test (`tests/test_generative.py`)
Run automated sanity checks:
```powershell
.venv-generative\Scripts\pytest tests/test_generative.py -v
```
Checks:
1. `CrystalValidator` blocks overlapping atoms ($d < 1.2\text{ \AA}$) and non-oxides.
2. `CrystalValidator` passes valid reference rutile and spinel structures.
3. YAML configuration correctly loads and overrides target parameters.

### 6.2 Smoke Test Run
Generate 5 test structures for the `Ti-Mn-O` space:
```powershell
.venv-generative\Scripts\python scripts/03_generate_crystals.py --chemsys Ti-Mn-O --num-samples 5 --output-dir data/raw_cifs/generated --device cuda
```
Confirm:
- 5 files named `gen_mattergen_*.cif` are present in `data/raw_cifs/generated/`.

### 6.3 Downstream Funnel Integration Test
Switch to the main simulation environment and execute the Stage 1 Bulk Stability Filter:
```powershell
.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated
```
Confirm:
1. MACE-MP relaxes each generated crystal structure to $|F| \le 0.05\text{ eV/\AA}$.
2. Relaxed structures and metadata are stored in `results/01_bulk_stability/`.
3. Energy above hull ($E_{\text{hull}}$) is evaluated against cached reference phase diagrams in `data/mp_cache/`, successfully screening viable candidates ($E_{\text{hull}} \le 0.08\text{ eV/atom}$).
```

---

🔬 The next logical stage in this discovery pipeline is **Stage 2 (Acid Electrochemical Stability)**: would you like an instruction specification for the Pourbaix diagram dissolution solver that evaluates these relaxed crystals under PEM operating conditions (\\(\text{pH} \le 2\\), \\(U \ge 1.5\text{ V}\\))?