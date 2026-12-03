"""Reverse diffusion sampling and structure generation pipeline.

Coordinates MatterGen generation, pre-screening via CrystalValidator,
and serialization of valid CIF files into data/raw_cifs/generated/
with Materials Project-style sequential naming (matgen-00001.cif).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from typing import List, Optional, Sequence

from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.cif import CifWriter

from src.generative.config import GenerativePipelineConfig
from src.generative.validator import CrystalValidator

logger = logging.getLogger("generative.sampler")


def get_next_material_id(
    output_dir: Path,
    prefix: str = "matgen",
    digits: int = 5,
    additional_dirs: Optional[Sequence[Path]] = None,
) -> str:
    """Scans directories for existing <prefix>-XXXXX files and returns the next sequential ID.

    For example, if matgen-00001.cif and matgen-00002.cif exist, returns 'matgen-00003'.

    Args:
        output_dir: Primary directory to check (e.g., data/raw_cifs/generated).
        prefix: Naming prefix (default 'matgen').
        digits: Zero-padding width (default 5 -> 00001).
        additional_dirs: Optional extra directories to check (e.g. relaxed results).

    Returns:
        Next sequential material ID string.
    """
    dirs_to_check = [output_dir]
    if additional_dirs:
        dirs_to_check.extend(additional_dirs)

    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)")
    max_num = 0

    for d in dirs_to_check:
        if not d.is_dir():
            continue
        for f in d.glob(f"{prefix}-*"):
            match = pattern.match(f.stem)
            if match:
                try:
                    num = int(match.group(1))
                    if num > max_num:
                        max_num = num
                except ValueError:
                    pass

    next_num = max_num + 1
    return f"{prefix}-{next_num:0{digits}d}"


class CrystalSampler:
    """Manages conditional generation of crystal structures across target chemical spaces."""

    def __init__(
        self,
        config: GenerativePipelineConfig | None = None,
        model: Optional[object] = None,
        database_dirs: Optional[Sequence[Path | str]] = None,
    ):
        self.config = config or GenerativePipelineConfig()
        self.model = model

        if database_dirs is None:
            database_dirs = [
                self.config.output.output_dir,
                Path("results/01_bulk_stability/relaxed_cifs"),
            ]
            if getattr(self.config.validation, "check_benchmarks", True):
                database_dirs.append(Path("data/raw_cifs/benchmarks"))

        self.validator = CrystalValidator(
            config=self.config.validation,
            database_dirs=database_dirs,
        )
        self._crystal_generator = None

    def get_next_id(self, output_dir: Path) -> str:
        """Determines the next sequential material ID (e.g. 'matgen-00001')."""
        additional = []
        try:
            if output_dir.resolve() == self.config.output.output_dir.resolve():
                additional = [Path("results/01_bulk_stability/relaxed_cifs")]
        except Exception:
            pass
        return get_next_material_id(
            output_dir=output_dir,
            prefix=self.config.output.prefix,
            digits=self.config.output.digits,
            additional_dirs=additional,
        )

    def sample_chemical_space(
        self,
        chemsys: str,
        num_samples: int = 10,
        output_dir: Optional[Path | str] = None,
    ) -> List[Path]:
        """Generates candidate crystals within a specified chemical system.

        Args:
            chemsys: Chemical system string (e.g., 'Ti-Mn-O', 'Ta-Co-O').
            num_samples: Total number of valid crystals to produce.
            output_dir: Destination folder (defaults to config.output.output_dir).

        Returns:
            List of Path objects pointing to valid generated .cif files.
        """
        out_path = Path(output_dir) if output_dir else self.config.output.output_dir
        out_path.mkdir(parents=True, exist_ok=True)

        elements = [el.strip() for el in chemsys.split("-") if el.strip()]
        if "O" not in elements:
            logger.warning(
                f"Chemical system {chemsys} does not contain Oxygen. "
                "Adding 'O' for oxide catalyst discovery."
            )
            elements.append("O")
            chemsys = "-".join(sorted(elements))

        logger.info(f"Initiating crystal generation for chemical space: {chemsys}")
        logger.info(f"Target count: {num_samples} valid candidates -> {out_path}")

        written_cifs: List[Path] = []

        try:
            # 1. In-process MatterGen generation via CrystalGenerator
            written_cifs = self._generate_via_mattergen(chemsys, num_samples, out_path)
        except Exception as err:
            logger.warning(f"In-process MatterGen generation could not be invoked: {err}")
            logger.info("Falling back to CLI runner or direct model object...")

            try:
                # 2. Try CLI runner
                written_cifs = self._generate_via_mattergen_cli(chemsys, num_samples, out_path)
            except Exception as cli_err:
                logger.warning(f"MatterGen CLI runner also failed: {cli_err}")

                # 3. Try direct model object if attached
                if self.model is not None and hasattr(self.model, "sample"):
                    written_cifs = self._generate_via_model_object(elements, num_samples, out_path)
                else:
                    logger.error(
                        "MatterGen runtime is not available in the current environment.\n"
                        "Please ensure MatterGen is installed in the active environment:\n"
                        "  pip install mattergen\n"
                        "Or run test-mode sampling with the --test-mock flag."
                    )

        return written_cifs

    def _generate_via_mattergen(
        self,
        chemsys: str,
        num_samples: int,
        output_dir: Path,
    ) -> List[Path]:
        """Generates crystal structures directly using in-memory MatterGen CrystalGenerator."""
        from mattergen.generator import CrystalGenerator
        from mattergen.common.utils.eval_utils import MatterGenCheckpointInfo

        if self._crystal_generator is None:
            logger.info(f"Loading MatterGen model checkpoint [{self.config.model.pretrained_name}]...")
            checkpoint_info = MatterGenCheckpointInfo.from_hf_hub(
                self.config.model.pretrained_name
            )
            self._crystal_generator = CrystalGenerator(
                checkpoint_info=checkpoint_info,
                properties_to_condition_on={"chemical_system": chemsys},
                diffusion_guidance_factor=self.config.sampling.diffusion_guidance_factor,
                record_trajectories=False,
            )
            self._crystal_generator.prepare()
        else:
            self._crystal_generator.properties_to_condition_on = {"chemical_system": chemsys}
            self._crystal_generator.diffusion_guidance_factor = self.config.sampling.diffusion_guidance_factor

        batch_size = min(self.config.sampling.batch_size, num_samples)
        allowed_elements = {el.strip() for el in chemsys.split("-") if el.strip()}
        valid_cifs: List[Path] = []
        temp_dir = output_dir / f"_temp_mattergen_{uuid.uuid4().hex[:6]}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            while len(valid_cifs) < num_samples:
                logger.info(
                    f"Running diffusion batch (batch_size={batch_size}) for {chemsys}... "
                    f"({len(valid_cifs)}/{num_samples} valid candidates collected so far)"
                )
                t_gen_0 = time.time()
                structures = self._crystal_generator.generate(
                    batch_size=batch_size,
                    num_batches=1,
                    output_dir=str(temp_dir),
                )
                t_gen_elapsed = time.time() - t_gen_0
                per_struct_gen_time = round(t_gen_elapsed / max(1, len(structures)), 4)

                for s in structures:
                    is_valid, reason = self.validator.is_valid(s, allowed_elements=allowed_elements)
                    if is_valid:
                        mat_id = self.get_next_id(output_dir)
                        dest = output_dir / f"{mat_id}.cif"
                        CifWriter(s, symprec=0.1).write_file(str(dest))
                        valid_cifs.append(dest)

                        # Extract shadow uniqueness telemetry
                        uniq_info = getattr(s, "_uniqueness_info", {})
                        raw_rms = uniq_info.get("rms_dist")
                        rms_serialized = (
                            [float(x) for x in raw_rms]
                            if isinstance(raw_rms, (list, tuple))
                            else (float(raw_rms) if raw_rms is not None else None)
                        )
                        gen_meta = {
                            "material_id": mat_id,
                            "formula": s.composition.formula,
                            "reduced_formula": s.composition.reduced_formula,
                            "chemsys": chemsys,
                            "n_atoms": len(s),
                            "generation_time_s": per_struct_gen_time,
                            "is_predicted_duplicate": uniq_info.get("is_predicted_duplicate", False),
                            "predicted_duplicate_of": uniq_info.get("predicted_duplicate_of"),
                            "pre_check_time_s": uniq_info.get("check_time_s", 0.0),
                            "rms_dist": rms_serialized,
                            "audit_mode": self.config.validation.audit_mode,
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        meta_path = output_dir / f"{mat_id}_gen_meta.json"
                        try:
                            with open(meta_path, "w", encoding="utf-8") as mf:
                                json.dump(gen_meta, mf, indent=2)
                        except Exception as e:
                            logger.warning(f"Could not save {meta_path.name}: {e}")

                        # Register in memory for intra-session deduplication
                        self.validator.register_structure(s, dest.name)

                        status_tag = (
                            f"[FLAGGED PREDICTED DUPLICATE of {gen_meta['predicted_duplicate_of']}]"
                            if gen_meta["is_predicted_duplicate"]
                            else "[PREDICTED UNIQUE]"
                        )
                        logger.info(
                            f"Saved valid candidate: {dest.name} ({s.composition.reduced_formula}) "
                            f"{status_tag} (gen={per_struct_gen_time}s, check={gen_meta['pre_check_time_s']*1000:.2f}ms)"
                        )
                        if len(valid_cifs) >= num_samples:
                            break
                    else:
                        logger.warning(f"Filtered invalid structure: {reason}")
        finally:
            try:
                for rem in temp_dir.glob("*"):
                    if rem.is_file():
                        rem.unlink()
                temp_dir.rmdir()
            except Exception:
                pass

        return valid_cifs

    def _generate_via_mattergen_cli(
        self,
        chemsys: str,
        num_samples: int,
        output_dir: Path,
    ) -> List[Path]:
        """Invokes Microsoft's official `mattergen-generate` entry point via subprocess."""
        batch_size = min(self.config.sampling.batch_size, num_samples)
        num_batches = max(1, (num_samples + batch_size - 1) // batch_size)

        temp_results = output_dir / f"_temp_mattergen_{uuid.uuid4().hex[:6]}"
        temp_results.mkdir(parents=True, exist_ok=True)

        # Find mattergen-generate binary in the current Python environment
        exe_dir = Path(sys.executable).parent
        cli_exe = exe_dir / "mattergen-generate.exe"
        exe_path = str(cli_exe) if cli_exe.is_file() else "mattergen-generate"

        prop_dict = json.dumps({"chemical_system": chemsys})

        cmd = [
            exe_path,
            str(temp_results),
            f"--pretrained_name={self.config.model.pretrained_name}",
            f"--batch_size={batch_size}",
            f"--num_batches={num_batches}",
            f"--properties_to_condition_on={prop_dict}",
            f"--diffusion_guidance_factor={self.config.sampling.diffusion_guidance_factor}",
            "--record_trajectories=False",
        ]

        logger.info(f"Running MatterGen CLI command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"mattergen-generate failed: {result.stderr or result.stdout}")

        # Collect, validate, and move generated CIFs with sequential matgen-XXXXX names
        allowed_elements = {el.strip() for el in chemsys.split("-") if el.strip()}
        valid_cifs: List[Path] = []
        raw_cifs = list(temp_results.glob("**/*.cif"))

        for raw_cif in raw_cifs:
            try:
                struct = Structure.from_file(str(raw_cif))
                is_valid, reason = self.validator.is_valid(struct, allowed_elements=allowed_elements)
                if is_valid:
                    mat_id = self.get_next_id(output_dir)
                    dest = output_dir / f"{mat_id}.cif"
                    CifWriter(struct, symprec=0.1).write_file(str(dest))
                    valid_cifs.append(dest)
                    logger.info(f"Saved valid candidate: {dest.name} ({struct.composition.reduced_formula})")

                    if len(valid_cifs) >= num_samples:
                        break
                else:
                    logger.debug(f"Filtered invalid structure {raw_cif.name}: {reason}")
            except Exception as e:
                logger.debug(f"Could not parse {raw_cif.name}: {e}")

        # Clean up temporary run directory
        try:
            for rem in temp_results.glob("*"):
                if rem.is_file():
                    rem.unlink()
            temp_results.rmdir()
        except Exception:
            pass

        return valid_cifs

    def _generate_via_model_object(
        self,
        elements: Sequence[str],
        num_samples: int,
        output_dir: Path,
    ) -> List[Path]:
        """Samples directly from an in-memory MatterGen model instance."""
        valid_cifs: List[Path] = []
        structures = self.model.sample(
            elements=list(elements),
            batch_size=num_samples,
            guidance_scale=self.config.sampling.diffusion_guidance_factor,
        )

        for s in structures:
            is_valid, reason = self.validator.is_valid(s, allowed_elements=elements)
            if not is_valid:
                logger.debug(f"Filtered invalid structure: {reason}")
                continue

            mat_id = self.get_next_id(output_dir)
            out_cif = output_dir / f"{mat_id}.cif"
            CifWriter(s, symprec=0.1).write_file(str(out_cif))
            valid_cifs.append(out_cif)
            logger.info(f"Saved valid candidate: {out_cif.name} ({s.composition.reduced_formula})")

            if len(valid_cifs) >= num_samples:
                break

        return valid_cifs

    def generate_synthetic_test_cif(
        self,
        chemsys: str,
        output_dir: Optional[Path | str] = None,
    ) -> Path:
        """Generates a physically valid synthetic oxide crystal for smoke/unit testing.

        Constructs a prototypical perovskite/rutile unit cell using the requested
        element space and assigns the next sequential ID (e.g. matgen-00001.cif).
        """
        out_path = Path(output_dir) if output_dir else self.config.output.output_dir
        out_path.mkdir(parents=True, exist_ok=True)

        elements = [el.strip() for el in chemsys.split("-") if el.strip()]
        metals = [el for el in elements if el != "O"]

        # Simple tetragonal rutile-like prototype (a=4.6 Å, c=3.0 Å)
        lattice = Lattice.tetragonal(4.60, 2.98)
        m1 = metals[0] if metals else "Ti"
        m2 = metals[1] if len(metals) > 1 else m1

        species = [m1, m2, "O", "O"]
        coords = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
        ]

        struct = Structure(lattice, species, coords)
        mat_id = self.get_next_id(out_path)
        cif_file = out_path / f"{mat_id}.cif"

        CifWriter(struct, symprec=0.1).write_file(str(cif_file))
        logger.info(f"Generated synthetic test crystal: {cif_file.name} ({struct.composition.reduced_formula})")
        return cif_file
