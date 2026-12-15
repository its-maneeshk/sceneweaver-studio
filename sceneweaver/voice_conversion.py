"""Optional local RVC voice conversion."""

from __future__ import annotations

import sys
from pathlib import Path


class RVCConverter:
    def __init__(self, models: Path):
        self.models = models

    def available_models(self) -> list[str]:
        if not self.models.is_dir():
            return []
        return sorted(path.stem for path in self.models.glob("*.pth"))

    def convert(
        self, source: Path, destination: Path, model: str, pitch: int,
        device: str = "auto", index_rate: float = 0.66,
    ) -> Path:
        if model not in self.available_models():
            raise FileNotFoundError(f"RVC model '{model}' was not found in {self.models}.")
        if not 0 <= index_rate <= 1:
            raise ValueError("RVC index rate must be between 0 and 1.")
        try:
            from rvc_python.infer import RVCInference
        except ImportError as error:
            raise RuntimeError(
                "RVC conversion is optional. Install it with "
                "`python -m pip install '.[rvc]'` using its supported Python runtime."
            ) from error
        if device == "auto":
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
            except Exception as error:
                print(
                    f"[RVC] CUDA device check failed ({error}); using CPU.",
                    file=sys.stderr,
                )
                device = "cpu"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._convert_with(
                RVCInference, source, destination, model, pitch, device,
                index_rate)
        except Exception as error:
            if not device.startswith("cuda"):
                raise
            print(
                f"[RVC] CUDA conversion failed ({error}); retrying on CPU.",
                file=sys.stderr,
            )
            destination.unlink(missing_ok=True)
            try:
                self._convert_with(
                    RVCInference, source, destination, model, pitch, "cpu",
                    index_rate)
            except Exception as cpu_error:
                raise RuntimeError(
                    "RVC conversion failed on CUDA and CPU fallback: "
                    f"{cpu_error}"
                ) from cpu_error
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("RVC finished without producing a converted WAV.")
        return destination

    def _convert_with(
        self,
        inference_class,
        source: Path,
        destination: Path,
        model: str,
        pitch: int,
        device: str,
        index_rate: float,
    ) -> None:
        converter = inference_class(models_dir=str(self.models), device=device)
        converter.load_model(model)
        converter.set_params(
            f0method="rmvpe", f0up_key=int(pitch), index_rate=index_rate)
        converter.infer_file(str(source), str(destination))
