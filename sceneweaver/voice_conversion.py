"""Optional local RVC voice conversion."""

from __future__ import annotations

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
        device: str = "auto",
    ) -> Path:
        if model not in self.available_models():
            raise FileNotFoundError(f"RVC model '{model}' was not found in {self.models}.")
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
        destination.parent.mkdir(parents=True, exist_ok=True)
        converter = RVCInference(models_dir=str(self.models), device=device)
        converter.load_model(model)
        converter.set_params(f0method="rmvpe", f0up_key=int(pitch), index_rate=0.66)
        converter.infer_file(str(source), str(destination))
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("RVC finished without producing a converted WAV.")
        return destination
