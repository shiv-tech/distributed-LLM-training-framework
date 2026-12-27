"""TitanTrain. Importing this package does not initialize CUDA or a process group."""

from .config import Config, ModelConfig, ParallelConfig, preset

__all__ = ["Config", "ModelConfig", "ParallelConfig", "preset"]
__version__ = "0.1.0"
