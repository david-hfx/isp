"""Optional backend implementations."""

try:
    from .torch_pipeline import (
        TorchBLC, TorchDPC, TorchLSC, TorchRAWAWB, TorchRAWRNR,
        TorchDemosaic, TorchFalseColor, TorchAWB, TorchCCM, TorchDG,
        TorchGamma, TorchChromaDenoise, TorchSharpen, TorchToneMapping,
        TorchISP,
    )
except ModuleNotFoundError:
    # Torch is an optional dependency. Import concrete classes from
    # isp.backends.torch_pipeline only when torch is installed.
    pass
