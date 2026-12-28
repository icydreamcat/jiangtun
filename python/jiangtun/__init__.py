"""Jiangtun v7 for recurrent visual saliency prediction in images and frame sequences."""

__version__ = "0.2.0"

from .api import (
    FrameObservation,
    ImageObservation,
    JiangtunConfig,
    JiangtunModel,
    JiangtunStreamSession,
)
from .stream_v7_unified import (
    PipelinedUnifiedRuntime,
    build_stream_v7_net,
    migrate_v12_to_v7,
)

__all__ = [
    "__version__",
    "FrameObservation",
    "ImageObservation",
    "JiangtunConfig",
    "JiangtunModel",
    "JiangtunStreamSession",
    "PipelinedUnifiedRuntime",
    "build_stream_v7_net",
    "migrate_v12_to_v7",
]
