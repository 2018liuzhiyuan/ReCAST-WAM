import torch.nn as nn

from ..inference.frame_joint import infer_frame_joint_window
from ..model.modules.codecs import video_latent_codec as video_codec
from .losses import frame_training_loss


class WAMTrainingModule(nn.Module):
    """DDP/DeepSpeed-facing objective wrapper around the core InternW0-delta model."""

    def __init__(self, wam: nn.Module, rgb_gpu_config=None) -> None:
        super().__init__()
        self.wam = wam
        self.rgb_gpu = None
        if rgb_gpu_config is not None:
            from .gpu_rgb import GPURGBPreprocessor

            self.rgb_gpu = GPURGBPreprocessor(rgb_gpu_config, wam.device)

    def forward(
        self,
        sample=None,
        *,
        operation: str = "training_loss",
        tiled: bool = False,
        **kwargs,
    ):
        if operation == "training_loss":
            gpu_rgb_active = "gpu_rgb_params" in sample
            if gpu_rgb_active:
                if self.rgb_gpu is None:
                    raise RuntimeError("Deferred RGB batch requires the rank-side GPU preprocessor")
                sample = self.rgb_gpu(sample)
            loss, metrics = frame_training_loss(
                self.wam, sample, tiled=tiled, global_step=kwargs.pop("global_step", None)
            )
            metrics["gpu_rgb_augmentation"] = loss.detach().new_tensor(float(gpu_rgb_active))
            return loss, metrics
        if operation == "encode_video_latents":
            return video_codec.encode_video_latents(self.wam, **kwargs)
        if operation == "decode_latents":
            return video_codec.decode_latents(self.wam, **kwargs)
        if operation == "infer_frame_joint_window":
            return infer_frame_joint_window(self.wam, **kwargs)
        raise ValueError(f"Unsupported WAM distributed operation: {operation!r}")
