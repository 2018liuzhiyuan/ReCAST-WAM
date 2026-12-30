"""Rank-side RGB augmentation; DataLoader workers never initialize CUDA."""
import json

import torch
from omegaconf import OmegaConf
from torchvision.transforms import functional as vision

from wam.datasets.lerobot.domain_aug_dataset import apply_domain
from wam.datasets.lerobot.rgb_augmentation import RGBClipPipeline
from wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


class GPURGBPreprocessor:
    def __init__(self, config, device):
        cfg = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config)
        if cfg.get('concat_multi_camera') != 'robotwin' or not cfg.get('single_canvas'):
            raise ValueError('GPU RGB currently requires the RoboTwin three-view single canvas')
        if cfg.get('image_sensor_noise', {}).get('enabled', False):
            raise ValueError('GPU RGB does not support the optional sensor-noise recipe')
        self.device = torch.device(device)
        self.pipeline = RGBClipPipeline(cfg.get('image_clip_augmentation'), cfg.get('image_photo_augmentation'))
        if self.pipeline.clip is None and self.pipeline.photo is None:
            raise ValueError('GPU RGB requires ClipAug or PhotoAug; disable deferred RGB for the legacy-only recipe')
        self.apply_color_to_vlm = cfg.get('image_color_jitter', {}).get('apply_to_vlm', False)
        self.height, self.width = map(int, cfg['video_size'])
        # Reuse the production tensor color/camera code without constructing a dataset.
        self.formatter = object.__new__(RobotVideoDataset)
        self.formatter.video_view_names = [x['key'] for x in cfg['shape_meta']['images']]
        if len(self.formatter.video_view_names) != 3:
            raise ValueError('GPU RoboTwin augmentation requires exactly three views')

    def _color_clip_photo(self, video, params, *, vlm=False):
        if not vlm or self.apply_color_to_vlm:
            video = self.formatter._apply_color_jitter_to_video(video, params['color'])
        return torch.stack([self.pipeline.apply_tensor(view, params['seed']) for view in video])

    def _camera_domain(self, video, params):
        if params['sensor'] is not None:
            raise ValueError('Deferred RGB received unsupported sensor noise')
        video = self.formatter._apply_camera_jitter_to_video(video, params['camera'])
        return apply_domain(video, params['domain'])

    def _pack(self, video):
        # V,T,C,H,W -> C,T,H_canvas,W_canvas; preserve the official T canvas.
        h, w = self.height, self.width
        top = h * 2 // 3
        left = w // 2
        high = vision.resize(video[0], [top, w], vision.InterpolationMode.BILINEAR, antialias=True)
        wrist_l = vision.resize(video[1], [h-top, left], vision.InterpolationMode.BILINEAR, antialias=True)
        wrist_r = vision.resize(video[2], [h-top, w-left], vision.InterpolationMode.BILINEAR, antialias=True)
        canvas = torch.cat([high, torch.cat([wrist_l, wrist_r], dim=-1)], dim=-2)
        return canvas.mul(2).sub(1).permute(1, 0, 2, 3).contiguous()

    @torch.no_grad()
    def __call__(self, sample):
        # Integer LUTs and float image interpolation/blending retain their
        # recipe precision even when the surrounding model uses BF16 AMP.
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self._process(sample)

    def _process(self, sample):
        if 'gpu_rgb_params' not in sample:
            return sample
        result = dict(sample)
        plans = [json.loads(value) for value in sample['gpu_rgb_params']]
        B = len(plans)
        # Bound temporary memory by processing one sample, including all T, at a time.
        for name in ['video', 'memory_video_anchor', 'memory_video_recent']:
            raw = sample.get(name)
            if raw is None:
                continue
            if raw.ndim != 6 or raw.shape[:3] != (B, 3, 3) or not raw.is_floating_point():
                raise ValueError(f'{name} must be float [B,V=3,C=3,T,H,W] before GPU augmentation')
            if raw.layout != torch.strided:
                raise ValueError('RGB input must be strided')
            raw = raw.to(device=self.device, dtype=torch.float32, non_blocking=True)
            canvases = []
            for b, params in enumerate(plans):
                video = raw[b].permute(0, 2, 1, 3, 4)  # V,T,C,H,W
                video = self._color_clip_photo(video, params)
                video = self._camera_domain(video, params)
                canvases.append(self._pack(video))
            result[name] = torch.stack(canvases)
        raw = sample.get('vlm_current_images')
        if raw is not None:
            if raw.ndim != 5 or raw.shape[:3] != (B, 3, 3) or raw.dtype != torch.uint8:
                raise ValueError('Raw VLM RGB must be uint8 [B,V=3,C=3,H,W]')
            raw = raw.to(self.device, non_blocking=True)
            images = []
            for b, params in enumerate(plans):
                pixels = raw[b].float().div(255).unsqueeze(1)
                pixels = self._color_clip_photo(pixels, params, vlm=True)
                # Match the existing VLM path's rounding between camera and domain transforms.
                pixels = self.formatter._apply_camera_jitter_to_video(pixels.mul(255), params['camera'])
                pixels = pixels.round().clamp(0, 255).to(torch.uint8).float().div(255)
                pixels = apply_domain(pixels, params['domain'])
                images.append(pixels.squeeze(1).mul(255).round().clamp(0, 255).to(torch.uint8))
            result['vlm_current_images'] = torch.stack(images)
        del result['gpu_rgb_params']
        return result
