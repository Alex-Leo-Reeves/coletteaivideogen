import os
import subprocess
import tempfile
from typing import Optional

import soundfile as sf
import torch
from cog import BasePredictor, Input, Path
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video

from mmaudio.eval_utils import (
    ModelConfig,
    all_models,
    generate as mmaudio_generate,
    load_video,
)
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.sequence_config import SequenceConfig
from mmaudio.model.utils.features_utils import FeaturesUtils


class Predictor(BasePredictor):
    def setup(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        model_id = os.getenv("WAN22_MODEL_ID", "Wan-AI/Wan2.2-T2V-A14B-Diffusers")
        self.pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
        )

        if os.getenv("CPU_OFFLOAD", "1") == "1" and self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)

        mmaudio_variant = os.getenv("MMAUDIO_VARIANT", "large_44k_v2")
        cfg: ModelConfig = all_models[mmaudio_variant]
        cfg.download_if_missing()

        self.seq_cfg: SequenceConfig = cfg.seq_cfg
        self.audio_net = (
            get_my_mmaudio(cfg.model_name).to(self.device, self.dtype).eval()
        )
        self.audio_net.load_weights(
            torch.load(cfg.model_path, map_location=self.device)
        )

        self.fm = FlowMatching(
            min_sigma=0,
            inference_mode=cfg.inference_mode,
            num_steps=cfg.num_steps,
        )
        self.feature_utils = (
            FeaturesUtils(
                tod_vae_ckpt=cfg.vae_path,
                synchformer_ckpt=cfg.synchformer_path,
                enable_conditions=True,
                mode=cfg.mode,
                bigvgan_vocoder_ckpt=cfg.bigvgan_path,
                need_vae_encoder=False,
            )
            .to(self.device, self.dtype)
            .eval()
        )

    def _mux_video_and_audio(
        self, silent_mp4: str, audio_wav: str, output_mp4: str
    ) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                silent_mp4,
                "-i",
                audio_wav,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                output_mp4,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _generate_audio_from_video(
        self, video_path: str, audio_prompt: str, out_wav: str, seed: Optional[int]
    ) -> None:
        duration_sec = min(float(self.seq_cfg.duration), 8.0)
        self.seq_cfg.duration = duration_sec
        self.audio_net.update_seq_lengths(
            self.seq_cfg.latent_seq_len,
            self.seq_cfg.clip_seq_len,
            self.seq_cfg.sync_seq_len,
        )

        video_info = load_video(video_path, duration_sec)
        rng = torch.Generator(device=self.device)
        if seed is not None:
            rng.manual_seed(seed)

        audios = mmaudio_generate(
            clip_frames=video_info.clip_frames,
            sync_frames=video_info.sync_frames,
            text=[audio_prompt],
            negative_text=[""],
            feature_utils=self.feature_utils,
            net=self.audio_net,
            fm=self.fm,
            rng=rng,
            cfg_strength=4.5,
        )
        audio_np = audios.float().cpu().numpy()[0]
        sf.write(out_wav, audio_np, self.seq_cfg.sampling_rate)

    def predict(
        self,
        prompt: str = Input(description="Visual prompt for video generation"),
        negative_prompt: str = Input(
            description="Optional negative prompt", default=""
        ),
        audio_prompt: str = Input(
            description="Sound effects / ambience prompt (defaults to visual prompt)",
            default="",
        ),
        with_audio: bool = Input(
            description="Generate synchronized audio with MMAudio and mux into MP4",
            default=True,
        ),
        width: int = Input(
            description="Video width (multiple of 16)", default=832, ge=256, le=1280
        ),
        height: int = Input(
            description="Video height (multiple of 16)", default=480, ge=256, le=720
        ),
        num_frames: int = Input(
            description="Number of frames (e.g., 81)", default=81, ge=17, le=129
        ),
        fps: int = Input(
            description="Output MP4 frames per second", default=16, ge=8, le=30
        ),
        num_inference_steps: int = Input(
            description="Denoising steps", default=25, ge=1, le=50
        ),
        guidance_scale: float = Input(
            description="Classifier-free guidance scale", default=4.0, ge=0.0, le=15.0
        ),
        seed: Optional[int] = Input(
            description="Random seed for reproducibility", default=None
        ),
    ) -> Path:
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)

        pipe_kwargs = dict(
            prompt=prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        if negative_prompt.strip():
            pipe_kwargs["negative_prompt"] = negative_prompt

        result = self.pipe(**pipe_kwargs)
        frames = result.frames[0]

        final_out = Path(tempfile.mkdtemp()) / "output.mp4"

        with tempfile.TemporaryDirectory() as tmpdir:
            silent_mp4 = os.path.join(tmpdir, "silent.mp4")
            export_to_video(frames, silent_mp4, fps=fps)

            if not with_audio:
                os.replace(silent_mp4, str(final_out))
                return final_out

            effective_audio_prompt = audio_prompt.strip() or prompt
            audio_wav = os.path.join(tmpdir, "audio.wav")
            self._generate_audio_from_video(
                video_path=silent_mp4,
                audio_prompt=effective_audio_prompt,
                out_wav=audio_wav,
                seed=seed,
            )
            self._mux_video_and_audio(silent_mp4, audio_wav, str(final_out))

        return final_out
