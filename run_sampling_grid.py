from collections.abc import Iterable
from dataclasses import dataclass
import zlib


SETTINGS: dict[str, dict] = {
    "greedy": {"greedy": True, "temperature": 1.0, "top_k": None, "top_p": None},
    "t0.5": {"greedy": False, "temperature": 0.5, "top_k": None, "top_p": None},
    "t0.8": {"greedy": False, "temperature": 0.8, "top_k": None, "top_p": None},
    "t1.0": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": None},
    "t1.2": {"greedy": False, "temperature": 1.2, "top_k": None, "top_p": None},
    "topk10": {"greedy": False, "temperature": 1.0, "top_k": 10, "top_p": None},
    "topk50": {"greedy": False, "temperature": 1.0, "top_k": 50, "top_p": None},
    "topp0.9": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": 0.9},
    "topp0.95": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": 0.95},
}


@dataclass(frozen=True)
class SamplingJob:
    setting: str
    prompt_id: int
    sample_idx: int
    seed: int


def job_seed(setting: str, prompt_id: int, sample_idx: int) -> int:
    """Deterministic 32-bit seed derived from (setting, prompt_id, sample_idx)."""
    key = f"{setting}:{prompt_id}:{sample_idx}".encode("utf-8")
    return zlib.crc32(key) & 0xFFFFFFFF


def build_jobs(
    prompts: list[dict],
    settings: Iterable[str] | dict[str, dict] = SETTINGS,
    samples_per_prompt: int = 5,
) -> list[SamplingJob]:
    """Build deterministic list of sampling jobs across prompts and settings."""
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")

    setting_names = list(settings.keys()) if isinstance(settings, dict) else list(settings)
    jobs: list[SamplingJob] = []
    for setting_name in setting_names:
        if setting_name not in SETTINGS:
            raise ValueError(f"Setting '{setting_name}' không nằm trong SETTINGS")
        is_greedy = bool(SETTINGS[setting_name]["greedy"])
        n_samples = 1 if is_greedy else samples_per_prompt
        for prompt in prompts:
            prompt_id = int(prompt["id"])
            for sample_idx in range(n_samples):
                jobs.append(
                    SamplingJob(
                        setting=setting_name,
                        prompt_id=prompt_id,
                        sample_idx=sample_idx,
                        seed=job_seed(setting_name, prompt_id, sample_idx),
                    )
                )
    return jobs
