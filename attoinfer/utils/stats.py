from dataclasses import dataclass, field


@dataclass(slots=True)
class CacheStats:
    prompt_tokens: int = 0
    gpu_hit_tokens: int = 0
    num_admitted: int = 0

    cpu_hit_tokens: int = 0
    disk_hit_tokens: int = 0
    nonprefix_hit_tokens: int = 0
    accepted_tokens: int = 0
    spec_steps: int = 0
    num_preempted: int = 0

    def record_admit(self, prompt_tokens: int, gpu_hit_tokens: int,
                     cpu_hit_tokens: int = 0, disk_hit_tokens: int = 0,
                     nonprefix_hit_tokens: int = 0) -> None:
        self.prompt_tokens += prompt_tokens
        self.gpu_hit_tokens += gpu_hit_tokens
        self.cpu_hit_tokens += cpu_hit_tokens
        self.disk_hit_tokens += disk_hit_tokens
        self.nonprefix_hit_tokens += nonprefix_hit_tokens
        self.num_admitted += 1

    def record_preempt(self) -> None:
        self.num_preempted += 1

    def reset(self) -> None:
        for f in self.__slots__:
            setattr(self, f, 0)

    def snapshot(self) -> dict:
        p = self.prompt_tokens or 1
        return {
            "prompt_tokens": self.prompt_tokens,
            "num_admitted": self.num_admitted,
            "num_preempted": self.num_preempted,
            "gpu_hit_tokens": self.gpu_hit_tokens,
            "cpu_hit_tokens": self.cpu_hit_tokens,
            "disk_hit_tokens": self.disk_hit_tokens,
            "nonprefix_hit_tokens": self.nonprefix_hit_tokens,
            "gpu_hit_rate": round(self.gpu_hit_tokens / p, 4),
            "total_hit_rate": round(
                (self.gpu_hit_tokens + self.cpu_hit_tokens
                 + self.disk_hit_tokens + self.nonprefix_hit_tokens) / p, 4),
            "mean_accept_length": (
                round(self.accepted_tokens / self.spec_steps, 3) if self.spec_steps else None),
        }
