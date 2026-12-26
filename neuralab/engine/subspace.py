"""Train exactly d coordinates in a fixed affine weight subspace."""

import hashlib

import torch

from neuralab.store import atomic_file

from .runtime import hash_state


class Subspace:
    def __init__(self, model, spec, store, saved=None):
        self.model = model
        sizes = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
        self.params = dict(sizes)
        self.initial = torch.cat([p.detach().reshape(-1) for _, p in sizes])
        n = self.initial.numel()
        d = int(spec["dim"])
        k = int(spec.get("basis_dim", d))
        seed = int(spec.get("seed", 0))
        if not 1 <= d <= k <= n:
            raise ValueError(f"子空间维度 {d} 与方向数 {k} 必须位于 1 到 {n} 之间。")
        if n * k > 50_000_000:
            raise ValueError(
                f"方向基单独需要 {n * k * 4 / 1e6:.0f} MB，当前显式基上限 200 MB。请降低维度。"
            )
        if spec.get("identity") and k != n:
            raise ValueError("单位基对照需要完整维度。")
        key = hashlib.sha256(str((n, k, seed, bool(spec.get("identity")))).encode()).hexdigest()
        path = store.path(f"bases/{key}.pt")
        if not path.exists():
            if spec.get("identity"):
                q = torch.eye(n)
            else:
                data = torch.randn(n, k, generator=torch.Generator().manual_seed(seed))
                q = torch.linalg.qr(data, mode="reduced").Q.contiguous()
            with atomic_file(path) as f:
                torch.save(q, f)
        else:
            q = torch.load(path, weights_only=True, map_location="cpu")
        self.digest = hash_state(q)
        self.basis = q[:, :d].to(self.initial)
        self.u = torch.nn.Parameter(self.initial.new_zeros(d))
        self.names = list(self.params)
        if saved is not None:
            if self.digest != saved["digest"] or self.names != saved["names"]:
                raise ValueError("子空间方向基或参数次序与原实验不一致。")
            self.u.data.copy_(saved["u"])
            self.initial = saved["initial"].to(self.u)
        spec.update(basis_key=key, n=n, basis_sha256=self.digest)

    def state(self):
        return {"initial": self.initial, "u": self.u.detach(), "digest": self.digest, "names": self.names}

    def weights(self):
        w = self.initial + self.basis @ self.u
        result = {}
        offset = 0
        for name, p in self.params.items():
            result[name] = w[offset : offset + p.numel()].view_as(p)
            offset += p.numel()
        return result

    def __call__(self, x):
        return torch.func.functional_call(self.model, self.weights(), x)

    @torch.no_grad()
    def materialize(self):
        for name, w in self.weights().items():
            self.params[name].copy_(w)
