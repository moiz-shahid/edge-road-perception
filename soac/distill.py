"""Small-object-aware feature distillation and quantization-aware fine-tuning for Ultralytics YOLO.

Everything is added from outside the library, through three documented extension points:
  * a DetectionTrainer subclass passed as  model.train(trainer=...)
  * trainer callbacks (on_train_start, on_train_batch_start, on_fit_epoch_end, on_train_end)
  * the model's `criterion` attribute, which BaseModel.loss() calls as criterion(preds, batch)

Distillation (training only, the deployed student is unchanged)
    The teacher is frozen. For every batch both networks see the same augmented images. We read the three
    neck feature maps (P3, P4, P5 - the inputs of the Detect head) of both, map the student's channels to
    the teacher's with a 1x1 convolution, standardise every channel to zero mean / unit variance, and
    penalise the squared difference, weighted per cell by soac.kdmask:
        L_kd = mean over levels of  sum(w * mean_c (s_hat - t_hat)^2) / sum(w)
        L    = L_detection + lambda * L_kd
    Standardising (as in PKD, Cao et al. 2022) makes the term insensitive to the different activation
    scales of a nano and a small/medium model, so one lambda works across teachers.

Quantization-aware fine-tuning
    Simulates in the forward pass what the INT8 export will do, with straight-through gradients:
    per-channel symmetric 8-bit weights and per-tensor asymmetric 8-bit activations at the input and
    output of every convolution that the exporter quantizes (the final prediction convolutions of the
    head stay in float, as in the exported graph). BatchNorm statistics are frozen so the network behaves
    like the fused deployment graph. The fake-quant machinery lives only in the live training model: the
    EMA weights that get saved are an ordinary FP32 checkpoint, which the normal INT8 export then
    quantizes with freshly calibrated ranges.

Written against the Ultralytics 8.4 API (see docs/METHOD.md for the exact assumptions).
"""
from __future__ import annotations

import contextlib
import csv
import types
from pathlib import Path

import torch
import torch.nn as nn

from .kdmask import build_weight_maps, emphasis_share

KD_MODES = {"kd": "uniform", "fgkd": "fg", "sokd": "small"}


def _unwrap(model):
    """Strip DataParallel / torch.compile wrappers."""
    for attr in ("module", "_orig_mod"):
        while isinstance(getattr(model, attr, None), nn.Module):
            model = getattr(model, attr)
    return model


class _Tap:
    """Records the inputs of a module (the Detect head receives the list of neck feature maps)."""

    def __init__(self, module: nn.Module):
        self.feats = None
        self.handle = module.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        x = args[0]
        self.feats = list(x) if isinstance(x, (list, tuple)) else [x]  # copy: the head may edit the list in place

    def pop(self):
        feats, self.feats = self.feats, None
        return feats

    def remove(self):
        self.handle.remove()


def _standardize(f: torch.Tensor) -> torch.Tensor:
    mean = f.mean(dim=(0, 2, 3), keepdim=True)
    std = f.std(dim=(0, 2, 3), keepdim=True)
    return (f - mean) / (std + 1e-6)


def _neck_channels(model: nn.Module, device) -> list:
    """Channel count of each feature map entering the Detect head, found with one dry forward pass."""
    m = _unwrap(model)
    tap = _Tap(m.model[-1])
    was_training = m.training
    m.eval()
    try:
        with torch.no_grad():
            m(torch.zeros(1, 3, 128, 128, device=device))
        return [int(f.shape[1]) for f in tap.pop()]
    finally:
        tap.remove()
        m.train(was_training)


class Distiller:
    def __init__(self, student: nn.Module, teacher_weights, device, mode: str = "small", weight: float = 2.0, alpha: float = 8.0, tau_lo: float = 16.0, tau_hi: float = 64.0, dilate: int = 1):
        from ultralytics import YOLO

        self.mode, self.weight = mode, float(weight)
        self.alpha, self.tau_lo, self.tau_hi, self.dilate = float(alpha), float(tau_lo), float(tau_hi), int(dilate)
        teacher = YOLO(str(teacher_weights)).model.float().to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.teacher = teacher
        s_ch, t_ch = _neck_channels(student, device), _neck_channels(teacher, device)
        if len(s_ch) != len(t_ch):
            raise ValueError(f"student and teacher have different numbers of pyramid levels: {s_ch} vs {t_ch}")
        self.adapters = nn.ModuleList(nn.Conv2d(cs, ct, kernel_size=1) for cs, ct in zip(s_ch, t_ch)).to(device)
        self.t_tap = _Tap(_unwrap(teacher).model[-1])
        self.s_tap = None
        self.channels = (s_ch, t_ch)
        self._sum, self._share, self._n = 0.0, 0.0, 0

    def attach(self, student: nn.Module) -> None:
        self.s_tap = _Tap(_unwrap(student).model[-1])

    def detach(self) -> None:
        for tap in (self.s_tap, self.t_tap):
            if tap is not None:
                tap.remove()
        self.s_tap = None

    def loss(self, batch: dict):
        """Distillation term for the batch whose student forward pass has just run (None if not available)."""
        s_feats = self.s_tap.pop() if self.s_tap is not None else None
        if s_feats is None:
            return None
        imgs = batch["img"]
        with torch.no_grad():
            self.teacher(imgs)
        t_feats = self.t_tap.pop()
        B, _, H, W = imgs.shape
        maps = build_weight_maps(
            batch["bboxes"].detach().float().cpu().numpy(),
            batch["batch_idx"].detach().cpu().numpy(),
            B,
            (H, W),
            [tuple(f.shape[2:]) for f in s_feats],
            mode=self.mode,
            alpha=self.alpha,
            tau_lo=self.tau_lo,
            tau_hi=self.tau_hi,
            dilate=self.dilate,
        )
        dev = imgs.device
        no_amp = torch.autocast(device_type=dev.type, enabled=False) if dev.type in ("cuda", "cpu") else contextlib.nullcontext()
        total = torch.zeros((), device=dev, dtype=torch.float32)
        with no_amp:  # the statistics below are computed in float32 even when the trainer uses mixed precision
            for i, (fs, ft) in enumerate(zip(s_feats, t_feats)):
                fs = self.adapters[i](fs.float())
                d2 = (_standardize(fs) - _standardize(ft.float())).pow(2).mean(dim=1, keepdim=True)  # [B, 1, h, w]
                w = torch.from_numpy(maps[i]).to(dev)
                total = total + (w * d2).sum() / w.sum().clamp_min(1.0)
        total = total / len(s_feats)
        self._sum += float(total.detach())
        self._share += emphasis_share(maps)
        self._n += 1
        return total

    def pop_stats(self):
        if not self._n:
            return None
        out = (self._sum / self._n, self._share / self._n, self._n)
        self._sum, self._share, self._n = 0.0, 0.0, 0
        return out


class KDCriterion:
    """Wraps the detection loss: same call signature, distillation term appended to the loss vector."""

    def __init__(self, base, distiller: Distiller):
        self.base = base
        self.kd = distiller

    def __getattr__(self, name):  # anything else the trainer asks of the criterion goes to the original
        base = self.__dict__.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def __call__(self, preds, batch):
        out = self.base(preds, batch)
        kd = self.kd.loss(batch)
        if kd is None:
            return out
        loss, rest = out[0], tuple(out[1:])
        term = kd * self.kd.weight * batch["img"].shape[0]  # Ultralytics scales its losses by the batch size
        if torch.is_tensor(loss) and loss.ndim >= 1 and loss.numel() > 1:
            loss = torch.cat([loss, term.reshape(1).to(loss.dtype)])  # the trainer sums this vector
        else:
            loss = loss + term
        return (loss,) + rest


# ------------------------------------------------------------------------------- quantization-aware
def _fake_quant_weight(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric int8 with a straight-through gradient."""
    scale = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8) / 127.0
    wq = torch.clamp(torch.round(w / scale), -127, 127) * scale
    return w + (wq - w).detach()


def _qconv_forward(self, x):
    return self._conv_forward(x, _fake_quant_weight(self.weight), self.bias)


class QATState:
    """Installs / removes INT8 simulation on a live model without changing its modules or parameters."""

    def __init__(self, momentum: float = 0.99):
        self.momentum = momentum
        self.handles, self.patched, self.bns = [], [], []
        self.active = True

    def _fake_quant_act(self, x: torch.Tensor, obs: dict) -> torch.Tensor:
        if not self.active:
            return x
        xf = x.float()
        with torch.no_grad():
            lo, hi = torch.clamp(xf.amin(), max=0.0), torch.clamp(xf.amax(), min=0.0)  # the range must contain zero
            if obs["lo"] is None:
                obs["lo"], obs["hi"] = lo, hi
            else:
                obs["lo"] = self.momentum * obs["lo"] + (1 - self.momentum) * lo
                obs["hi"] = self.momentum * obs["hi"] + (1 - self.momentum) * hi
            scale = (obs["hi"] - obs["lo"]).clamp_min(1e-8) / 255.0
            zero = torch.round(-obs["lo"] / scale)
        xc = torch.minimum(torch.maximum(xf, obs["lo"]), obs["hi"])  # values outside the range get no gradient
        xq = (torch.round(xc / scale + zero) - zero) * scale
        return (xc + (xq - xc).detach()).to(x.dtype)

    def install(self, model: nn.Module) -> int:
        from ultralytics.nn.modules.conv import Conv as UConv

        m = _unwrap(model)
        head = m.model[-1]
        head_ids = {id(x) for x in head.modules()}
        block_of = {id(b.conv): b for b in m.modules() if isinstance(b, UConv) and isinstance(getattr(b, "conv", None), nn.Conv2d)}
        count = 0
        for conv in [x for x in m.modules() if isinstance(x, nn.Conv2d)]:
            block = block_of.get(id(conv))
            if id(conv) in head_ids and block is None:
                continue  # final prediction convolutions and the DFL layer are not quantized by the exporter
            obs_in, obs_out = {"lo": None, "hi": None}, {"lo": None, "hi": None}
            self.handles.append(conv.register_forward_pre_hook(lambda mod, args, o=obs_in: (self._fake_quant_act(args[0], o),) + tuple(args[1:])))
            conv.forward = types.MethodType(_qconv_forward, conv)
            self.patched.append(conv)
            bn = getattr(block, "bn", None) if block is not None else None
            target = bn if isinstance(bn, nn.BatchNorm2d) else conv  # deployed conv output = conv fused with its BatchNorm
            if isinstance(bn, nn.BatchNorm2d):
                self.bns.append(bn)
            self.handles.append(target.register_forward_hook(lambda mod, args, out, o=obs_out: self._fake_quant_act(out, o)))
            count += 1
        return count

    def freeze_bn(self) -> None:
        for bn in self.bns:
            bn.eval()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        for conv in self.patched:
            if "forward" in conv.__dict__:
                del conv.__dict__["forward"]
        self.handles, self.patched, self.bns = [], [], []


# ----------------------------------------------------------------------------------------- trainer
def _on_train_start(trainer):
    from ultralytics.utils import LOGGER

    model = _unwrap(trainer.model)
    d = getattr(trainer, "_distiller", None)
    if d is not None:
        d.attach(model)
        base = getattr(model, "criterion", None) or model.init_criterion()
        model.criterion = KDCriterion(base, d)
        LOGGER.info(f"SOAC distillation: mode={d.mode} lambda={d.weight} alpha={d.alpha} student/teacher neck channels={d.channels}")
    q = getattr(trainer, "_qat_cfg", None)
    if q:
        trainer._qat = QATState()
        n = trainer._qat.install(model)
        LOGGER.info(f"SOAC QAT: INT8 simulation on {n} convolutions, BatchNorm statistics frozen")


def _on_train_batch_start(trainer):
    q = getattr(trainer, "_qat", None)
    if q is not None:
        q.freeze_bn()


def _on_fit_epoch_end(trainer):
    d = getattr(trainer, "_distiller", None)
    stats = d.pop_stats() if d is not None else None
    if stats is None:
        return
    from ultralytics.utils import LOGGER

    kd, share, n = stats
    LOGGER.info(f"SOAC distillation: epoch {trainer.epoch + 1} mean L_kd={kd:.4f}, weight share on boosted cells={share:.3f} ({n} batches)")
    path = Path(trainer.save_dir) / "kd_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["epoch", "kd_loss", "boosted_weight_share", "batches"])
        w.writerow([trainer.epoch + 1, f"{kd:.6f}", f"{share:.6f}", n])


def _on_train_end(trainer):
    model = _unwrap(trainer.model)
    d = getattr(trainer, "_distiller", None)
    if d is not None:
        d.detach()
        if isinstance(getattr(model, "criterion", None), KDCriterion):
            model.criterion = None
    q = getattr(trainer, "_qat", None)
    if q is not None:
        q.remove()


def make_trainer(kd: dict | None = None, qat: bool = False):
    """Return a DetectionTrainer subclass with distillation (kd = Distiller arguments) and/or QAT switched on."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class SoacTrainer(DetectionTrainer):
        _kd_cfg = dict(kd) if kd else None
        _qat_cfg = bool(qat)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._distiller, self._qat = None, None
            self.add_callback("on_train_start", _on_train_start)
            self.add_callback("on_train_batch_start", _on_train_batch_start)
            self.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
            self.add_callback("on_train_end", _on_train_end)

        def build_optimizer(self, *args, **kwargs):
            optimizer = super().build_optimizer(*args, **kwargs)
            if self._kd_cfg and self._distiller is None:
                model = kwargs.get("model", args[0] if args else self.model)
                self._distiller = Distiller(_unwrap(model), device=self.device, **self._kd_cfg)
                # The 1x1 adapters are trained with the student but are not part of it: they get their own
                # parameter group (same settings as the weight group, no weight decay) and are never saved.
                template = next((g for g in optimizer.param_groups if g.get("param_group") == "weight"), optimizer.param_groups[0])
                group = {k: v for k, v in template.items() if k != "params"}
                group["params"] = list(self._distiller.adapters.parameters())
                group["weight_decay"] = 0.0
                optimizer.add_param_group(group)
            return optimizer

    return SoacTrainer
