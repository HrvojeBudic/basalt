"""A dory2 pack (NVIDIA Nemotron-Labs Dory 2.0 4B: looped hybrid Gated DeltaProduct + NoPE GQA + squared-ReLU MLP)
straight from the official BF16 checkpoint, for tools/convert/convert.py.

Supports --quant fp8 (default), nvfp4, or bf16:
  - token_embd.weight: BF16 as stored.
  - norms (attn_norm, output_norm, loop_seam.entry_norm, ssm_norm): F32 (NO +1 offset — Dory 2.0 uses standard RMSNorm).
  - loop conditioner, seam, conditioning heads, biases, state_update.base_alpha_raw: F32.
  - loop_conditioning.{down_proj,up_proj}, state_update.proj.weight, ssm_ab.weight (concat [a_proj; b_proj]): BF16.
  - mixer.A_log -> ssm_a = -exp(A_log) F32; mixer.dt_bias -> ssm_dt.bias F32.
  - mixer.conv1d.weight [11264, 1, 4] -> ssm_conv1d.weight F32 [4, 11264] (tap-major, coalesced across channels).
  - Main projections (mlp up/down, attn q/k/v/o, gdp v/k/q/z/out):
      * bf16  : BF16 (type 30)
      * fp8   : F8_E4M3 (type 44) with per-tensor FP32 scale (<name>.scale [1])
      * nvfp4 : NVFP4_PLANES (type 45) with per-tensor FP32 scale (<name>.scale [1])
  - output.weight (lm_head):
      * bf16  : BF16 (type 30)
      * fp8 / nvfp4 : F8_E4M3 (type 44) rows with per-row FP32 scales (output.scale [vocab]) unless --head nvfp4.
  - tokenizer/*, meta: copied from tokenizer.json, tokenizer_config.json, chat_template.jinja, config.json.

Every matrix width/height in Dory 2.0 4B is an exact multiple of 256/128 (zero padding needed).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_gemma4 as G
import checkpoint_qwen35 as Q
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "dory2"
TYPE_ID = {"F32": 0, "BF16": 30, "F8_E4M3": 44, "NVFP4_PLANES": 45}
FP4_ROWS_PER_JOB = 512
ROWS_PER_JOB = 4096


class Tensor:
    def __init__(self, name: str, form: str, src: str | tuple[str, str], how: str, ne: list[int]):
        self.name = name
        self.form = form
        self.src = src
        self.how = how
        self.ne = ne
        self.type_id = TYPE_ID[form]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        if self.form == "F32":
            return 4 * n
        if self.form == "BF16":
            return 2 * n
        if self.form == "F8_E4M3":
            return n
        if self.form == "NVFP4_PLANES":
            return n // 64 * 36
        raise S.ConvertError(f"unknown tensor form {self.form}")


class Plan:
    def __init__(self, ck: C.Checkpoint, quant: str = "fp8", head: str | None = None):
        cfg = ck.config
        if cfg.get("model_type") != "dory2":
            raise S.ConvertError(f"config.json: model_type {cfg.get('model_type')!r}, expected 'dory2'")
        if quant not in ("bf16", "fp8", "nvfp4", "nvfp4-pure"):
            raise S.ConvertError(f"unsupported --quant {quant!r} for dory2 (expected bf16, fp8, nvfp4, or nvfp4-pure)")
        self.ck = ck
        self.cfg = cfg
        self.quant = quant
        self.head_quant = head if head else ("bf16" if quant == "bf16" else "fp8")
        if self.head_quant == "nvfp4" and quant == "bf16":
            raise S.ConvertError("--head nvfp4 requires --quant fp8 or nvfp4")

        self.h = int(cfg["hidden_size"])
        self.ff = int(cfg["intermediate_size"])
        self.n_vocab = int(cfg["vocab_size"])
        self.n_layers = int(cfg["num_hidden_layers"])
        self.n_in = int(cfg["n_input_layers"])
        self.n_rec = int(cfg["n_recurrent_layers"])
        self.n_out = int(cfg["n_output_layers"])
        if self.n_in + self.n_rec + self.n_out != self.n_layers:
            raise S.ConvertError("n_input_layers + n_recurrent_layers + n_output_layers != num_hidden_layers")
        self.kinds = list(cfg["layer_types"])
        if len(self.kinds) != self.n_layers:
            raise S.ConvertError("len(layer_types) != num_hidden_layers")
        self.n_head = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.hk = int(cfg["linear_num_key_heads"])
        self.sk = int(cfg["linear_key_head_dim"])
        self.hv = int(cfg["linear_num_value_heads"])
        self.sv = int(cfg["linear_value_head_dim"])
        self.m = int(cfg["linear_num_householder"])
        self.conv_k = int(cfg["linear_conv_kernel_dim"])
        self.cond_h = int(cfg["loop_conditioning_hidden_size"])
        self.rank = int(cfg["loop_adapter_rank"])

        kd = self.hk * self.sk
        vd = self.hv * self.sv
        cd = self.m * vd + (self.m + 1) * kd
        self.tensors: dict[str, Tensor] = {}

        # Embeddings & output norm/head
        self._raw("token_embd.weight", "model.embed_tokens.weight", "BF16", [self.h, self.n_vocab])
        self._raw("output_norm.weight", "model.norm_f.weight", "F32", [self.h])
        if self.head_quant == "bf16":
            self._raw("output.weight", "lm_head.weight", "BF16", [self.h, self.n_vocab])
        elif self.head_quant == "nvfp4":
            self._fp4("output.weight", "lm_head.weight", [self.h, self.n_vocab])
        else:
            self._f8("output.weight", "lm_head.weight", [self.h, self.n_vocab], per_row=True)

        # Global loop conditioner, seam, state_update
        for name, src, ne in (
            ("loop_cond.up.weight", "model.loop_conditioner.mlp.0.weight", [2 * self.cond_h, self.cond_h]),
            ("loop_cond.up.bias", "model.loop_conditioner.mlp.0.bias", [self.cond_h]),
            ("loop_cond.down.weight", "model.loop_conditioner.mlp.2.weight", [self.cond_h, self.cond_h]),
            ("loop_cond.down.bias", "model.loop_conditioner.mlp.2.bias", [self.cond_h]),
            ("loop_seam.entry_norm.weight", "model.loop_seam.entry_norm.weight", [self.h]),
            ("loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.weight", [self.cond_h, self.h]),
            ("loop_seam.entry_gamma.bias", "model.loop_seam.entry_gamma.bias", [self.h]),
            ("loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.weight", [self.cond_h, self.h]),
            ("loop_seam.entry_beta.bias", "model.loop_seam.entry_beta.bias", [self.h]),
            ("loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.weight", [self.cond_h, self.h]),
            ("loop_seam.exit_gate.bias", "model.loop_seam.exit_gate.bias", [self.h]),
            ("loop_seam.input_mix.weight", "model.loop_seam.input_mix.weight", [self.cond_h, self.h]),
            ("loop_seam.input_mix.bias", "model.loop_seam.input_mix.bias", [self.h]),
            ("state_update.base_alpha_raw", "model.state_update.base_alpha_raw", [self.h]),
            ("state_update.proj.bias", "model.state_update.proj.bias", [self.h]),
        ):
            self._raw(name, src, "F32", ne)
        self._raw("state_update.proj.weight", "model.state_update.proj.weight", "BF16", [self.h, self.h]) if self.quant == "bf16" else self._f8("state_update.proj.weight", "model.state_update.proj.weight", [self.h, self.h], per_row=True)

        for il, kind in enumerate(self.kinds):
            lp = f"model.layers.{il}."
            bp = f"blk.{il}."
            self._raw(bp + "attn_norm.weight", lp + "norm.weight", "F32", [self.h])

            if il >= self.n_in:
                cp = lp + "loop_conditioning."
                cb = bp + "lc."
                for cname, ne in (
                    ("gamma_head.weight", [self.cond_h, self.h]),
                    ("gamma_head.bias", [self.h]),
                    ("beta_head.weight", [self.cond_h, self.h]),
                    ("beta_head.bias", [self.h]),
                    ("gate_head.weight", [self.cond_h, self.h]),
                    ("gate_head.bias", [self.h]),
                ):
                    self._raw(cb + cname, cp + cname, "F32", ne)
                if self.rank > 0:
                    self._raw(cb + "adapter_gate.weight", cp + "adapter_gate.weight", "F32", [self.cond_h, self.rank])
                    self._raw(cb + "adapter_gate.bias", cp + "adapter_gate.bias", "F32", [self.rank])
                    if self.quant == "bf16" or self.rank % 128 != 0:
                        self._raw(cb + "down_proj.weight", cp + "down_proj.weight", "BF16", [self.h, self.rank])
                        self._raw(cb + "up_proj.weight", cp + "up_proj.weight", "BF16", [self.rank, self.h])
                    else:
                        self._f8(cb + "down_proj.weight", cp + "down_proj.weight", [self.h, self.rank], per_row=True)
                        self._f8(cb + "up_proj.weight", cp + "up_proj.weight", [self.rank, self.h], per_row=True)

            is_boundary = (il < 2 or il >= self.n_layers - 2)
            if kind == "mlp":
                self._proj(bp + "ffn_up.weight", lp + "mixer.up_proj.weight", [self.h, self.ff], protect=is_boundary)
                self._proj(bp + "ffn_down.weight", lp + "mixer.down_proj.weight", [self.ff, self.h], protect=is_boundary)
            elif kind == "full_attention":
                qd = self.n_head * self.head_dim
                kvd = self.n_kv * self.head_dim
                # Protect all 6 full-attention layers in Per-Row FP8 for Hybrid NVFP4-HQ
                self._proj(bp + "attn_q.weight", lp + "mixer.q_proj.weight", [self.h, qd], protect=True)
                self._proj(bp + "attn_k.weight", lp + "mixer.k_proj.weight", [self.h, kvd], protect=True)
                self._proj(bp + "attn_v.weight", lp + "mixer.v_proj.weight", [self.h, kvd], protect=True)
                self._proj(bp + "attn_output.weight", lp + "mixer.o_proj.weight", [qd, self.h], protect=True)
            elif kind == "linear_attention":
                self._proj(bp + "gdp_v.weight", lp + "mixer.v_proj.weight", [self.h, self.m * vd], protect=is_boundary)
                self._proj(bp + "gdp_k.weight", lp + "mixer.k_proj.weight", [self.h, self.m * kd], protect=is_boundary)
                self._proj(bp + "gdp_q.weight", lp + "mixer.q_proj.weight", [self.h, kd], protect=is_boundary)
                self._proj(bp + "gdp_z.weight", lp + "mixer.z_proj.weight", [self.h, vd], protect=is_boundary)
                self._proj(bp + "ssm_out.weight", lp + "mixer.out_proj.weight", [vd, self.h], protect=True)
                self._check(lp + "mixer.a_proj.weight", [self.hv, self.h], ("BF16",))
                self._check(lp + "mixer.b_proj.weight", [self.m * self.hv, self.h], ("BF16",))
                self.tensors[bp + "ssm_ab.weight"] = Tensor(
                    bp + "ssm_ab.weight",
                    "BF16",
                    (lp + "mixer.a_proj.weight", lp + "mixer.b_proj.weight"),
                    "ab_concat",
                    [self.h, (self.m + 1) * self.hv],
                )
                self._check(lp + "mixer.A_log", [self.hv], ("BF16", "F32"))
                self.tensors[bp + "ssm_a"] = Tensor(bp + "ssm_a", "F32", lp + "mixer.A_log", "negexp", [self.hv])
                self._raw(bp + "ssm_dt.bias", lp + "mixer.dt_bias", "F32", [self.hv])
                self._check(lp + "mixer.conv1d.weight", [cd, 1, self.conv_k], ("BF16", "F32"))
                # Stored tap-major [conv_k, cd] (ne = [cd, conv_k]) for coalesced GPU loads across channels.
                self.tensors[bp + "ssm_conv1d.weight"] = Tensor(
                    bp + "ssm_conv1d.weight", "F32", lp + "mixer.conv1d.weight", "conv_t", [cd, self.conv_k]
                )
                self._raw(bp + "ssm_norm.weight", lp + "mixer.norm.weight", "F32", [vd])
            else:
                raise S.ConvertError(f"layer {il}: unknown layer_type {kind!r}")

        used = set()
        for t in self.tensors.values():
            if isinstance(t.src, tuple):
                used.update(t.src)
            else:
                used.add(t.src)
        extra = [k for k in ck.t if k not in used]
        if extra:
            raise S.ConvertError("unmapped checkpoint tensors: " + ", ".join(extra[:8]))

    def _check(self, src: str, shape: list[int], dtypes=("BF16", "F32")) -> None:
        if src not in self.ck.t:
            raise S.ConvertError(f"missing tensor {src}")
        _, _, dt, got, _ = self.ck.t[src]
        if dt not in dtypes:
            raise S.ConvertError(f"{src}: dtype {dt}, expected one of {dtypes}")
        if list(got) != list(shape):
            raise S.ConvertError(f"{src}: shape {list(got)}, expected {list(shape)}")

    def _raw(self, name: str, src: str, form: str, ne: list[int]) -> None:
        self._check(src, list(reversed(ne)), ("BF16",) if form == "BF16" else ("BF16", "F32"))
        self.tensors[name] = Tensor(name, form, src, "id", ne)

    def _proj(self, name: str, src: str, ne: list[int], protect: bool = False) -> None:
        if self.quant == "bf16":
            self._raw(name, src, "BF16", ne)
        elif self.quant == "nvfp4-pure":
            self._fp4(name, src, ne)
        elif self.quant == "nvfp4":
            if protect:
                self._f8(name, src, ne, per_row=True)
            else:
                self._fp4(name, src, ne)
        else:
            # fp8: Per-Row FP8 across all projections (~BF16 quality, 0% decode penalty)
            self._f8(name, src, ne, per_row=True)

    def _f8(self, name: str, src: str, ne: list[int], per_row: bool = False) -> None:
        self._check(src, [ne[1], ne[0]], ("BF16",))
        if ne[0] % 128 or ne[1] % 128:
            raise S.ConvertError(f"{src}: F8_E4M3 needs shape multiples of 128, got {ne}")
        self.tensors[name] = Tensor(name, "F8_E4M3", src, "rows" if per_row else "f8", ne)
        sname = name[: -len(".weight")] + ".scale"
        self.tensors[sname] = Tensor(
            sname, "F32", src, "row_scales" if per_row else "scale", [ne[1]] if per_row else [1]
        )

    def _fp4(self, name: str, src: str, ne: list[int]) -> None:
        self._check(src, [ne[1], ne[0]], ("BF16",))
        if ne[1] % 128 or ne[0] % 256:
            raise S.ConvertError(f"{src}: NVFP4_PLANES needs rows % 128 == 0 and cols % 256 == 0, got {ne}")
        self.tensors[name] = Tensor(name, "NVFP4_PLANES", src, "fp4", ne)
        sname = name[: -len(".weight")] + ".scale"
        self.tensors[sname] = Tensor(sname, "F32", src, "fp4_scale", [1])

    def _raw_bf16_bytes(self, src: str) -> bytes:
        p, off, dt, shape, _ = self.ck.t[src]
        if dt != "BF16":
            raise S.ConvertError(f"{src}: expected BF16, got {dt}")
        n = int(np.prod(shape))
        with open(p, "rb") as f:
            f.seek(off)
            return f.read(2 * n)

    def raw_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        if t.how == "ab_concat":
            a_src, b_src = t.src
            return self._raw_bf16_bytes(a_src) + self._raw_bf16_bytes(b_src)
        if t.form == "BF16" and t.how == "id":
            return self._raw_bf16_bytes(t.src)
        if t.how == "scale":
            x = np.array([G._f8_scale(G._amax(self.ck, t.src))], dtype=np.float32)
        elif t.how == "fp4_scale":
            x = np.array([Q.fp4q_global(G._amax(self.ck, t.src))], dtype=np.float32)
        elif t.how == "row_scales":
            x = Q.f8q_row_scales(G._row_amax(self.ck, t.src))
        elif t.how == "negexp":
            x = (-np.exp(self.ck.values(t.src).astype(np.float64))).astype(np.float32)
        elif t.how == "conv_t":
            arr = self.ck.values(t.src).astype(np.float32)
            # [cd, 1, conv_k] -> [conv_k, cd]
            x = np.ascontiguousarray(arr[:, 0, :].T, dtype=np.float32)
        else:
            x = np.ascontiguousarray(self.ck.values(t.src), dtype=np.float32)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} contains a non-finite value")
        return x.astype("<f4").tobytes()

    def chunks(self, name: str, pool, depth: int = 32):
        t = self.tensors[name]
        p, off, _, (src_rows, src_cols), _ = self.ck.t[t.src]
        K, rows = t.ne
        if t.how == "fp4":
            gs = float(Q.fp4q_global(G._amax(self.ck, t.src)))
            jobs = (
                ("fp4q", str(p), off, K, r, min(FP4_ROWS_PER_JOB, rows - r), gs)
                for r in range(0, rows, FP4_ROWS_PER_JOB)
            )
            scales = []
            for b in S.bounded_imap(pool, Q._job, jobs, depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"{name}: {b}")
                scales.append(b[1])
                yield b[0]
            yield Q.nvfp4_scale_tiles(np.concatenate(scales)).tobytes()
            return
        if t.how == "rows":
            sc = Q.f8q_row_scales(G._row_amax(self.ck, t.src))
            jobs = (
                ("f8rows", str(p), off, src_cols, K, r, min(ROWS_PER_JOB, rows - r), src_rows, sc[r : r + ROWS_PER_JOB])
                for r in range(0, rows, ROWS_PER_JOB)
            )
        else:
            s = G._f8_scale(G._amax(self.ck, t.src))
            jobs = (
                ("f8", str(p), off, src_cols, K, r, min(ROWS_PER_JOB, rows - r), src_rows, s)
                for r in range(0, rows, ROWS_PER_JOB)
            )
        for b in S.bounded_imap(pool, G._job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


def tokenizer_kv(ck: C.Checkpoint) -> dict:
    """Preserve Dory 2.0's ByteLevel BPE vocab, merges, and added tokens directly."""
    d = ck.dir
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise S.ConvertError("tokenizer.json: expected BPE model")
    n_vocab = int(ck.config["vocab_size"])
    vocab = model["vocab"]
    rev = {int(i): tok for tok, i in vocab.items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    tokens: list[str] = []
    types: list[int] = []
    for i in range(n_vocab):
        if i in added:
            tokens.append(added[i]["content"])
            types.append(C.CONTROL if added[i].get("special") else C.USER_DEFINED)
        elif i in rev:
            tokens.append(rev[i])
            types.append(C.NORMAL)
        else:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
    merges = []
    for mg in model.get("merges", []):
        if isinstance(mg, list):
            merges.append(mg[0] + " " + mg[1])
        else:
            merges.append(str(mg))
    kv = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": ARCH,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.bos_token_id": int(ck.config.get("bos_token_id", 1)),
        "tokenizer.ggml.eos_token_id": int(ck.config.get("eos_token_id", 11)),
        "tokenizer.ggml.padding_token_id": int(ck.config.get("pad_token_id", 11)),
        "tokenizer.ggml.add_bos_token": bool(tcfg.get("add_bos_token", False)),
    }
    gen = d / "generation_config.json"
    if gen.is_file():
        gcfg = json.loads(gen.read_text(encoding="utf-8"))
        eos = gcfg.get("eos_token_id")
        if isinstance(eos, list) and eos:
            kv["tokenizer.ggml.eos_token_id"] = int(eos[0])
            kv["tokenizer.ggml.eos_token_ids"] = [int(x) for x in eos]
    tpl = d / "chat_template.jinja"
    if tpl.is_file():
        kv["tokenizer.chat_template"] = tpl.read_text(encoding="utf-8")
    return kv


def model_kv(ck: C.Checkpoint, name: str, quant: str, head_quant: str) -> dict:
    cfg = ck.config
    pattern = "".join("M" if k == "linear_attention" else ("*" if k == "full_attention" else "-") for k in cfg["layer_types"])
    kv = {
        "general.architecture": ARCH,
        "general.name": name,
        "general.license": "openmdw-1.1",
        f"{ARCH}.block_count": int(cfg["num_hidden_layers"]),
        f"{ARCH}.embedding_length": int(cfg["hidden_size"]),
        f"{ARCH}.feed_forward_length": int(cfg["intermediate_size"]),
        f"{ARCH}.context_length": int(cfg["max_position_embeddings"]),
        f"{ARCH}.attention.head_count": int(cfg["num_attention_heads"]),
        f"{ARCH}.attention.head_count_kv": int(cfg["num_key_value_heads"]),
        f"{ARCH}.attention.key_length": int(cfg["head_dim"]),
        f"{ARCH}.attention.layer_norm_rms_epsilon": float(cfg["rms_norm_eps"]),
        f"{ARCH}.ssm.state_size": int(cfg["linear_key_head_dim"]),
        f"{ARCH}.ssm.group_count": int(cfg["linear_num_key_heads"]),
        f"{ARCH}.ssm.time_step_rank": int(cfg["linear_num_value_heads"]),
        f"{ARCH}.ssm.value_head_dim": int(cfg["linear_value_head_dim"]),
        f"{ARCH}.ssm.conv_kernel": int(cfg["linear_conv_kernel_dim"]),
        f"{ARCH}.ssm.householder_count": int(cfg["linear_num_householder"]),
        f"{ARCH}.input_layer_count": int(cfg["n_input_layers"]),
        f"{ARCH}.recurrent_layer_count": int(cfg["n_recurrent_layers"]),
        f"{ARCH}.output_layer_count": int(cfg["n_output_layers"]),
        f"{ARCH}.default_loops": int(cfg.get("n_recurrent_loops", 2)),
        f"{ARCH}.loop_conditioning_hidden_size": int(cfg["loop_conditioning_hidden_size"]),
        f"{ARCH}.loop_conditioning_max_loops": int(cfg["loop_conditioning_max_loops"]),
        f"{ARCH}.loop_adapter_rank": int(cfg["loop_adapter_rank"]),
        f"{ARCH}.loop_input_mixing": bool(cfg.get("loop_input_mixing", True)),
        f"{ARCH}.layer_pattern": pattern,
        f"{ARCH}.quant": quant,
        f"{ARCH}.head_quant": head_quant,
    }
    kv.update(tokenizer_kv(ck))
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer

    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    quant = a.quant or "fp8"
    try:
        ck = C.Checkpoint(a.checkpoint, single=(pathlib.Path(a.checkpoint) / "model.safetensors").is_file())
        plan = Plan(ck, quant=quant, head=a.head)
        suffix = {"bf16": "BF16", "fp8": "FP8", "nvfp4": "NVFP4", "nvfp4-pure": "NVFP4-PURE"}[quant]
        name = a.name or f"NVIDIA-Nemotron-Labs-Dory2.0-4B-{suffix}"
        kv = model_kv(ck, name, plan.quant, plan.head_quant)
    except S.ConvertError as e:
        die(str(e))

    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print(f"converting dory2 ({quant}, head={plan.head_quant}) -> {out}", flush=True)
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t0 = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                if info.form in ("F8_E4M3", "NVFP4_PLANES"):
                    parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
                else:
                    parts.append(plan.raw_bytes(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tens = {}
            for n, off in zip(names, offs):
                t_ = plan.tensors[n]
                tens[n] = {
                    "type": t_.form,
                    "type_id": t_.type_id,
                    "shape": [int(x) for x in t_.ne],
                    "bytes": t_.expected_bytes(),
                    "offset": off,
                }
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [
                    {
                        "path": p.name,
                        "size": p.stat().st_size,
                        "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p),
                    }
                    for p in ck.files
                ],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "OpenMDW License Agreement, version 1.1"},
                "hf_config": ck.config,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "quant": plan.quant,
                    "head_quant": plan.head_quant,
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
