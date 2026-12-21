#!/usr/bin/env python3
"""qwen35_ref.py: tools/hf2mlf.py and the engine against Qwen3.5's math.

Writes a tiny Qwen3.5 checkpoint laid out as Hugging Face ships one (bf16
safetensors under model.language_model.*, q_proj holding [q | gate] per head,
zero-centered norms, A_log, a [C, 1, K] conv, an MTP head and a vision tensor
to leave out, an eos that is not the chat's), converts it with
tools/hf2mlf.py, and holds the engine's logits (build/logits, a prefill and
token by token) against a numpy reference written from transformers'
modeling_qwen3_5.py. Then the tool dialect the header carries from the chat
template, and the line `hakm MODEL --info` prints for the agent.

    python3 tests/qwen35_ref.py build/logits ./hakm
"""
import json, os, struct, subprocess, sys, tempfile

try:
    import numpy as np
except ImportError:
    print("qwen35-check: no numpy, skipped")
    sys.exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
D, H, KVH, HD, F, V = 64, 4, 2, 32, 96, 300
KH, VH, KD, VD, K = 2, 4, 16, 16, 4
C = 2 * KH * KD + VH * VD
RD = HD // 4
TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention",
         "linear_attention", "full_attention"]
EPS, THETA = 1e-6, 1e7
L = "model.language_model."


def bf16(a):
    """a rounded to bf16 (nearest, ties to even): the float32 values and the bits"""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return (bits.astype(np.uint32) << 16).view(np.float32), bits


def checkpoint(d, rng):
    W, files = {}, {}

    def put(name, a, dtype="BF16"):
        a = np.asarray(a, np.float32)
        if dtype == "BF16":
            v, bits = bf16(a)
            W[name], files[name] = v.astype(np.float64), ("BF16", a.shape, bits.tobytes())
        else:
            W[name], files[name] = a.astype(np.float64), ("F32", a.shape, a.tobytes())

    def mat(rows, cols):
        return rng.standard_normal((rows, cols)) / np.sqrt(cols)

    put(L + "embed_tokens.weight", rng.standard_normal((V, D)))
    put(L + "norm.weight", 0.2 * rng.standard_normal(D))
    for l, kind in enumerate(TYPES):
        p = f"{L}layers.{l}."
        put(p + "input_layernorm.weight", 0.2 * rng.standard_normal(D))
        put(p + "post_attention_layernorm.weight", 0.2 * rng.standard_normal(D))
        put(p + "mlp.gate_proj.weight", mat(F, D))
        put(p + "mlp.up_proj.weight", mat(F, D))
        put(p + "mlp.down_proj.weight", mat(D, F))
        if kind == "linear_attention":
            a = p + "linear_attn."
            put(a + "in_proj_qkv.weight", mat(C, D))
            put(a + "in_proj_z.weight", mat(VH * VD, D))
            put(a + "in_proj_b.weight", mat(VH, D))
            put(a + "in_proj_a.weight", mat(VH, D))
            put(a + "conv1d.weight", rng.standard_normal((C, 1, K)) / 2)
            put(a + "dt_bias", 0.5 * rng.standard_normal(VH), "F32")
            put(a + "A_log", np.log(rng.uniform(0.5, 4.0, VH)), "F32")
            put(a + "norm.weight", 1.0 + 0.2 * rng.standard_normal(VD))
            put(a + "out_proj.weight", mat(D, VH * VD))
        else:
            s = p + "self_attn."
            put(s + "q_proj.weight", mat(2 * H * HD, D))
            put(s + "k_proj.weight", mat(KVH * HD, D))
            put(s + "v_proj.weight", mat(KVH * HD, D))
            put(s + "o_proj.weight", mat(D, H * HD))
            put(s + "q_norm.weight", 0.2 * rng.standard_normal(HD))
            put(s + "k_norm.weight", 0.2 * rng.standard_normal(HD))
    # what the converter must leave out
    put("mtp.fc.weight", mat(D, 2 * D))
    put("model.visual.patch_embed.proj.weight", mat(8, 3))

    hdr, blobs, off = {}, [], 0
    for name, (dt, shape, b) in files.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hj = json.dumps(hdr).encode()
    hj += b" " * (-len(hj) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))

    tc = {"model_type": "qwen3_5_text", "hidden_size": D, "num_hidden_layers": len(TYPES), "intermediate_size": F,
          "num_attention_heads": H, "num_key_value_heads": KVH, "head_dim": HD,
          "linear_num_key_heads": KH, "linear_num_value_heads": VH, "linear_key_head_dim": KD,
          "linear_value_head_dim": VD, "linear_conv_kernel_dim": K, "layer_types": TYPES,
          "full_attention_interval": 4, "vocab_size": V, "rms_norm_eps": EPS, "hidden_act": "silu",
          "attn_output_gate": True, "tie_word_embeddings": True, "max_position_embeddings": 4096,
          "eos_token_id": 256, "mlp_only_layers": [],
          "rope_parameters": {"rope_type": "default", "rope_theta": THETA, "partial_rotary_factor": 0.25,
                              "mrope_interleaved": True, "mrope_section": [1, 1, 2]}}
    json.dump({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
               "text_config": tc, "tie_word_embeddings": True}, open(os.path.join(d, "config.json"), "w"))
    # GPT-2's byte symbols, then the specials; the chat's eos is <|im_end|>
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    vocab = {chr(c): i for i, c in enumerate(cs)}
    added = [{"id": 256 + i, "content": t, "special": True} for i, t in enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])]
    tok = {"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added,
           "pre_tokenizer": {"type": "ByteLevel"}, "decoder": {"type": "ByteLevel"}}
    json.dump(tok, open(os.path.join(d, "tokenizer.json"), "w"))
    json.dump({"eos_token": "<|im_end|>"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    with open(os.path.join(d, "chat_template.jinja"), "w") as f:
        f.write(XML_TEMPLATE)
    return W


# the tool parts of the two templates, as Qwen3.5 and Qwen3 write them
XML_TEMPLATE = ("{{- '<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\n"
                "value_1\\n</parameter>\\n</function>\\n</tool_call>' }}")
JSON_TEMPLATE = ("{{- '<tool_call>\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n"
                 "</tool_call>' }}")


def reference(W, toks, zero_centered=True, gate=True):
    """transformers' Qwen3.5 text model in doubles, K and V rounded to f16 as the
    engine's cache holds them"""
    def norm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * ((1.0 + w) if zero_centered else w)

    def silu(x):
        return x / (1.0 + np.exp(-x))

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    def softplus(x):
        return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))

    def l2(u):
        return u / np.sqrt((u * u).sum(-1, keepdims=True) + 1e-6)

    T = len(toks)
    x = W[L + "embed_tokens.weight"][toks]
    for l, kind in enumerate(TYPES):
        p = f"{L}layers.{l}."
        h = norm(x, W[p + "input_layernorm.weight"])
        if kind == "linear_attention":
            a_ = p + "linear_attn."
            mixed = h @ W[a_ + "in_proj_qkv.weight"].T
            z = (h @ W[a_ + "in_proj_z.weight"].T).reshape(T, VH, VD)
            b = h @ W[a_ + "in_proj_b.weight"].T
            a = h @ W[a_ + "in_proj_a.weight"].T
            cw = W[a_ + "conv1d.weight"][:, 0, :]
            pad = np.vstack([np.zeros((K - 1, C)), mixed])
            conv = silu(np.stack([(pad[t:t + K].T * cw).sum(-1) for t in range(T)]))
            q = l2(conv[:, :KH * KD].reshape(T, KH, KD)) / np.sqrt(KD)
            k = l2(conv[:, KH * KD:2 * KH * KD].reshape(T, KH, KD))
            v = conv[:, 2 * KH * KD:].reshape(T, VH, VD)
            q, k = np.repeat(q, VH // KH, axis=1), np.repeat(k, VH // KH, axis=1)   # repeat_interleave
            beta = sig(b)
            g = -np.exp(W[a_ + "A_log"]) * softplus(a + W[a_ + "dt_bias"])
            S, out = np.zeros((VH, KD, VD)), np.zeros((T, VH, VD))
            for t in range(T):
                S = S * np.exp(g[t])[:, None, None]
                delta = (v[t] - np.einsum("hij,hi->hj", S, k[t])) * beta[t][:, None]
                S = S + np.einsum("hi,hj->hij", k[t], delta)
                out[t] = np.einsum("hij,hi->hj", S, q[t])
            out = out / np.sqrt((out * out).mean(-1, keepdims=True) + EPS) * W[a_ + "norm.weight"] * silu(z)
            o = out.reshape(T, VH * VD) @ W[a_ + "out_proj.weight"].T
        else:
            s_ = p + "self_attn."
            qg = (h @ W[s_ + "q_proj.weight"].T).reshape(T, H, 2 * HD)
            q, gt = qg[..., :HD], qg[..., HD:].reshape(T, H * HD)
            k = (h @ W[s_ + "k_proj.weight"].T).reshape(T, KVH, HD)
            v = (h @ W[s_ + "v_proj.weight"].T).reshape(T, KVH, HD)
            q, k = norm(q, W[s_ + "q_norm.weight"]), norm(k, W[s_ + "k_norm.weight"])
            ang = np.arange(T)[:, None] * (1.0 / THETA ** (np.arange(0, RD, 2) / RD))[None, :]
            cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]
            sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]

            def rope(u):
                r = u[..., :RD]
                rh = np.concatenate([-r[..., RD // 2:], r[..., :RD // 2]], -1)
                return np.concatenate([r * cos + rh * sin, u[..., RD:]], -1)
            q, k = rope(q), rope(k)
            k, v = k.astype(np.float16).astype(np.float64), v.astype(np.float16).astype(np.float64)
            o = np.zeros((T, H, HD))
            for t in range(T):
                for hh in range(H):
                    kh = hh // (H // KVH)
                    sc = k[:t + 1, kh] @ q[t, hh] / np.sqrt(HD)
                    pr = np.exp(sc - sc.max())
                    o[t, hh] = (pr / pr.sum()) @ v[:t + 1, kh]
            o = o.reshape(T, H * HD)
            o = (o * sig(gt) if gate else o) @ W[s_ + "o_proj.weight"].T
        x = x + o
        h = norm(x, W[p + "post_attention_layernorm.weight"])
        m = p + "mlp."
        x = x + (silu(h @ W[m + "gate_proj.weight"].T) * (h @ W[m + "up_proj.weight"].T)) @ W[m + "down_proj.weight"].T
    return norm(x[-1], W[L + "norm.weight"]) @ W[L + "embed_tokens.weight"].T


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    logits, hakm = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    fails = 0

    def ck(ok, what):
        nonlocal fails
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
        fails += not ok

    with tempfile.TemporaryDirectory() as d:
        W = checkpoint(d, np.random.default_rng(5))
        mlf = os.path.join(d, "q35.mlf2")
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "..", "tools", "hf2mlf.py"), d, mlf],
                           capture_output=True, text=True)
        ck(r.returncode == 0, "tools/hf2mlf.py converts a Qwen3.5 checkpoint" + ("" if r.returncode == 0 else ": " + r.stderr.strip()[-300:]))
        if r.returncode:
            return 1
        h = open(mlf, "rb").read(128)
        f = struct.unpack_from("<4sIIIIIIIIIIffIIQQQIIIIIIIIII", h)
        arch, flags, eos, rope_dim, kh, vh, kd, vd, taps = f[2], f[13], f[19], f[22], f[23], f[24], f[25], f[26], f[27]
        ck(arch == 4 and flags == 2 | 16 | 32 | 64, "the header says qwen35: tied, GDN, the gate and a partial rope")
        ck((rope_dim, kh, vh, kd, vd, taps) == (RD, KH, VH, KD, VD, K), "with the rope width and the GDN sizes")
        ck(eos == 258, "its eos is the chat's <|im_end|>, not the config's <|endoftext|>")
        ck(h[124] == 2, "its tools byte says qwen-xml, from the chat template's <function=")
        info = subprocess.run([hakm, mlf, "--info"], capture_output=True, text=True)
        ck(info.returncode == 0 and info.stdout == "arch=qwen35 tools=qwen-xml\n",
           f"`hakm MODEL --info` prints arch=qwen35 tools=qwen-xml on stdout, alone ({info.stdout!r})")
        for tpl, want, name in ((JSON_TEMPLATE, 1, "qwen-json"), (None, 0, "unset")):
            p = os.path.join(d, "chat_template.jinja")
            if tpl is None:
                os.remove(p)
            else:
                open(p, "w").write(tpl)
            other = os.path.join(d, "other.mlf2")
            r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "..", "tools", "hf2mlf.py"), d, other],
                               capture_output=True, text=True)
            got = open(other, "rb").read(128)[124] if r.returncode == 0 else -1
            ck(got == want, f"a template that calls tools {'in JSON' if tpl else 'not at all'} writes {name}")
        toks = [5, 77, 140, 3, 299 - 50, 18, 201, 9, 33, 120, 64]
        ref = reference(W, toks)
        scale = np.abs(ref).max()
        for mode, env in (("a prefill", "0"), ("token by token", "1")):
            out = subprocess.run([logits, mlf] + [str(t) for t in toks], capture_output=True, text=True,
                                 env=dict(os.environ, LOGITS_DECODE=env))
            got = np.array([float(x) for x in out.stdout.split()]) if out.returncode == 0 else np.zeros(0)
            err = np.abs(got - ref).max() / scale if got.shape == ref.shape else float("inf")
            ck(err < 2e-3, f"the engine's logits, {mode}, match the reference (worst {err:.1e} of the largest)")
        # the check can tell: a reference that misses one of Qwen3.5's turns is far off
        far = min(np.abs(reference(W, toks, zero_centered=False) - ref).max(),
                  np.abs(reference(W, toks, gate=False) - ref).max()) / scale
        ck(far > 5e-2, f"and a reference without the (1 + w) norms or the gate is far from it ({far:.1e})")
    print("qwen35-check: " + ("all passed" if not fails else f"{fails} failed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
