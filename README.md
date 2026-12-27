<p align="center">
  <a href="https://mithraeums.github.io">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://mithraeums.github.io/assets/banner-hako-night.png"/>
      <img src="https://mithraeums.github.io/assets/banner-hako.png" alt="hako: a from-scratch C inference engine for the inner chamber" width="100%"/>
    </picture>
  </a>
</p>

<p align="center">
  <em>A from-scratch C inference engine for the hako model family. Own loader, own kernels, own tokenizer. <code>hakm</code>.</em>
</p>

<p align="center">
  <a href="https://github.com/mithraeums/hako/releases"><img src="https://img.shields.io/badge/version-v0.0.19-ece7da?style=flat-square&labelColor=14130f" alt="v0.0.19"/></a>
  <img src="https://img.shields.io/badge/license-GPL--3.0-ece7da?style=flat-square&labelColor=14130f" alt="GPL-3.0"/>
  <img src="https://img.shields.io/badge/deps-libc%20%2B%20libm%20%2B%20pthread-ece7da?style=flat-square&labelColor=14130f" alt="deps"/>
  <img src="https://img.shields.io/badge/runtime-no%20llama.cpp%20%C2%B7%20no%20ollama-ece7da?style=flat-square&labelColor=14130f" alt="no llama.cpp / no ollama"/>
  <img src="https://img.shields.io/badge/models-hako--sho%20%C2%B7%20hako--koi-ece7da?style=flat-square&labelColor=14130f" alt="models"/>
</p>

<p align="center">
  <sub><a href="https://mithraeums.github.io">site</a> &nbsp;·&nbsp; <a href="https://github.com/mithraeums/hako/releases">releases</a> &nbsp;·&nbsp; <a href="https://huggingface.co/mithraeum">models</a> &nbsp;·&nbsp; <a href="https://github.com/mithraeums/hako-code">hako-code</a> (agent) &nbsp;·&nbsp; <a href="https://github.com/mithraeums/hako-edit">hako-edit</a> (editor) &nbsp;·&nbsp; <a href="https://github.com/mithraeums/hako-studio">hako-studio</a> (browser) &nbsp;·&nbsp; <a href="https://github.com/mithraeums">org</a></sub>
</p>

<br>

<!-- terminal media: real sessions through a pty, drawn in the night terminal at 2x (Code/mithraeums/.claude/web/look/media.py).
     one image per row, width only, never a height: GitHub can shrink them but never stretch them -->
<p align="center">
  <img src="https://github.com/mithraeums/mithraeums.github.io/blob/main/assets/readme-screenshots/hako/demo.gif?raw=true" alt="hakm --version, hakm list, then a live streaming answer from hako-sho ending on the prefill/decode split" width="100%"/>
</p>

<p align="center">
  <img src="https://github.com/mithraeums/mithraeums.github.io/blob/main/assets/readme-screenshots/hako/info.png?raw=true" alt="hakm hako-sho --info: arch, parameters, layers, heads with GQA, context" width="100%"/><br/>
  <sub><code>--info</code>: arch, params, GQA, context</sub>
</p>

<p align="center">
  <img src="https://github.com/mithraeums/mithraeums.github.io/blob/main/assets/readme-screenshots/hako/raw.png?raw=true" alt="a raw greedy completion of def fibonacci(n):" width="100%"/><br/>
  <sub><code>--raw</code>: a plain greedy completion, then the honest tok/s split</sub>
</p>

<table>
  <tr>
    <td width="33%" valign="top"><b>From scratch.</b><br/><sub>Own safetensors and GGUF → MLF2 converters, own quantizer, own Q4_K/Q6_K/Q8_0 kernels (AVX2, NEON, plain C), own byte-level BPE, own forward pass (qwen2, qwen3, qwen3.5, llama, experts), own trainer. No ggml, no llama.cpp, no torch.</sub></td>
    <td width="33%" valign="top"><b>Three deps.</b><br/><sub>libc + libm + pthread. That is the whole stack. <code>make</code> builds <code>./hakm</code> on Linux / macOS / FreeBSD / Windows (MinGW).</sub></td>
    <td width="33%" valign="top"><b>Resident + fast.</b><br/><sub><code>--serve</code> keeps the model warm and reuses the KV prefix across turns. Faster than llama.cpp on the same CPU and file, prompts and writing; the 3B writes <code>12.6 tok/s</code> on a 4-core i3.</sub></td>
  </tr>
</table>

<p align="center"><sub><b>—— I ——</b></sub></p>

## Overview

This repo is **the engine**. It runs the [hako models](https://huggingface.co/mithraeum)
end to end. [hako-code](https://github.com/mithraeums/hako-code) (the agent) runs
it as a `hakm` subprocess (a long-lived `--serve` process that keeps the model
resident and reuses the KV cache), and [hako-edit](https://github.com/mithraeums/hako-edit)
(the editor) reaches it through the agent. You can also run it directly.

- **No ggml, no llama.cpp, no torch, no ollama.** The loader, the k-quant +
  int8 kernels, the BPE tokenizer, and the forward pass (qwen2, qwen3, qwen3.5, llama) are all
  hand-written C11. libc + libm + pthread is the entire runtime.
- **Own container format: MLF2.** `tools/hf2mlf.py` turns a Hugging Face folder
  (safetensors) into a native MLF2 file once, and `tools/gguf2mlf.py` does the same
  for a GGUF (both pure stdlib): tensors at the type they hold, tokenizer embedded,
  arch params in a fixed 128-byte header. `hakm quantize` makes it small. The
  runtime mmaps it; RSS is just activations + KV cache.
- **Runs the real weights.** Qwen2.5-Coder **3B** (`hako-sho`) and **7B**
  (`hako-koi`), the Qwen3 models and Qwen3.5 (its Gated DeltaNet layers)
  generate end to end: greedy + sampling, ChatML, multi-turn, tool-call dialect. Dequantization is **bit-exact** vs an
  independent Python reimpl.
- **CPU first, measured.** The goal is owning the stack on the hardware people
  already have. On a 4-core i3-8100 it reads prompts and writes faster than
  llama.cpp on the same file. arm64 runs the same kernels in NEON and gives x86's
  bits. A GPU path (OpenCL, `make GPU=1`) is opt-in.

<p align="center"><sub><b>—— II ——</b></sub></p>

## Build & Run

```sh
curl -fsSL https://mithraeums.github.io/hakm.sh | sh    # release binary, or a source build where there is none (iSh)
irm https://raw.githubusercontent.com/mithraeums/hako/main/install.ps1 | iex   # Windows, in PowerShell

git clone https://github.com/mithraeums/hako && cd hako
make                            # builds ./hakm: libc + libm + pthread, no deps
make test                       # the ASan gates (no weights needed)
```

> Deps: libc + libm + pthread. No third-party libraries. Built `-march=native` by
> default; pass `ARCH=""` for a portable generic build, or `ARCH="-arch arm64 -arch x86_64"`
> for a macOS universal binary. `make GPU=1` adds the OpenCL path, loaded at run time;
> without a GPU it runs on the CPU.

### Get a model

Weights are **never** stored here; pull them from HuggingFace
([huggingface.co/mithraeum](https://huggingface.co/mithraeum)) or convert your own:

```sh
hakm pull hako-sho      # resumable, checked, installed to ~/.hako/models/
hakm list               # what is installed
# (inside the agent: :pull hako-sho does the same)

# or convert one yourself, once, from a GGUF, or from a Hugging Face folder:
python3 tools/gguf2mlf.py model.gguf ~/.hako/models/hako-sho/hako-sho.mlf2
python3 tools/hf2mlf.py ./Qwen3-0.6B qwen3-0.6b-bf16.mlf2

# then make it small, and check what that cost:
hakm quantize qwen3-0.6b-bf16.mlf2 qwen3-0.6b.mlf2 q4_k
hakm qwen3-0.6b.mlf2 --ppl wiki.test.raw

# or train one of your own, tokenizer included (make train):
hakm-train --data wiki.train.raw --val wiki.valid.raw --out tiny.mlf2 --steps 1500 --lr 2e-3
hakm tiny.mlf2 --raw "The history of the city"

# it runs at the lowest priority and prints the memory it will hold. overnight,
# out of the way (caffeinate keeps a mac awake; --at holds even the memory until then):
caffeinate -i hakm-train --data wiki.train.raw --out tiny.mlf2 --at 01:00 --threads 4
```

| model | tier | base | license |
|---|---|---|---|
| [`hako-sho`](https://huggingface.co/mithraeum/hako-sho) | mini · 3B | Qwen2.5-Coder-3B-Instruct | ⚠️ Qwen-research (non-commercial) |
| [`hako-koi`](https://huggingface.co/mithraeum/hako-koi) | mid · 7B | Qwen2.5-Coder-7B-Instruct | Apache-2.0 |

### Run

```sh
M=hako-sho                                            # an id, org/id, or a .mlf2 path

./hakm "$M" --info                                   # arch banner, then exit
./hakm "$M" --raw -t 0 "def fibonacci(n):"           # raw greedy completion
./hakm "$M" --sys "You are hako." "ring buffers in C" # one ChatML turn
./hakm "$M" --sys "You are hako."                    # interactive multi-turn REPL
./hakm --version
```

Flags: `-n` new-tokens · `-t` temp (0 = greedy) · `-p` top_p · `-k` top_k ·
`--rep F` repetition penalty (1 = off) · `--rep-window N` (default 64) ·
`-s` seed · `--sys TEXT` · `--ctx N` · `--raw` · `--info` · `--chat-stdin` · `--serve` ·
`--no-kv-cache`. `hakm --help` lists them, plus the environment knobs.

<p align="center"><sub><b>—— III ——</b></sub></p>

## How it works

1. **Offline conversion**: `tools/hf2mlf.py` reads a Hugging Face folder
   (safetensors) and `tools/gguf2mlf.py` a GGUF, and each emits an **MLF2** file:
   the native container. Tensors keep the type they hold (bf16 runs as is, quant
   blocks keep the k-quant layout), tokenizer (vocab + merges) embedded, arch
   params and feature flags in a fixed 128-byte header. Pure stdlib, no torch /
   llama.cpp dependency. `hakm quantize` takes it to q4_k, q6_k or q8_0.

2. **Runtime** (C11, libc + libm + pthread):
   - `loader.c`: mmap the MLF2, resolve tensors by name. RSS = activations + KV.
   - `quant.c`: Q4_K / Q6_K / Q8_0 dequant + **int8 dots** (quantize the
     activation to int8 once, dot straight against the weights; weights stay
     exact). Batches pack eight rows so each register lane is one row, made once a
     matmul from the mapped file, never a second copy of the model: AVX2-FMA, and
     arm64's sdot with AVX2's bits. One-row dots in AVX2-FMA, NEON (with and
     without sdot) and plain C, the NEON ones giving plain C's bits.
   - `nn.c`: rmsnorm, softmax and SwiGLU on a vector exp, **NeoX rope**, matmul,
     and a generic `hakm_parallel` worker pool that spins briefly before it sleeps.
     A matmul's threads take 64-row chunks off a counter, so a slowed thread holds
     nobody up and the bits do not depend on the thread count.
   - `model.c`: one forward pass for every file (features come from the file, not
     the arch name): **GQA**, q/k norm, QKV bias, routed experts, an f16 KV cache
     kept head by head, lm_head (tied on 3B, `output.weight` on 7B+), and
     Qwen3.5's **Gated DeltaNet** layers (a fixed-size state, kept at checkpoints
     since it cannot step back), gated attention and rope on part of the head. Attention
     reads each key and value once for every query head that shares it, written
     once over eight-float vectors (one AVX2 register, two NEON), and a prompt
     read in one batch gives the logits of one read token by token, to the bit.
   - `bpe.c`: Qwen2 byte-level BPE (GPT2 byte map + rank-greedy merges).
   - `cli/main.c`: the `hakm` CLI: one-shot, `--raw`, chat REPL, `--chat-stdin`,
     and `--serve`.
   - `hakm_api.c`: the session and the resident serve loop, the one `--serve`
     runs and `libhakm.a` carries.

3. **Serve loop**: `--serve` is a resident framed-request loop. Each request's
   rendered conversation is prefix-matched against the KV-cached tokens; rollback
   is just `pos = p`; only the unseen tail prefills. This is how the agent gets
   warm turns in seconds instead of re-prefilling the whole system prompt every
   turn. Optional per-request temperature (greedy on tool turns) and token cap.
   SIGUSR1 stops the turn in flight and keeps the process and its cache, and a
   reply that loops is cut back to its first copy. The loop is a library call
   too (`hakm_serve` in `src/hakm_api.h`, on any two streams): where nothing may
   spawn hakm, as on iOS, an app links `libhakm.a` (`make ios` for an iPhone)
   and serves the same wire, the same replies, in its own process. An app the
   system may close between turns calls `hakm_session_save` first, and the
   next launch picks the conversation up from disk instead of reading it again.
   A Qwen3.5 model's GDN state cannot be cut back as a KV cache can, so it
   goes back to states kept where the system message and the messages end,
   in memory and on disk alike.
   `hakm --version` names the wire (`wire 1`, `HAKM_WIRE` in `src/hakm_api.h`),
   bumped only for a change an older hako would misread.

<p align="center"><sub><b>—— IV ——</b></sub></p>

## Validated

Runs the real **Qwen2.5-Coder 3B and 7B**, **Qwen3** and **Qwen3.5** weights end to end
(greedy + sampling, ChatML, multi-turn REPL, `--serve`):

- **3B** (`hako-sho`): qwen2 · 36 layers · d_model 2048 · 16/2 heads (GQA) · ffn
  11008 · vocab 151936 · tied embeddings.
- **7B** (`hako-koi`): qwen2 · 28 layers · d_model 3584 · 28/4 heads (GQA) · ffn
  18944 · vocab 152064 · **untied** (`output.weight`).
- **Qwen3.5 0.8B**: qwen35 · 24 layers (18 Gated DeltaNet, 6 attention) · d_model
  1024 · 8/2 heads of 256, rope on 64 · vocab 248320 · tied. Logits 3.5e-05 of the
  largest from a numpy pass in doubles; a tool round trip reads the tokens
  Hugging Face's tokenizer gives.

Quant correctness gate: dequantization **bit-exact** vs `tests/q_ref.py` (Q4_K +
Q6_K, maxdiff 0.0); the one-row dots held to the dequantized rows in double (worst 8e-8, relative), and
Qwen3 0.6B q4_k_m's perplexity 0.04% from a pass in doubles. Batch attention gives
decode's bits under the release flags. ASan + UBSan clean on chat + serve paths.

```sh
make test                          # attention batch vs decode to the bit, a reference forward pass, the trainer's gradients, quantizer, KV cache, damaged model files (ASan)
make arm-check                     # the NEON code run here through a C model of each intrinsic: plain C's bits, x86's bits
make test_quant                    # build/test_quant: dequant a real tensor for tests/q_ref.py
make test_kdot                     # build/test_kdot: fused Q4_K dot vs scalar, on real weights
```

<p align="center"><sub><b>—— V ——</b></sub></p>

## Speed

CPU-only, warm, on a 4-core **i3-8100**, against llama.cpp on the same file and
machine:

| model | read 512 | read 2,048 | write | write, 2,048 deep |
|---|---|---|---|---|
| Qwen3 0.6B q8_0 | **236** tok/s (llama.cpp 213) | **198** (174) | **36 to 37** (36) | **28** (14.1) |
| Qwen3 0.6B q4_k_m | **502** (369) | **345** (264) | **58** (56) | |
| `hako-sho` 3B | | 2,048 tokens in **27 s** | **12.6** | **11.5** |

- **Prompts**: q4_k, q6_k and q8_0 batches pack eight rows to a register, one
  pass over the weights takes as many activations as fit a core's L2, and q, k, v
  (and gate, up, SwiGLU) go in one pass over the threads.
- **Writing**: deep in a context both models run near what the memory can feed
  for the weights and the KV cache. Attention reads each key and value once for
  every head that shares it, from a cache kept head by head.
- **Warm agent turns ~3 to 5 s** (were 5+ minutes): `--serve` keeps the model
  resident and reuses the KV prefix, so only the new tail prefills.
- **7B (`hako-koi`) runs on an 8 GB machine**: ~4 tok/s writing, RSS ~4.4 GB.
- **On an iPhone 12 Pro Max** (A14, linked into the app): `hako-sho` writes 12
  to 12.8 tok/s on all six cores (9 to 9.6 on the two fast ones) and reads a
  prompt at 45 tok/s on six (22 to 30 on two), in about 140 MB of app memory,
  since the weights are mapped from the file, not copied. When the phone has
  taken them back, they come in from storage in about 1.6 s.

Honest framing: the `tok/s` print **splits prefill from decode** rather than
blending them, and every number above is warm, same file, same machine.

<p align="center"><sub><b>—— VI ——</b></sub></p>

## Change Log

### Latest: engine v0.0.19 (and v0.0.18 back to v0.0.10)

- **hakm.exe is back**: v0.0.18's Windows build stopped in a test and its
  release has no Windows hakm, so `install.ps1` had nothing to fetch.
  v0.0.19 is v0.0.18 with that test fixed, and the Windows hakm again.
- **Qwen models read text as they learned it**: Qwen2.5, Qwen3 and Qwen3.5
  cut text by their own rule, as Hugging Face does (a newline, four spaces
  and `return x` are four tokens, not six), compose an accent typed as a
  separate mark into its letter first, as Hugging Face does, and lose
  nothing past 2048 bytes. On 416 texts the ids are Hugging Face's; a
  decomposed question goes in as 53 tokens, not 160, and gets the answer
  its composed twin gets; hako-sho gets 27 of 43 right on hako's bench,
  from 24.
- **Prompts go in about 1.5 times as fast**: 64 tokens a chunk instead of 16,
  and the vocab matmul only on the chunk that ends a prompt. On a 4-core iMac
  2,400 tokens take 30 s instead of 48 on hako-sho and 44 s instead of 66 on
  Qwen3-4B, and the same replies come out.
- **Qwen3.5 starts warm**: its system message comes back from disk, GDN state
  and all, so a new hakm skips reading it again (5,328 tokens on the 0.8B:
  29 s to read on a 4-core iMac, 0.06 s from disk), and so does an app that
  saved its conversation before the OS closed it.
- **Qwen3.5 runs**: its Gated DeltaNet layers and gated attention, converted from
  Hugging Face by `tools/hf2mlf.py` and held to a pass in doubles on the real
  0.8B. Tool calls come back in its XML form, it thinks when asked, and
  `hakm MODEL --info` tells hako which prompt it takes.
- **Checked for a clean Windows**: the release fails any `hakm.exe` that imports
  a DLL a stock Windows lacks, and smoke-tests it on a stock PATH, where a
  runner's own copies can't hide a missing one.
- **The Mac build is made by zig**: the universal hakm is cross-built on Linux,
  for macOS 11 on Apple silicon and 10.15 on Intel, chosen on purpose, so the
  release no longer waits on a Mac runner.
- **The wire says its version**: `hakm --version` names the serve wire
  (`hakm v0.0.13 wire 1`), so hako can say an engine and an agent no longer
  match, where before it saw only "no local engine answered". The engine and
  the agent ship apart, each on its own releases.
- **The serve loop as a library**: `hakm_serve` speaks `--serve`'s wire on any
  two streams, so an app that cannot start hakm (iOS) links the engine and
  serves the same replies, with the same cache reuse, stop and loop guard.
  `make ios` builds it for an iPhone, and `hakm_session_save` keeps the
  conversation on disk when the phone closes the app.
- **A phone reads prompts three to four times as fast**: arm64 has x86's
  eight-row batch kernels, to the bit, and the threads take work off a counter,
  so an iPhone's efficiency cores add to a turn instead of holding it up.
- **A stop keeps the engine warm**: `--serve` ends a turn on SIGUSR1 and keeps
  the process and its cache, so a stopped turn no longer costs a re-read of the
  whole chat.
- **Loop guard**: a reply that keeps repeating itself ends there, cut back to its
  first copy.
- **Runs on iSh**: a 32-bit build no longer uses an x87 instruction iSh's
  emulator lacks.
- **Windows**: `hakm.exe`, one static exe from MinGW, AVX2 and baseline builds,
  and a PowerShell installer that puts it where hako looks. The same C as every
  other build; the few calls Windows spells differently live in `src/plat.h`.
  hako-code runs it as its engine on Windows too.

- **Faster than llama.cpp on the CPU**, short prompts and long: Qwen3 0.6B q8_0
  reads 2,048 tokens at 198 tok/s (llama.cpp 174; this engine was 35) and writes
  28 tok/s deep in that context (14.1). `hako-sho` reads 2,048 tokens in 27 s
  (was 160 s) and writes 12.6 tok/s (was 10.4).
- **Attention reads each key and value once** for every head that shares it,
  prompts and written tokens alike, and a batch still gives decode's logits to
  the bit.
- **q4_k and q6_k nearer exact arithmetic**: each 32-weight block summed on its
  own; Qwen3 0.6B q4_k_m's perplexity is 0.04% from a pass in doubles (was 0.3%).
- **arm64 runs the fast paths**: grouped attention, NEON half converts, the vector
  exp and NEON q6_k (was plain C), all giving x86's bits. `make arm-check` runs
  the NEON code on an x86 machine through a C model of each intrinsic.
- From v0.0.7 and v0.0.8: **routed experts** in the engine, trainer and
  quantizer; **the GPU, opt-in** (`make GPU=1`, OpenCL, for inference and
  training); **`iloss`**, a trainer model's loss in integers, the same to the bit
  on every machine.

Earlier versions, and the full detail: [CHANGELOG.md](CHANGELOG.md).

<p align="center"><sub><b>—— VII ——</b></sub></p>

## Known gaps

- **A llama-arch model's text is cut at spaces alone** (merges, symbols and special tokens are
  correct), so runs of spaces (indentation), digits and punctuation can split differently from
  its reference. Qwen2.5, Qwen3 and Qwen3.5 text is cut and composed as Hugging Face does it.
- **A tag in text** (`<tool_call>`, `<think>`) comes out as its id on Qwen3.5, as the reference
  gives it, and as pieces on Qwen2.5 and Qwen3.

<p align="center"><sub><b>—— VIII ——</b></sub></p>

## Source layout

```
src/loader.c       mmap MLF2, resolve tensors, refuse damaged files
src/quant.c        Q4_K / Q6_K / Q8_0 dequant + int8 fast dot (bit-exact)
src/quantize.c     float → f16 / bf16 / Q8_0 / Q4_K / Q6_K, and `hakm quantize`
src/nn.c           rmsnorm, softmax, SiLU, rope, matmul, vector exp, worker pool
src/model.c        the forward pass (qwen2 / qwen3 / qwen3.5 / llama / hako, experts): GQA, KV cache, GDN, batched prefill, grouped attn
src/gpu.c          the opt-in OpenCL matmuls and training kernels (make GPU=1)
src/bpe.c          byte-level BPE (encode + decode)
src/sample.c       temp / top-k / top-p / greedy, repetition penalty
src/kvcache.c      the system-prompt KV prefix on disk (a GDN model's state with it), with eviction
src/models.c       hakm list / pull / rm: the model store
src/train.c        the trainer: backward pass, AdamW, BPE training, MLF2 out
src/iloss.c        a trainer model's loss in integers, the same to the bit on every machine
src/plat.h         the few calls POSIX and Windows spell differently (mmap, mkdir, rename, cores)
src/hakm_api.c     the session and the serve loop (--serve, hakm_serve, hakm_chat); libhakm.a
cli/main.c         the hakm CLI: one-shot / raw / REPL / --chat-stdin / --serve
cli/train.c        hakm-train, the training loop (make train)
include/mlf2.h     the native container format
tools/gguf2mlf.py  offline GGUF → MLF2 converter (pure stdlib)
tools/hf2mlf.py    offline safetensors → MLF2 converter (pure stdlib)
tests/             make test (ASan), make arm-check (tests/neon), the real-weights checks and q_ref.py
install.sh         the installer behind mithraeums.github.io/hakm.sh
install.ps1        the Windows installer (PowerShell)
```

## Contributing
If you share the belief that simplicity empowers creativity, feel free to contribute.

### Contribution is welcome in the form of:
- Forking this repo
- Submitting a Pull Request
- Bug reports and feature requests

Please ensure your code follows the existing style: C11, tabs, `snake_case`,
ASan + UBSan clean, quant changes proven bit-exact against `tests/q_ref.py`.

## License

- **Engine code: GPL-3.0** (`LICENSE`). From-scratch C; no ggml/llama.cpp/torch.
- **Model weights keep their required upstream licenses** (on HuggingFace, not
  here): `hako-koi` (7B) Apache-2.0; `hako-sho` (3B) **Qwen RESEARCH,
  non-commercial only** (the 3B base is research-licensed). See each model repo's
  `LICENSE` / `NOTICE`.

<p align="center"><sub><a href="LICENSE">— SEE LICENSE —</a> &nbsp;·&nbsp; GPL-3.0</sub></p>

<p align="center"><sub><em>— deus sol invictus mithras —</em></sub></p>

