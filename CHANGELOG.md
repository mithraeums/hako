# Changelog

All notable changes to the hako engine (`hakm`).

## [v0.0.19] - 2026-12-26

### fixed
- **hakm.exe is back**: v0.0.18's Windows build stopped in `make test`, so its release has no Windows hakm and `install.ps1` found nothing to fetch. `test_serve`'s new part runs hakm through `system()`, which on Windows is cmd.exe, and cmd drops the first and the last quote of a line that holds more than two. there the line now goes in a pair of its own and the program's path takes backslashes, and a reply that does not come says what hakm said. what hakm runs is v0.0.18's, but for its version

## [v0.0.18] - 2026-12-25

### fixed
- **Qwen models read text the way they learned it**: hakm cut text into pieces at spaces alone, so a run of spaces came in one space a piece (a newline, four spaces and `return x`: four tokens on Hugging Face, six in hakm) and a word ran into the punctuation around it. Qwen2.5, Qwen3 and Qwen3.5 now cut text by their own rule, the regex in their tokenizer.json written out in C over the Unicode classes Hugging Face's tokenizers splits by (`src/unicat.h`, from `tools/unicat.py`: Unicode 14.0, the same as tokenizers 0.21 on every code point). on 416 texts (code, prose, ten scripts, emoji, numbers, contractions, white space of every kind, hako's tool prompt, 400 random strings) hakm's ids equal Hugging Face's for hako-sho's, Qwen3's and Qwen3.5's tokenizers, but where Qwen2.5 and Qwen3 meet one of their tags in text: those stay pieces, as before, since hako-sho given them as ids wrote its tool calls in a form hako does not run (10 of 43 on the bench). hako's bench with hako-sho: 27 of 43 right and 40 well formed, from 24 and 39, none of the 24 lost. asked to read a Python file, hako-sho wrote it back with its indentation broken on v0.0.17, and byte for byte the same now
- **an accent typed as a separate mark reads as the letter the model learned**: Hugging Face composes a Qwen model's text before cutting it (NFC: "e" and a combining acute, as macOS file names carry them, become "é"; Korean typed as separate letters becomes syllables), and hakm read it as typed: a question in French, Korean and Vietnamese, decomposed, went in as 160 tokens instead of 53 and Qwen3.5 answered two of its three lines with nonsense. hakm now composes it the same way, on the same Unicode 9.0 tables as Hugging Face's normalizer (probed: the 98 marks added since are no marks there), from 13 KB of tables in `src/unicat.h`: on 3.4 million texts (every code point alone and between marks, every Hangul pair, every composition, 180,000 random mixes) hakm's text equals Hugging Face's, and the 416 texts above now match as typed. text already composed, nearly all of it, comes out the same ids as before; tokenizing a megabyte of composed Chinese or Vietnamese takes 5% to 14% longer, a thirtieth of a second
- **no text is lost past 2048 bytes**: a piece longer than that kept its first 2048 bytes and dropped the rest, so a minified JSON line of 6.5 KB from a tool reached the model as its first third. a long piece now goes in 2048-byte parts, every byte of it
- **a prompt over the context is an error that says so**: hakm run by itself dropped a chat prompt that did not fit, and the model answered an empty turn with exit 0 (found using it by hand); `--raw` said only "encode failed", and `--chat-stdin` answered the turns that fit. each now says how many tokens the prompt takes and the context it is over (2048 unless `--ctx` says more), writes no reply and exits 1. hako runs `hakm --serve`, which already answered E. `test_serve` runs make test's own hakm each way on a 560-byte prompt and a context of 64, and fails on the code before it
- **Spelaeum's page keeps its memory in Safari**: a matmul thread waiting for work looks at the clock every 64 steps of its spin, and in a wasm build each look is a call out to the host, which in WebKit leaves garbage the thread keeps until it ends: Spelaeum's tab on four threads went from 0.64 GB to 3.1 over a job on its first chain's model. a wasm build now looks every 32768th step, some 80 µs apart on a 4-core iMac, and the same job holds 0.64 GB from start to end in WebKit (Playwright's, Safari 18.4's engine) and runs as fast in V8 (2.7 s a step, 2.65 before). a wait that never looked made V8 half again as slow on the page, so the clock stays. native builds are unchanged, and Spelaeum's deltas are the same byte for byte
- a tokenizer with no merges (hakm-train writes one from a text with no repeated pair) made the encoder divide by zero
- a model hakm-train made keeps the trainer's cut on both sides, byte for byte: its own models and the Spelaeum chain were made with it
- `test_tok`: both Qwen rules against Hugging Face's cuts of 31 texts, Hugging Face's NFC of 16 texts (accents, Hangul, the signs and ideographs that become others, marks in class order, forty stacked marks, a mark newer than 9.0, text that grows threefold), a tag found before NFC, every byte back from a 5000-byte run and from broken UTF-8, the trainer's cut kept, each model's tags. it fails on the code before it

## [v0.0.17] - 2026-12-22

### changed
- **prompts go in about 1.5 times as fast**: a prefill runs 64 tokens a chunk instead of 16, and only the chunk that ends it runs the vocab matmul. on a 4-core iMac a 2,400-token prompt takes 30 s instead of 48 on hako-sho (3B) and 44 s instead of 66 on Qwen3-4B, and Qwen3.5-0.8B's 5,328-token system message 18.6 s instead of 28.6. the replies came out the same, byte for byte, in every run
- every chunk ran the vocab matmul on its last row, and only the last chunk's logits were read: on Qwen3.5-0.8B, whose 248,320-word vocabulary is a large share of a small model, that was a tenth of the prefill. `hakm_prefill_batch` runs a chunk without it
- `HAKM_BATCH` defaults to 64: since the packed kernels, eight weight rows packed once serve four times the rows. 128 gains 4% more, and a stop waits for the chunk under way
- `test_serve` pins one vocab matmul a prefill, one the context cuts short too, and the logits a single batch gives, bit for bit. the counts fail on the code before it
- a release's page on GitHub says what is in it, from its section here: it had only a link to the diff

## [v0.0.16] - 2026-12-22

### added
- **Qwen3.5 starts warm**: the disk cache now keeps a GDN model's state beside its attention rows, so a new hakm reads its system message from disk as a Qwen3 or Qwen2.5 model does, instead of again. on the real Qwen3.5-0.8B (q4_k) a 5,328-token system message takes 29 s to read on a 4-core iMac and comes back from disk in 0.06 s, and a 60-token greedy reply after it comes out the same as a cold one. v0.0.15 kept no file for a hybrid at all
- a GDN state cannot be cut back to a shorter prefix as rows can, so a file keeps states at the positions it can come back to, each with the checkpoint slot it goes back in: the system message's file the state where it ends, and the conversation file (`hakm_session_save`, for an app the OS ends between turns) every kept checkpoint and the live state. a load puts the checkpoints back and lands on the latest state at or before what the request shares, as a turn in the process that wrote it would have. a request that parts before every kept state is a miss, and so is a file cut short anywhere in its states, with nothing kept from the part that did read
- a model without GDN layers writes and reads the same file as before, byte for byte, so its caches stay good across the update; the header's reserved field now says how many floats a state has, and was always 0
- `test_kvc` (a synthetic hybrid: the files, the slots, a request parting at each kept state and before them all, a cut file) and `test_serve` (a new session restores the system message and the conversation on the tiny hybrid, and gives a cold session's reply and last logits to the bit). each fails on the code before it

## [v0.0.15] - 2026-12-21

### added
- **Qwen3.5 runs**, its text model, the small dense sizes (0.8B to 9B): Gated DeltaNet layers in three of every four (a fixed-size state each token decays and corrects, after a short causal conv), attention with a sigmoid gate on its output, q/k norm and rope on a quarter of each head, and the zero-centered norms. held to a numpy pass in doubles written from transformers' `modeling_qwen3_5.py`: on the real Qwen3.5-0.8B at bf16 the logits are 3.5e-05 of the largest from it, a prompt read at once and token by token alike. q8_0 keeps the same top five, and q4_k's perplexity is 5% over bf16's (11.10 against 10.55; q8_0 10.58)
- `tools/hf2mlf.py` converts `qwen3_5` and `qwen3_5_text` folders: the text model only (the vision tower and the MTP head are left out), the (1 + w) norms folded, q_proj split into the query and the gate, `A_log` as its negative exponent, the conv kept f32. the eos is the chat's `<|im_end|>` from tokenizer_config.json, not the config's `<|endoftext|>`
- the header carries the chat template's tool dialect, and `hakm MODEL --info` prints it on stdout, alone: `arch=qwen35 tools=qwen-xml` (qwen-json for Qwen's JSON calls, unset for a template with none). hako picks its Qwen3.5 prompt by it; an older hakm prints nothing there, which hako reads as the Qwen3 prompt. `hakm_session_tools()` gives the same to an app that links the engine
- `hakm quantize` keeps a GDN layer's conv at f32, and its beta and alpha rows at q8_0 under q4_k and q6_k: they are small, and every token goes through them
- a GDN state cannot step back as a cache can, so a turn goes back to a kept state and reads on from there: one where the system message ends (another chat) and one where the messages end (the next turn, or the same request again). a warm turn gives a cold session's reply and last logits to the bit. the disk cache holds no GDN state, so a hybrid model takes nothing from it
- with think on, a Qwen3.5 prompt opens `<think>` as its template does: left to itself the model closes the block at once and never reasons. the reply then starts with `<think>` and a newline, as a Qwen3 reply that opens its own does, so hako reads both the same way
- a Qwen3.5 model's tags in text are their ids, as Hugging Face finds them: `<tool_call>`, `<tool_response>`, `<think>` and their ends, never `<|im_start|>` or `<|im_end|>` (text cannot forge a turn). its tool prompt names `<tool_call>` in the system message, and as plain pieces the 0.8B answered without calling the tool. now a tool round trip reads the same 357 tokens Hugging Face's tokenizer gives, and the call comes back in Qwen3.5's XML form, the reply ending at `</tool_call>`. other models keep their pieces until a bench says the change helps them
- `make qwen35-check`: a tiny Qwen3.5 laid out as Hugging Face ships one, converted and run against the numpy pass (1e-6), the tools byte from three templates, and the `--info` line. the engine's gates run it; `make test` does not, since it builds `./hakm`, which the release's next `make` would ship as it is
- `test_gdn` (28 checks against a pass in doubles, at 1 and 3 threads), and hybrid blocks in `test_serve` (the kept states, warm against cold to the bit, think on, the tags) and `test_quantize`. each fails on the code before it

## [v0.0.14] - 2026-12-20

### added
- the release checks what each hakm.exe imports (`tools/win-dlls.sh`, taken from hako-code): only DLLs a stock Windows has. hako.exe and hake.exe imported MinGW's libwinpthread-1.dll until 12-10 and never started on a clean Windows, while their CI passed, since the runner's PATH has Git for Windows' copy. hakm.exe was always static (the Makefile links it so); this keeps it so. `sh tools/win-dlls.sh check` cross-builds it with MinGW from a copy of the tree for the gates, and fails a build without `-static`

### changed
- the Windows smoke runs hakm.exe on the PATH a stock Windows has, not the runner's

## [v0.0.13] - 2026-12-10

### fixed
- the trainer's files build for WebAssembly again, as Spelaeum's page builds them (wasm32-wasip1, wasi-sdk). since v0.0.10 `src/plat.h` included `<sys/resource.h>` for `hakm-train --nice`, and v0.0.12 added the cpu seconds from `getrusage`: WASI's header stops the build without an emulation, and WASI has no `setpriority` at all, so three of the six files failed in v0.0.10 and v0.0.11. under WASI `plat_usage` and `plat_nice` now return -1 (`plat_usage` already did on Windows). every other system builds the same code as before

### changed
- the macOS universal hakm (arm64, x86_64, x86_64h) is built by zig on Linux: `tools/macos-zig.sh` cross-builds the three slices and `tools/macfat.py` joins them as `lipo -create` would. the first build of this tag waited on a GitHub Mac runner twice and none came, so its release never published; the tag was cut again on the fix, with the engine's files unchanged. zig needs no Mac, and its linker signs the arm64 slice ad hoc, as Apple silicon requires
- the oldest macOS is chosen: 11 on Apple silicon (its first), 10.15 on Intel. Apple's toolchain stamped the binary with the runner's own macOS (26 for v0.0.12); macOS ran it anyway, but a newer symbol would have been taken for granted
- the unit gates still run on a Mac when GitHub has one free, and the release no longer waits for them

### added
- `sh tools/macos-zig.sh check` in the gates: the same build on a Mac, three slices `lipo` reads, the arm64 one signed, both Intel ones run, none asking for a newer macOS than chosen. the build gave the native build's greedy reply on hako-koi
- `hakm --version` names the serve wire: `hakm v0.0.13 wire 1 (build ...)`. hako reads it to say plainly that an engine and an agent no longer match, where an engine whose wire changed showed only as "no local engine answered"; the engine and the agent ship apart now, each taking the other's releases. `HAKM_WIRE` in `src/hakm_api.h` is the number, bumped only for a change an older hako would misread (a field an older hakm ignores keeps it, as the temperature and the stream flag did). no frame changed: a hako that never asks works as before, and a new frame first on `--serve` would have broken it (it takes the first frame as the reply). `make wire-check`, in `make test`, holds the line to the header and fails on v0.0.12
- `make wasi-check` builds those six files for wasm32-wasip1 with Spelaeum's flags, warnings as errors, and the engine's gates run it (skipped without wasi-sdk). it fails on v0.0.12

## [v0.0.12] - 2026-12-06

### added
- **the serve loop is a library call.** `hakm_serve(session, in, out, params)` in `src/hakm_api.h` speaks `--serve`'s wire on any two streams, and `hakm_session_stop` is its stop, safe from another thread or a signal handler. iOS lets no app start another program, so an app there links `libhakm.a` and gives the agent the same engine over its own transport, with the same frames. `hakm --serve` is now that call on stdin and stdout, SIGUSR1 calling the stop: on x86 it writes the same bytes as v0.0.11 to the same requests, disk cache and errors included
- `hakm_chat` runs the same turn: it keeps the cache between calls and prefills only what is new, stops, cuts loops, ends at a closed tool call, and gives a qwen3 model the empty `<think>` block as the CLI does (`think = 1` in `hakm_params` lets it reason). it reset the cache on every call before
- `hakm_session_save(session)` keeps the whole conversation on disk, the KV cache and its tokens, one `.live.kvc` file per model beside the system-message cache. the first turn of a later session restores as much of it as its request starts with, so an iOS app the system closes in the background comes back without reading the conversation again (on the phone, one line after a relaunch took 88 s). it waits for a turn in flight, and a stop ends that sooner. a file that is cut short or whose tokens no longer match their hash is a miss. desktop `--serve` never writes it
- arm64 with the int8 dot (iPhone 11 on, Apple M1 on) reads prompts with the batch kernels x86 had: eight weight rows unpacked once and dotted with up to four tokens at a time by `sdot`, for q4_k and q6_k, where each token unpacked every weight block again and a prompt cost nearly a written token's work per token (on an iPhone 12 Pro Max, 0.14 s a token against 0.23 to write one; an i3 with the same two threads read at 0.05). there it reads 22 to 30 tok/s now on the same two threads, three to four times as fast. the pack bytes and the results are AVX2's to the bit, which `make arm-check` now checks
- `hakm_session_warm(session)` reads the weights back into memory. they are mapped from the file, and a phone takes back pages it thinks idle while the user reads or types, so the next turn waited on storage first. an app calls it when that wait can hide behind the user: after open, coming to the front, when the input gets focus. it takes no lock and changes nothing, so any thread may call it during a turn
- the `[serve:]` line ends with the turn's cpu seconds (prefill, then reply, every thread counted) and its page-ins, the faults that read storage: busy cores and pages coming back from disk now show apart (no page-ins on Windows, where the line goes without them)
- `make ios` builds `libhakm-ios.a` for an iPhone (`IOS_CPU=apple-a13` adds the int8 dot of an iPhone 11 or later), and `make ios-check` compiles the library for iOS with and without it, warnings as errors. `hakm pull` says it cannot run curl there, where iOS does not even declare `system()`
- `test_threads`: the same matmuls at 1, 2, 3, 4 and 6 threads give the same bits, q4_k and q6_k, one token and a batch, three tensors in one pass and SwiGLU, rows no multiple of 8. before, each count gave other bits
- `test_serve`: a model the trainer writes, served on two files and through `hakm_chat`. a warm cache gives a cold one's reply and its last logits to the bit, the disk prefix comes back in a new session, a stop ends a reply and is dropped between turns, a request over the context answers `E` and the stream stays in step, a saved conversation comes back whole or as far as a new one shares it with the cold logits, and a damaged file is a miss. `hakm_session_warm` runs on another thread mid-turn and changes no bit of it

### changed
- a matmul's rows go to the threads 64 at a time off a counter, not a fixed share each, and attention takes its row groups (a prompt) or units of its heads (a written token) the same way. a thread the system slows (an efficiency core, another program on its core) takes fewer, where every matmul, some 250 a token, waited for the slowest share. on a busy i3 with 4 threads, writing went from 6.4 and 7.2 tok/s to 7.8 and 8.3, and an iPhone 12 Pro Max writes 12 to 12.8 tok/s on all six cores against 9 to 9.6 on its two fast ones and reads a prompt at 45 tok/s against 30, so every cpu stays the default there too. the chunks are whole eight-row packs, so a result's bits no longer depend on the thread count (a share that was no multiple of eight rows, as with 3 or 6 threads, sent its last rows by the one-row dots). x86 at 1, 2 or 4 threads gives the same bytes as before
- the pool's threads spin 170 µs on the clock before they sleep. they spun 4096 pauses, 170 µs on the i3 where that was tuned, but a pause is about 10 cycles on x86 before Skylake and arm64's yield does nothing on most cores, so elsewhere the spin was far shorter and a thread could sleep between a token's dispatches, some 200 of them
- the weights come back from storage four spans at a time, where one thread touched them page after page and waited on each read: cold, `hako-sho`'s 1.9 GB took 0.92 s on an i3's SSD against 1.85 to 2.07, the drive's whole speed (eight threads were no faster), and on an iPhone 12 Pro Max five paired reads took 1.53 to 1.90 s against 2.20 to 3.75. `--serve` reads them so at start and `hakm_session_warm` whenever an app asks. on Apple systems the three new threads take the caller's QoS, where a new thread would run at the default one, so a warm from a background queue stays there. `test_load` checks that every page of a mapping comes in, a short last one too
- arm64 prompts round like x86's batch path now, so a reply there can differ from v0.0.11's where two logits were within the last bits
- the CLI opens its model through the session, so `--info` builds the tokenizer too, and `--debug` times the open as one step

### fixed
- a disk-cache write the process never finished (killed, or an iOS app suspended mid-save) left its `.tmp`, as big as the entry, in `cache/kv` for good, since eviction only looked at `.kvc` files. each save now sweeps the ones over 10 minutes old, even with the budget at 0

## [v0.0.11] - 2026-12-03

### added
- **a stop that keeps the engine.** `--serve` takes SIGUSR1 as "stop this turn": between prefill chunks and before each written token it ends the turn and sends the usual `R` with what it wrote so far (empty if it was still reading the prompt). the process, the model and the KV cache stay, and the next request picks up from the matching prefix, so a stop no longer costs a cold start and a whole re-read of the chat. a stop that lands after the turn ended is dropped when the next request comes. hakm unblocks SIGUSR1 as `--serve` starts, since a blocked mask survives exec: under a parent that forked it from a thread with SIGUSR1 blocked (hako 0.4.5 did) every stop would stay pending. Windows has no SIGUSR1, so there a stop still ends the process
- **a loop guard in `--serve`.** a greedy reply that starts repeating itself never stops on its own; hako-sho wrote the same four list lines for 40 seconds and more. when a reply ends in back-to-back copies of one span (three or more, 64 tokens or more), the turn ends and the reply and the cache are cut back to the first copy, so the next turn's history never shows the model its own loop. content repeats too, so short runs are left alone: three blank board rows or a short rule never count, and a span under 8 tokens has to run 256. `test_sample` pins it

### fixed
- **the windows v3 download was the v2 build.** the release job builds both levels in one folder, and on the second pass msys make found the first `hakm.exe`, took it for the target and built nothing, so v0.0.10 and the first v0.0.11 build shipped the x86-64-v2 exe in both zips, with the same sha256. install.ps1 runs the v3 exe's `--version` to choose, so every CPU passed, the installer said "this CPU has AVX2 and FMA" and installed it, and AVX2 machines ran at v2 speed. each pass now deletes the last exe before it builds, and the job fails if the two exes come out the same. v0.0.11 is tagged again on this fix
- **iSh: signal 4 at the first token.** iSh's x87 has no `fsincos`, and with `-ffast-math` gcc turned RoPE's `cosf` and `sinf` of one angle into that one instruction; v0.0.10 runs it at the start of every prompt. a 32-bit x86 build now drops only the unsafe-math part of `-ffast-math`, so gcc calls libm's `sinf` and `cosf` (`-mno-fancy-math-387` would not do: gcc ignores it when `-march=i586` promises an FPU). built in Alpine 3.14's own i386 gcc 10.3 (the user's iSh toolchain, byte for byte but the build id), every x87 instruction in the binary decodes in iSh's decoder, the tests pass and Qwen3 0.6B writes the same text

### changed
- a prefix only partly read (a stop mid-prefill) is never saved as the on-disk KV prefix

## [v0.0.10] - 2026-12-01

### added
- **Windows**: `hakm.exe` from MinGW (MSYS2), one static exe at x86-64-v2 and at v3 as on linux. the model maps through `CreateFileMapping`, the model store and the KV cache live in `%USERPROFILE%\.hako` when HOME is unset (hako sets HOME for the engine it starts), stdin and stdout are binary so `--serve` frames pass untouched, and `hakm pull` runs the curl.exe that Windows 10 and later ship. the few calls Windows spells differently live in `src/plat.h`; the rest is the same C. in a tiny11 (Windows 11) VM with only USERPROFILE set, the eight test suites pass, a greedy completion matches the Mac's to the character in both builds, `hakm pull` installs a model, and hako-code's Windows build streams an answer from Qwen3 0.6B through it
- `install.ps1`: `irm https://raw.githubusercontent.com/mithraeums/hako/main/install.ps1 | iex` puts hakm.exe in `%USERPROFILE%\.hako\bin`, where hako looks, checked against its sha256, and adds that folder to the user PATH. it tries the v3 build and falls back to the baseline one
- release builds `hakm-windows-x86_64.zip` and `hakm-windows-x86_64-v3.zip`, after `make test` on the Windows runner (without sanitizers, which MinGW lacks)

### changed
- an x86-64-v3 build checks for AVX2 and FMA as it starts and says so on a CPU without them, where it died on the first AVX2 instruction. it asks cpuid itself, since not every toolchain links `__builtin_cpu_supports`
- renames that replace a file (the KV cache, the quantizer, the trainer's checkpoints, `pull`) go through `plat_rename`: on Windows a plain rename fails when the target exists
- the tests write scratch files to the system's temp dir (`TMPDIR`, Windows' `TEMP`, else /tmp), and `test_kvc` cleans up without a shell
- `hakm-train` builds on Windows too: `--nice` sets a priority class (10 and up is idle), `--threads` and `--at` go through `plat.h`
- `--serve`'s reply lengths print as `%lu`: MinGW's gcc checks `printf` against Microsoft's formats, where `%zu` is unknown, and its `werror-check` failed on them

## [v0.0.9] - 2026-12-01

### added
- `il_nll_each`: the integer loss of each window as well as their sum, the same integers on every machine; Spelaeum's rule 3 asks whether a gain holds across the windows, not only on average
- `make arm-check` runs the NEON code on an x86 Mac, not only compiles it: `tests/neon/arm_neon.h` models each intrinsic in C from its definition. the one-row dots must give plain C's bits with and without sdot (`test_neon`), `test_attn` must pass on the arm64 path, and attention, softmax and SwiGLU must give x86's bits (`test_xarch`)

### changed
- **faster on the CPU than llama.cpp on this Mac, short prompts and long.** a 4-core i3, warm, against llama.cpp on the same file and machine. Qwen3 0.6B at q8_0 reads a 512-token prompt at 236 tok/s (llama.cpp 213; this engine was 77) and a 2,048-token one at 198 (174; was 35), and writes 36 to 37 (36; was 29.5), 28 deep in a 2,048-token context (14.1; was 14.7). at q4_k_m it reads 502 (369; was 129) and 345 at 2,048 (264), and writes 58 (56; was 56). hako-sho 3B reads a 2,048-token prompt in 27 s (was 160 s) and writes at 12.6 tok/s (was 10.4), 11.5 deep in a 2,048-token context (was 10.2)
- **q4_k and q6_k batches are nearer exact arithmetic.** each 32-weight block is summed on its own (worst 2e-5 of the dot against 3e-4 on the model's rows). against a pass in doubles over the same weights, Qwen3 0.6B q4_k_m's perplexity is 0.04% off where the old path was 0.3% off, low by luck, so it reads 0.2% higher than before and a q4_k model's text can part from the old after a few dozen tokens. q8_0 perplexity is the same within noise (31.646 against 31.648 over 6,144 tokens)
- q8_0 rows are dotted four at a time against two activations, each sum in the one-row dot's order, the four rows' scales converted and multiplied at once
- q4_k and q6_k batches pack eight rows so each register lane is one row: one maddubs gives eight rows' partial dots, eight groups add in int16, the scales come in per lane. the pack is a few KB per eight rows, made once a matmul, so the weights stay mapped from the file (llama.cpp keeps a repacked copy of the model; it has no such kernel for q6_k on x86)
- q, k and v go in one pass over the threads, gate, up and SwiGLU in another, the activations quantized once; a pass over the weight rows takes as many activations as fit a core's L2
- the KV cache is kept head by head, each head's positions one contiguous run: with every head's row side by side, each key was a 2 KB jump on the 0.6B and the jumps fell in two of L1's 64 sets. the on-disk prefix files are version 2 in the same layout; a version 1 file is a miss and is written again
- batched attention takes eight rows at a time with every query head of a kv head, so each key and value is read once for all of them: a block of 32 keys or values is widened to f32 once and read from L1, two queries share each load, eight scores reduce at once. rows are dealt round-robin (a later row costs more). every score and output element is still summed in decode's order, so a prompt read in one batch gives the logits of one read token by token, to the bit; `test_attn` holds the two to the bit over 180 shapes
- a decoded token's attention goes through the same kernel, one row with the heads that share a kv head, so each key and value is read once for all of them where every head read them again one dot and one add at a time. jobs split the heads in even shares; still the same to the bit (`test_attn`, 160 shapes, odd groups on the old path). deep in a context both models now run near what the memory can feed
- the one-row q4_k and q6_k dots, the ones every written token runs, unpack a block's scales in one vector step and keep several sums going, q6_k's scales riding the madd it already did: on the i3 a q4_k block takes 38 cycles (was 50) and a q6_k block 45 (was 69). hako-sho writes 10.0 tok/s on two threads (was 8.3) and 12.6 on four (12.3), where four already ran near what the memory can feed. the same within float rounding: `test_q8` holds both to the dequantized rows in double, and against an exact pass Qwen3 0.6B q4_k_m's per-token KL is 2.1e-3 (2.3e-3 before)
- on arm64 (Apple silicon, phones, the linux-arm64 build) prompts get the grouped attention and a written token its grouped heads, the KV cache converts halves in NEON, and softmax and SwiGLU use the vector exp: the KV code and the attention kernels are written once over eight floats (one AVX2 register, two NEON registers), op for op, so arm64 gives x86's bits. before, arm64 read a prompt one row and one head at a time with libm's exp. not timed on arm64 hardware yet
- q6_k's one-row dot runs in NEON on every arm64 core, where it was plain C (q6_k is 31% of hako-sho's bytes, the shared embedding and output among them), and q4_k's on cores without sdot too (the linux-arm64 build targets armv8-a, so it was plain C there). the same integer sums as plain C, so the same bits. not timed on arm64 hardware yet
- softmax and SwiGLU in the engine use a vector exp, within 3 ulp of libm's after the arithmetic around it; topk_gates and the trainer keep libm's
- rope works out its angles once a position, not once a head; halves convert in hardware (F16C, arm64)
- the norms, rope, the KV cache write, the residuals and quantizing activations run across the threads; the thread pool spins a few thousand pauses before it sleeps, where a condvar wake for each of a token's ~200 dispatches left the workers waiting 40% of the time

### fixed
- `make test` builds `test_attn` for the machine's own CPU, as it does `test_arch`: on x86 it ran only the plain C attention and exp, never the AVX2 kernels the release builds run
- `hakm --version` and the README badge said v0.0.6, and the README's speed was ~8 tok/s from before v0.0.5; it gives the numbers above, arm64, experts and the GPU path now
- `test_attn` builds with -ffast-math, as the release builds do, so batch attention is held to decode's bits under the flags that ship (only a clamp check needed a few ulps of room: 100 through SwiGLU is 99.9999924 there)
- the thread pool's generation counter is 8-aligned: a 32-bit x86 build (iSh) laid it on 4, where its atomic loads could tear
- `make test` failed under gcc 15, which the linux x86 release runners use: `werror-check` flagged the q6_k eight-row kernel's sums as maybe used uninitialized. the first half of every block set them, which gcc 15 could not see; they start at zero now, the same integers (hako-sho's perplexity is unchanged to the last digit). found by running the release job's `make test` in ubuntu 26.04 before tagging

## [v0.0.8] - 2026-11-20

v0.0.7 was tagged but never released: its linux builds failed `make test`. v0.0.8 is v0.0.7 plus the fix below; everything under v0.0.7 ships here.

### fixed
- **`werror-check` failed under gcc**, which the linux builds use and macOS does not: the trainer's vector helpers take and return 32-byte vectors, and gcc warns that such a call's ABI differs on a target without AVX (x86-64-v2, arm64); a tensor's name was copied from a 64-byte buffer into 48 bytes. the helpers are always inlined, so no vector crosses a call and gcc's ABI warning is silenced for that file, and the copy is bounded. clean under gcc 12 at the default target, x86-64-v2 and x86-64-v3, and under clang

## [v0.0.7] - 2026-11-19

### added
- **experts**: routed feed-forward experts in the engine, the trainer and the quantizer. `n_experts` and `n_experts_used` in the header and a MOE flag older engines refuse; dense files unchanged byte for byte. top-k routing over a layer's experts, beside an optional shared feed-forward, in decode and batch, through one routing function the engine and the trainer share. the trainer's backward for experts is checked by finite differences on every tensor; `hakm-train --experts --top-k --shared --sticky --balance` (sticky and balance losses on the router). optimizer files are version 2 for models with experts, dense ones stay version 1. the quantizer keeps routers f32
- **the GPU, opt-in** (`make GPU=1`): the matmuls through OpenCL, loaded at run time and compiled by the driver, weights resident; any error falls back to the CPU, and default builds are unchanged. `hakm-train` trains a dense model on it with weights, grads, moments and activations kept on the device: 10M weights, 16 x 256 tokens a step on a Radeon Pro 555X ran 6,514 tokens a second against 2,484 on its 4-core CPU. `HAKM_GPU_PROF=1` times every kernel. `test_gpu` holds every kernel and a training run's loss and grads to the CPU, and skips without a GPU
- **`iloss`**: a trainer model's loss in integers, the same to the bit on every machine. int8 weights (a scale a row) times int8 inputs (one power-of-two exponent per 32 values, the MXINT8 layout), int32 sums, a fixed-point norm, rope, softmax, silu and cross-entropy, experts routed by integer scores. about 3e-4 nats from the float pass on a trained model. `test_iloss` pins its integers for dense and expert models, and they hold at -O0, on SSE2 alone, on AVX2 with fused multiply-adds and in wasm32; absurd weights (1e30, inf, NaN, subnormal) score with no overflow under UBSan
- `tr_set_live`: freeze ranges of the weights for the optimizer, their moments left as they were; `tr_slurp` and `tr_encode` move into the trainer library

### fixed
- **token positions, step counts, file sizes and GPU arguments were C `long`**, which is 32 bits on wasm32, Windows and 32-bit phones: a corpus past 2^31 tokens or a stride past 2^31 wrapped there. they are 64 bits on every host now
- zeroing a GPU buffer is a kernel: Apple's `clEnqueueFillBuffer` wrote garbage on the 555X

## [v0.0.6] - 2026-11-01

v0.0.5 was tagged but never released: its arm64 builds (linux-arm64, macos-universal) failed `make test`. v0.0.6 is v0.0.5 plus the fix below; everything under v0.0.5 ships here.

### fixed
- **`test_arch` failed on every arm64 build.** the engine keeps K and V in f16 wherever the hardware converts (arm64, and x86 with F16C), and the test's plain f32 reference was held to 1e-3 against it. the x86 gate never saw it, because the test built without `$(ARCH)` and so ran an f32 cache. the reference now rounds K and V the way the engine does, and `test_arch` builds with `$(ARCH)` like `test_q8` and `test_train`, so x86 runs the f16 cache the release builds use. the old test fails 4 checks on x86 with `-march=x86-64-v3`; the new one passes 13 of 13 with either cache, under ASan. the engine itself did not change: qwen3 on arm64 was right, the test was not
- **the faster x86 build was never uploaded.** the release job built `hakm-linux-x86_64-v3.tar.gz` but the publish step's file list left it out, so `install.sh` (which checks first) would have fallen back to the v2 build on every machine. it is published now. the macOS tarball also drops the AppleDouble `._hakm` the runner's tar added

## [v0.0.5] - 2026-11-01 (tagged, not released)

### added
- **release builds are ~3x faster on x86.** they were `x86-64-v2`, which leaves out the AVX2/FMA paths: on an i3-8100 sho decoded at 2.7 tok/s against 8.3-9.5 for an `x86-64-v3` build (prefill 4x). linux now also ships `hakm-linux-x86_64-v3`, which `install.sh` picks when `/proc/cpuinfo` has the v3 flags (else the v2 build, as before); the macOS universal binary gains an `x86_64h` slice, which macOS picks on a Haswell+ Intel Mac by itself. Apple Silicon was already fine (Apple's default arm64 target has dotprod)
- **qwen3 models run**: per-head q/k norm, used whenever a file has the tensors, and an attention width (`n_heads * head_dim`) that no longer has to equal `d_model`. Qwen3-0.6B Q8_0 answers correctly at ~30 tok/s decode on the i3; with the norm switched off it produces garbage, so the step is load-bearing
- `make test` gains `test_arch`: a tiny random model with the qwen3 shape checked against a plain reference forward pass, decode and batched prefill both. on the v0.0.4 source it is a heap overflow under ASan
- `gguf2mlf.py` takes `qwen3` and reads `head_dim` from `attention.key_length`
- **`tools/hf2mlf.py`**: a Hugging Face model folder (safetensors, sharded or not, plus `tokenizer.json`) straight to MLF2, at the dtype it holds. no GGUF in between, which is the path for any model nobody made a GGUF of, ours included. checked on Qwen3-0.6B: header, tokenizer (4.2 MB) and every f32 tensor byte-identical to the GGUF route
- **bf16 tensors**: what safetensors usually hold, run as-is (no widening to f32 at twice the size)
- **`hakm quantize <model> <out> q4_k|q6_k|q8_0|f16|bf16|f32`**: our own quantizer, from any type the engine reads. `q4_k` is the q4_k_m mix (q6_k for the output projection and some attn_v / ffn_down). Qwen3-0.6B bf16 → q4_k in 14 s on the i3 (1.19 → 0.39 GB). q8_0 is the exact formula; `make test` gains `test_quantize` (every f16 value round-trips, each type against the dequant that defines it, q4_k beats a plain min/max grid)
- **`hakm <model> --ppl FILE`**: perplexity over a text file (windows of 512, second half scored), so a quantization or a training run has a number. Qwen3-0.6B on wikitext-2 (2048 tokens): bf16 21.16, our q8_0 21.20, our q4_k 22.72. pinned in `test_arch` against the reference log-likelihood
- **arch `hako` and the `ROPE_NORM` flag**: the RoPE pairing is a flag in the file now, so a model of our own is arch `hako` plus whichever features it uses, with no engine code per architecture. a file with a feature bit this engine does not know is refused, not run without it. old llama files still read by arch id
- **`hakm-train` (`make train`)**: a model of our own from scratch, on the CPU, in C. trains a byte-level BPE tokenizer split the way the engine's encoder splits, then the engine's own shape (RMSNorm, GQA, neox RoPE, SwiGLU, tied embedding) with AdamW, warmup + cosine, grad clipping and accumulation, and writes an f32 MLF2 file, arch `hako`, that hakm runs and quantizes as is. `--resume` continues from `MODEL.mlf2.opt`, ctrl-c saves first, `--tok` reuses another model's tokenizer. first run: 4.5M params on wikitext-2 train, 2 epochs in 13 min on the i3 (7,400 tok/s; 26 min before the speedup below), val ppl 171 → 60. on wiki.test it scores 62.1 at f32, 62.1 at q8_0, 62.3 at q4_k
- the trainer is 2-2.6x faster: the matrix product packs both operands into cache-sized panels (it read B a page apart per step), attention runs as blocked products on the same kernel and skips what causality zeroes, exp is 8 lanes at a time, and the norms, residual adds and rope run on every core. 4.5M model 3,500 → 7,800 tok/s, 13M model 1,100 → 2,800. losses match the old build to 4 decimals
- `hakm-train` gives way: it runs at nice 19 unless `--nice 0`, `--threads N` caps the cores, `--at HH:MM` waits before loading anything, and it prints the memory the run will hold (13M params at ctx 512: 2.5 GB, measured 2.54)
- **`tools/mkcorpus.py`**: a training corpus from permissive sources only (public domain, MIT, BSD, ISC, Apache-2.0, zlib, 0BSD, CC BY 4.0), with a manifest of every source and its license. repo tarballs are streamed and filtered in memory (no clones), FineWeb-Edu is read by byte range (64 MB downloaded for 100 MB of text). deduplicated, shuffled, 1% held out. the first build: 298 MB of C, Go, Rust, Zig, shell and English in 41 s
- `make test` gains `test_train`: every tensor's gradient against a finite difference (worst 2e-3), hakm scoring the saved file within 1e-5 of the trainer, the tokenizer round-tripping through the engine's encoder, checkpoints back bit for bit, a loss that falls
- `--ppl` also prints bits per byte, which compares models with different tokenizers (qwen3-0.6b 1.05, the 4.5M wiki model 1.69)
- models whose vocab has `<think>` (qwen3) answer straight away: the reply opens with an empty think block, as pushed token ids, which is the model's own non-thinking template. `--think` lets it reason first

### changed
- model features are read from the file, not the arch name: q/k/v bias and q/k norm by tensor presence, the RoPE pairing by flag. one forward pass for every model, including ones we design ourselves
- a model file with an unknown arch, or only one of the q/k norms, is refused instead of run as qwen2
- `--info`, `hakm list` and the embed API name the arch from one table (the API always said qwen2); tensor type names and row sizes come from one table each too
- a tensor of a type this engine cannot run is refused at load with its name
- `--info`, `hakm list` and `hakm quantize` show small models in M and MB instead of 0.00B and 0.00 GB
- hako-sho and hako-koi output is byte-identical to v0.0.4

### fixed
- the q4_k fitter's fallback tested against `INFINITY`, which `-ffast-math` (hakm's flags) lets the compiler fold away, leaving a block's quants uninitialized if no candidate grid fit. it starts from the plain grid now, against `FLT_MAX`; output is byte-identical (Qwen3-0.6B q4_k, 390.75 MB). `make test` gains `werror-check`, hakm's sources at the release flags with `-Werror`, which fails on the old source under clang

## [v0.0.4] - 2026-10-15

ships together with hako-code v0.2.4 (token streaming and the model paths span both).

### changed: the new look (2026-10-12)
- README banner and badges in the new inks (the suite's new look: two inks, ultramarine and vermilion, on washi, printed the way a risograph misprints)

### fixed
- **the ARM builds did not compile** (linux-arm64, macos-universal): the Q8_0 NEON path used `<arm_neon.h>` only when the compiler had the dot-product extension, and the release targets baseline armv8-a; included for every NEON build now, and `make arm-check` compiles all of it for arm64 on a Mac before a tag
- **Q8_0 on ARM without the dot-product extension summed wrong** on large weights: four int8 products were stacked in one 16-bit lane (up to 4 x 16384) and overflowed; each product is widened to 32 bits now (bit-exact emulation: 530/20000 random blocks wrong before, 0 after; the macOS runner caught it)
- in a terminal the timing line could land on the same line as the answer (`Program crashes.[7.5s wall: …]`): the closing newline sat in stdout's buffer while the stats went straight to stderr. flushed first now

### changed
- test binaries build into `build/` instead of the repo root; `make test_attn` and the rest still work. `make clean` removes both

### fixed: the test gate (2026-09-30)
- **a truncated model file crashed the engine** (SIGSEGV, no message); a download cut short keeps a valid header. every tensor is checked against the file now: `hakm: model file is incomplete — 48 of 1839 MB … run hakm pull again (it resumes)`. the directory-size check could overflow on 32-bit. the tokenizer reader had no bounds at all; a corrupt length walked off the mapping. new `test_load` builds damaged files and checks each is refused; proven to fail (and segfault) on the old loader
- **`make test` did not build on linux or musl.** the test rules hard-coded `-std=c11` without `_DEFAULT_SOURCE` (glibc then hides `posix_madvise`), and forced ASan/UBSan, which musl (alpine, iSh) does not ship. sanitizers are used where the compiler links them. verified in debian, alpine and 32-bit i386 alpine containers
- `hakm list` skips a model path too long to represent instead of stat-ing a clipped one (gcc `-Wformat-truncation`)
- `hakm --help` / `-h` print usage (they were taken as a model path: "open: no such file or directory"); `hakm -v` carries a build stamp like the other tools; release CI runs `make test` before building
- **a second `make test` tested nothing.** each test ran inside its build rule, so once built, `make test` said "nothing to be done". the tests now run on every `make test`, and `test_attn` depends on `src/model.c`; the file it exists to guard, which it included but did not list

### added: the KV cache directory is bounded
- one `.kvc` per distinct system prompt and nothing ever deleted them: 359 MB across five
  entries on the author's box before anyone looked, and the device this engine most needs to
  behave on is a phone. `kvc_evict()` trims oldest-first (by **mtime**; atime is off on most
  filesystems and would rank everything equally) to `HAKM_KV_DIR_MAX_MB`, default 1024, `0`
  disables. runs after every successful save with the just-written entry exempt. four rows in
  `make test_kvc`, under ASan

- **`--serve` streams tokens.** a 4th field on the request header asks for it; each token then
  ships as `T <len>\n<bytes>` as it is sampled, and the usual `R <len>\n<bytes>` still follows with
  the whole reply. callers that do not ask see byte-identical old behavior, and a caller that
  asks of an older engine simply gets the old reply; the field is ignored by a 3-field `sscanf`.
  this is what lets the agent type a local answer out in real time instead of sitting silent for
  the length of the generation


### fixed: attention wrote past its scores buffer on any small model
- `att_heads` indexes its scores array by **position** (`0..pos`), but two of its three call sites handed it a buffer sized by `ffn_dim`: the batch-prefill path (always taken) passed the gate scratch, and the single-threaded decode fallback passed `gate_buf`. that is safe only while `ffn_dim > ctx`, which is true for `hako-sho` (11008) and `hako-koi` (18944) and false for every smaller model; Qwen2.5-0.5B is 4864, 1.5B is 8960, SmolLM2-360M is 2560. it was a silent heap overflow waiting for the first small model, which is exactly what running on a phone requires
- batch prefill now has its own `bscores` buffer sized `cap * max_seq`; the decode fallback uses `att_scores`, which was already the right shape. `make test_attn` is a new ASan regression test that reproduces the overflow if either is undone

### fixed: a model larger than the address space crashed instead of explaining
- the loader assigned `st_size` (64-bit) into a `size_t`. on a 32-bit build a 4.7GB model truncated to about 0.4GB, every header offset still validated because they all live in the first few megabytes, and the first tensor read past the mapping was a SIGBUS with no message. oversized models are now refused with the size and the build width

