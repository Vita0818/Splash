# Splash for Apple silicon

Run **Qwen3.8-Flash-Next** locally from a native macOS app. This community
build combines Splash's Metal runtime and SSD expert streaming with a smaller
memory layout for expert-pruned GGUFs. Add Flash-Next Q2 and GSQ-RCO Coder to
the same app and load each with its own weights.

[Build the app](#build-the-app) · [Load a model](#load-a-model) ·
[How the engine works](#how-the-engine-works) · [Verification](#verification) ·
[中文快速上手](#中文快速上手)

## What you get

- A native model picker with **Start** and **Stop**, a local chat interface,
  and an OpenAI-compatible API for applications and agents.
- SSD-backed expert streaming, asynchronous reads, and GPU work that overlaps
  expert loading. The engine preserves the selected model's weight formats.
- Support for the 512-expert Q2 layout and the 256-expert GSQ-RCO Coder layout.
  Both models select 10 routed experts per token.
- DFlash2 speculative decoding, long-context prefix reuse and KV spill, and
  image input when a matching vision projector is supplied.

## Build the app

Use an **Apple M3 or newer** Mac with **macOS 26.4 or later**, full Xcode,
Apple's Metal 4 toolchain, and Python 3.12–3.14. Open Xcode once so its license
and first-launch setup are complete. Install the Metal component if it is
missing.

```sh
xcodebuild -downloadComponent MetalToolchain
```

Build the native engine and SwiftUI application, then package them with the
official Splash 1.4.0 runtime archive. The packager checks the archive's
SHA-256 and signs the resulting app ad hoc for local use.

```sh
git clone https://github.com/Vita0818/Splash.git
cd Splash

make -j4
swift build --package-path app --scratch-path "$PWD/build/swift-native" \
  --build-system native -j 4

curl --fail --location \
  --output build/splash-1.4.0-arm64-macos26.tar.gz \
  https://github.com/incoai/splash/releases/download/1.4.0/splash-1.4.0-arm64-macos26.tar.gz
python3 desktop/build_app.py \
  --runtime-archive build/splash-1.4.0-arm64-macos26.tar.gz

open build/Splash.app
```

The source build produces `build/Splash.app`. The packager requires an empty
output path. Pass `--output` to stage a rebuild at a fresh path before replacing
an existing app. See the [desktop build notes](desktop/README.md) and the
[development guide](DEVELOPMENT.md) for packaging and native build options.

If Xcode cannot find `metal` or `metallib` after the component is installed,
pass the absolute paths to those tools with Make's `METAL` and `METALLIB`
variables.

## Load a model

Download the GGUF files from the model publisher. Keep every numbered shard of
a split GGUF beside its first shard. Store the matching vision projector and
the Flash-Next DFlash2 draft somewhere you can select them.

| Model | Layout | Files |
| --- | --- | --- |
| Flash-Next GSQ-RCO `Q2_0` | 512 routed experts per layer, 10 active per token | [ISTA-DASLab Q2 GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) |
| Flash-Next GSQ-RCO Coder `IQ1_M` | 256 routed experts per layer, 10 active per token, mixed quantization | [ISTA-DASLab Coder GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43) |
| Flash-Next DFlash2 | Separate draft model used by the Splash verifier | [incoai DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |

The pinned Coder release has two shards under `IQ1_M/`. Its first shard
contains the transformer weights and its second shard contains the PLE lookup
table. Together they occupy **58.4 GB** on disk. Allow additional space for the
draft, the projector, and the temporary SSD cache.

1. Open **Splash** and click **Add Model from This Mac…**. Select the first
   GGUF shard, or the sole GGUF if the model uses one file.
2. In the model's menu, use **Choose Draft Model…** and select the folder
   containing the Flash-Next DFlash2 `config.json` and `model.safetensors`.
3. For images, select **Choose Vision Projector…** and choose the projector
   from the same model release. For the pinned Coder weights, that file is
   `mmproj-Qwen3.8-Flash-Next-BF16.gguf`.
4. Select the model and click **Start**. **Stop** unloads the model. Add the
   other quantization as a separate model entry to switch between them.

The default API address is `http://127.0.0.1:8000/v1`. Read the model ID from
`/v1/models` and use it in your client's requests. For a default loopback
instance, inspect the live model and engine state with these endpoints.

```sh
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/status
```

### Memory and routing options

A fresh desktop configuration starts with the following settings. Change them
under **Launch Options** after stopping the model.

| Setting | Default | Scope |
| --- | --- | --- |
| Context window | 262,144 tokens | Maximum sequence length requested from the engine. |
| Engine memory budget | `15500M` | The runtime's allocation budget, including room for KV and expert buffers. |
| Model memory guard | 16,000,000,000 bytes | Samples the model processes' physical footprint and stops the owned server if a sample exceeds the limit. |
| Temporary SSD cache | `16G` | Space available for cached state and spillable KV data. |
| Request timeout | 55 minutes | Time allowed for a request, including a cold long prefill. |
| Prefer cached experts | On | Gives available experts a routing preference. Turn it off to use the model's original router scores. |

The engine budget and physical-memory guard are independent settings. System
file cache and other applications have their own memory use. Large cold prompts
take time to prefill. If you measure a long-context run, record the actual
input length, cached prefix, and output length along with the configured
window.

## How the engine works

1. **Model loading.** The GGUF installer derives the routed expert count from
   the file. The runtime checks the count, router, and expert tensors against
   the selected layout. Coder's pruning and mixed quantization are properties
   of the published weights.
2. **Expert streaming.** Splash keeps some expert weights in unified memory
   and reads uncached experts from the SSD. During decoding, the resident-first
   schedule runs the selected experts that are already in memory on the GPU
   while SSD reads bring in the missing ones.
3. **Cache-aware routing.** The desktop's optional preference protects the
   highest-ranked choices and favors cached experts for the remaining
   positions. It can change which experts are selected and can change
   answers. The resident-first read/compute overlap is a separate scheduler
   feature.
4. **Memory reuse for pruned models.** When dedicated cache arenas for all
   quantization layouts do not fit the budget, the less common layouts can
   take turns in a shared expert arena. Splash invalidates the previous
   layout's slots before replacing their contents. For pruned Flash-Next,
   recurrent attention, indexed attention, and DFlash2 context preparation
   also reuse temporary prefill storage. Persistent tensors keep their own
   storage.
5. **Long context, vision, and drafting.** The PLE n-gram embedding stays on SSD
   and is read through a row cache when streaming is needed. The runtime can
   reuse prompt prefixes and page parts of the KV cache to SSD. It can load
   the vision encoder when an image request needs it. DFlash2 proposes token
   blocks for the Flash-Next target to verify.

## Verification

**Desktop 1.4.0, build 2** was built, locally signed, and launched. The GGUF
installer suite passed 30 tests. Native checks covered the 256-expert
configuration, mixed-format Metal execution, shared-cache slot invalidation,
cache release and restore, and the prefill memory layout.

| Run | Observed result |
| --- | --- |
| Q2 on a 24 GB M5 | The packaged app read an image, completed five dependent tool calls, and passed the final answer checks. |
| Q2 context and memory | The server advertised 262,144 tokens. The largest request in this smoke test contained 1,693 input tokens. Observed model-process physical footprint peaked at 14.473 GB under the 16 GB guard. |
| GSQ-RCO Coder `IQ1_M` | The pruned configuration and the mixed-format execution path passed fixture tests. Loading the complete Coder weights and measuring near-full-context inference, vision, tool use, memory, and speed remain pending. |

For source checks, run `make check` on an Apple Silicon Mac with a working
Metal toolchain. The [development guide](DEVELOPMENT.md) describes the
weight-free checks and the separate real-model tests.

## Source layout and upstreams

| Path | Responsibility |
| --- | --- |
| [`app/`](app/) | SwiftUI desktop interface and launch options. |
| [`desktop/`](desktop/) | App packaging, server lifecycle, and the physical-memory guard. |
| [`install/`](install/) | GGUF metadata, model assembly, and draft/projector selection. |
| [`runtime/`](runtime/) | Metal model execution, SSD expert and KV streaming, arena planning, and DFlash2. |
| [`server/`](server/) | Local chat, model discovery, and the HTTP API. |

- [incoai/Splash 1.4.0](https://github.com/incoai/splash/releases/tag/1.4.0)
  provides the runtime baseline.
  The SwiftUI interface is adapted from [Splash 1.7.0](https://github.com/incoai/splash/commit/61f6d51).
- [dlync/splash-24gb](https://github.com/dlync/splash-24gb/tree/5fa9adc1afb78f98e71cd6ff035e20f21953fb0a)
  provides the community streaming optimizations, cache-aware routing and
  resident-first overlap.
- [Splash's pruned GGUF support](https://github.com/incoai/splash/commit/7b21db34691064c54159a6eb8c542c28c8752ab5)
  informed this branch's Coder loading changes.
  [The tuned Strata builds](https://huggingface.co/baytizzel/Qwen3.8-Flash-Next-Coder-IQ1_M-Strata-M5Pro-48gb#the-engine)
  informed the arena and prefill reuse adapted to Splash's Metal runtime.

This is an independent community build. The source is under
[Apache License 2.0](LICENSE), with
[runtime](THIRD_PARTY_NOTICES) and [desktop](app/THIRD_PARTY_NOTICES)
third-party notices. Model weights and their licenses are available from
their publishers. The original [upstream README](README-upstream.md) is
included for reference.

## 中文快速上手

在 M3 或更新的 Mac 上按[编译步骤](#build-the-app)打包 `Splash.app`。
打开 App 后，通过 **Add Model from This Mac…** 加入 GGUF 的首个分片，
在该模型的菜单里关联 DFlash2 文件夹和匹配的视觉投影器，再点 **Start**。
Q2 已经用发布这版的引擎跑通带图与多轮工具调用。Coder 的 256 专家适配和
混合量化缓存已通过合成测试，完整权重及近满 256K 的实测待验收。
