# Splash desktop for the 1.4 community runtime

The desktop interface starts and unloads local models using the engine in
this repository. Splash 1.4 did not have the later desktop interface: the
SwiftUI code under `app/` is adapted from official Splash 1.7.0, commit
`61f6d51`, while the community engine is based on
[`dlync/splash-24gb` commit `5fa9adc`](https://github.com/dlync/splash-24gb/commit/5fa9adc1afb78f98e71cd6ff035e20f21953fb0a).
The two runtime protocols are different; `desktop/serve.py` translates the
desktop's launch and lifecycle expectations without replacing the 1.4 wire
protocol.

## Use

Open **Splash**, add a local GGUF model, and use the model's menu to select
its vision projector and DFlash2 draft directory. A split GGUF is selected by
one shard; all of its numbered shards must remain beside it. **Start** loads
the model; **Stop** unloads it and ends its processes. The model files stay on
disk. Quitting the app also stops its server; a server whose desktop
supervisor disappears stops itself.

Flash-Next GSQ-RCO Coder uses the same local-model workflow. Select its
first GGUF shard, matching vision projector, and the Flash-Next DFlash2
draft. The loader reads the routed expert count from the GGUF. For its
pruned layouts, the engine can share an expert arena when the memory
budget cannot hold dedicated arenas. It also reuses prefill scratch
across recurrent attention, indexed attention, and draft context.
The residency and prefill reuse follow the memory management approach
documented by [the tuned Strata build](https://huggingface.co/baytizzel/Qwen3.8-Flash-Next-IQ3_S-Strata-M5Pro-48gb).

The first-run preset is 262,144 context tokens, `15500M` runtime memory,
16 GiB of temporary SSD cache, and a 55-minute request timeout. The default
model-process physical-footprint guard samples for a 16,000,000,000-byte
limit and stops the owned server when a sample exceeds it. Sampling cannot
prevent an instantaneous overshoot, and file-backed system cache and other
applications are not the same measurement. These settings can be changed in
Launch Options.

**Prefer cached experts** is on by default, matching the community benchmark
configuration. It changes expert selection and may change model outputs; turn
it off for normal routing. Vision remains available when a projector is
selected. The app defaults to a loopback listener. This build focuses on
local model files; the newer desktop's model-download, update, and deletion
workflows are not exposed by this 1.4 adaptation. It does not update itself
from the official appcast.

## Build on Apple Silicon

The source repository contains no model weights, credentials, chat data, or
compiled app. The build needs Xcode, Apple's Metal toolchain, SwiftPM, and the
official `splash-1.4.0-arm64-macos26.tar.gz` release archive. The packaging
script verifies the archive SHA-256 before extracting it. On a machine whose
Metal toolchain is registered with Xcode:

```sh
make -j4
swift build --package-path app --scratch-path "$PWD/build/swift-native" --build-system native -j 4
python3 desktop/build_app.py --runtime-archive /path/to/splash-1.4.0-arm64-macos26.tar.gz
```

The result is `build/Splash.app`, signed ad hoc for local use. The build
script uses the icon from an existing `/Applications/Splash.app` when one is
available. It deliberately refuses to overwrite an existing output app.
`desktop/tests/` tests argument mapping, readiness ownership, process
sampling, and the supervisor lifeline. The desktop sources retain the
upstream notices in `app/THIRD_PARTY_NOTICES`; the 1.4 runtime notices remain
at the repository root. Model weights have their own licenses.
