# Ternion on Flash-Next and Inkling 2 Mini

Ternion uses the Splash 1.7.3 engine at `d40c250ff248938edebdb91fb6124514e32daeaa` as the common base. `./ternion serve --model-dir` reads the GGUF architecture and dispatches to the matching target. Set `--draft-model` and `--mmproj` to the files that belong to that model.

- Flash-Next selects the E2 tuning for `qwen4exp` GGUFs with Q2_0 routed expert tensors on Apple10 and later GPUs. Demand reads write directly into the expert slots, the compute kernels read the original GGUF Q2_0 rows, and already resident work can overlap the read. Decode defaults to a cache-miss penalty of 2 with the first expert rank preserved.
- Inkling selects the tuning for `inkling2_loop` and `inkling2`. Expert read-ahead follows its physical layers, gate and up can run beside down-weight reads, and decode defaults to a cache-miss penalty of 0.35 with the first four ranks preserved.
- Both use the same launch command and native executable. Matching architecture settings appear under `/status` in `streamed_experts.tuning` when experts stream. Applied routing parameters are recorded in `identity.cache` and in the persistent KV namespace. A cache preference can change the selected experts and the output.

Set `SPLASH_ROUTE_BIAS=0` for exact Flash-Next routing or `SPLASH_INKLING_ROUTE_BIAS=0` for exact Inkling routing. `SPLASH_Q2_NATIVE_EXPERTS=0` selects the repacked expert representation for Flash-Next. For a controlled comparison, use the same target, context, memory and auxiliary files for both runs.

## Native changes

- Expert read-ahead uses the next physical weight layer from the 48-application schedule. The first two loop endings return to physical layer 6. Short decode steps skip route prediction across those restarts, where the input is rebuilt from the pre-loop state and loop messages.
- `SPLASH_EXPERT_DEMAND_FIRST=1` submits a decode step’s missing expert reads before waiting for data already in flight. The stage retains the staging slots while those reads finish and retries a failed adopted piece before GPU repacking.
- `SPLASH_PREFILL_EXPERT_OVERLAP=1` reads and repacks gate/up weights for an eligible prefill group. The GPU works on the group’s first chunk while the CPU reads its down weights. The ordinary staged path handles groups beyond the staging capacity and short prompts.
- `SPLASH_LAZY_VISION=1` loads the tower’s weights inside admission for a request that needs an encode and releases them while the tower is idle. Encoded rows and prefix state can still serve later turns. The initial tower is validated before target weights load.
- The command graph keeps its common binding lists inline, groups dispatch parameters in aligned chunks and reserves repeated decode graph sizes.
- The Inkling prefill arena reuses storage across the gate and attention phases. State carried across chunks, mixer inputs and zero-filled buffers keep dedicated ranges.
- `SPLASH_INKLING_ROUTE_PROTECT` controls the ranks that use the original order (default 4 of 8). For the remaining ranks, the penalty applies to a miss before the sigmoid used for ranking. The learned bias remains in the ranking. The weight calculation uses the original sigmoid of each chosen expert and normalizes over the chosen set.

## Run on local weights

Use the source launcher after building the native binary and Python environment. The input filenames are placeholders for a local Inkling GGUF, its matching vision projector and its DFlash2 checkpoint.

```sh
make -j4 all install-environment

./ternion serve --offline --model local/inkling-2-mini \
  --model-dir /path/to/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --draft-model /path/to/DFlash2 \
  --host 127.0.0.1 --max-context 256K --max-memory 14500M \
  --expert-memory auto --kv-format int8 --max-cache-disk 8G \
  --max-concurrent-requests 1
```

`--max-memory` sets the Metal budget. The validation used a separate 100 ms sampler with a physical-footprint limit of 16,000,000,000 bytes. A reported 256K context is the configured API capacity. Validation reports the tokens actually submitted.

When the relevant switches are active, `/status` exposes completed split loads and deferred down bytes under `streamed_experts`, current/optional weight bytes and load/release counts under `images`, and the approximate routing policy under `identity.cache.inkling_cache_routing`.

The native test targets `expert-store`, `gguf-moe-biased` and `inkling2-target` cover streamed expert parity, protected ranks and original sigmoid weighting, and Inkling’s forward and state behavior. Run the expert-store suite with `SPLASH_PREFILL_EXPERT_OVERLAP=1` to exercise split staging on its grouped prefill fixture.
