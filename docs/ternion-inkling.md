# Ternion on Inkling 2 Mini

This native experiment uses Splash 1.7.3 at commit `d40c250ff248938edebdb91fb6124514e32daeaa` for the Inkling GGUF loader, Metal operators, tokenizer, projector and DFlash2. Ternion’s Flash-Next build is a separate baseline. Keep benchmark comparisons on the same target, draft, projector, context limit and memory budget.

## Native changes

- Expert read-ahead uses the next physical weight layer from the 48-application schedule. The first two loop endings return to physical layer 6. Short decode steps skip route prediction across those restarts, where the input is rebuilt from the pre-loop state and loop messages.
- `SPLASH_EXPERT_DEMAND_FIRST=1` submits a decode step’s missing expert reads before waiting for data already in flight. The stage retains the staging slots while those reads finish and retries a failed adopted piece before GPU repacking.
- `SPLASH_PREFILL_EXPERT_OVERLAP=1` reads and repacks gate/up weights for an eligible prefill group. The GPU works on the group’s first chunk while the CPU reads its down weights. The ordinary staged path handles groups beyond the staging capacity and short prompts.
- `SPLASH_LAZY_VISION=1` loads the tower’s weights inside admission for a request that needs an encode and releases them while the tower is idle. Encoded rows and prefix state can still serve later turns. The initial tower is validated before target weights load.
- The command graph keeps its common binding lists inline, groups dispatch parameters in aligned chunks and reserves repeated decode graph sizes.
- The Inkling prefill arena reuses storage across the gate and attention phases. State carried across chunks, mixer inputs and zero-filled buffers keep dedicated ranges.
- `SPLASH_INKLING_ROUTE_BIAS=0.35` enables an experimental cache preference for streamed decode. The first `SPLASH_INKLING_ROUTE_PROTECT` ranks use the model’s original order (default 4 of 8). For the remaining ranks, the penalty applies to a miss before the sigmoid used for ranking. The learned bias remains in the ranking. The weight calculation still uses the original sigmoid of each chosen expert and normalizes over the chosen set. This mode can change the selected set and the output. Its persistent KV cache identity is distinct from exact routing.

## Run on local weights

Use the source launcher after building the native binary and Python environment. The input filenames are placeholders for a local Inkling GGUF, its matching vision projector and its DFlash2 checkpoint.

```sh
make -j4 all install-environment

SPLASH_LAZY_VISION=1 \
SPLASH_EXPERT_DEMAND_FIRST=1 \
SPLASH_PREFILL_EXPERT_OVERLAP=1 \
./splash serve --offline --model local/inkling-2-mini \
  --model-dir /path/to/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --draft-model /path/to/DFlash2 \
  --host 127.0.0.1 --max-context 256K --max-memory 14500M \
  --expert-memory auto --kv-format int8 --max-cache-disk 8G \
  --max-concurrent-requests 1
```

`--max-memory` sets the Metal budget. The validation used a separate 100 ms sampler with a physical-footprint limit of 16,000,000,000 bytes. A reported 256K context is the configured API capacity. Validation reports the tokens actually submitted.

When the relevant switches are active, `/status` exposes completed split loads and deferred down bytes under `streamed_experts`, current/optional weight bytes and load/release counts under `images`, and the approximate routing policy under `identity.cache.inkling_cache_routing`.

The native test targets `expert-store`, `gguf-moe-biased` and `inkling2-target` cover streamed expert parity, protected ranks and original sigmoid weighting, and Inkling’s forward and state behavior. Run the expert-store suite with `SPLASH_PREFILL_EXPERT_OVERLAP=1` to exercise split staging on its grouped prefill fixture.
