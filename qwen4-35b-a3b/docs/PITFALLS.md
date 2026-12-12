# Qwen4-35B-A3B: pitfalls

[← recipe page](../README.md)

What broke on our box, and how to avoid it.

## Loading

### The int4 backend needs AVX-512

On XPU, vLLM's default for AutoRound int4 experts is the `auto_round_kernel` library. Its XPU build uses AVX-512
instructions on the host CPU. On a CPU without them (ours is a Ryzen 5 5600) the engine dies about five seconds
after the weights load, with no Python traceback: the API server only reports
`Engine core initialization failed ... Failed core proc(s): {}`, and the kernel log has
`trap invalid opcode ... in auto_round_kernel_xpu`. Set `VLLM_XPU_INC_WNA16_BACKEND=w4a16` (the launcher does),
which uses the oneDNN int4 path.

### Keep JSON flags out of the launcher line

A JSON value written inline in a shell script loses its quotes and vLLM rejects it
(`Invalid JSON: key must be a string`). Use the dotted form (`--engram-config.cpu_offload true`) in the script and
keep JSON in the `.extra` file, where it is read as plain words.

### Effort names

`reasoning_effort` `medium`, `minimal` and `max` get HTTP 400 from the checkpoint's encoder, and so does
`enable_thinking: false` together with an effort. See [RECIPE](RECIPE.md#effort-names) for the patch.

## Speed

### Graph sizes and draft depth

Each stream is 1 + draft tokens rows per step. If no captured graph size covers a batch, that batch runs eager.
With MTP-2 and sizes `[..., 24, 32]`, 10 streams made 30 rows, the 32 graph was not captured (vLLM caps sizes at the
largest possible batch, 30), and speed fell from 381.5 t/s at 8 streams to 206.3 t/s at 10
(`../results/2026-12-11/graph-sizes.out`). Capture exact multiples: for MTP-2, 3, 6, 9 ... 30. That gave 419.0 t/s at 10.

### Short-prompt speed is not agent speed

The follow-up turn behind 79-95k of context decodes at 39-45 t/s per stream with 10 streams, against 55-61 t/s on a
short prompt. Quote the depth test for long-context traffic.

### Cold reads starve the streams already writing

While several streams read fresh long prompts, the ones that have started writing drop to under 1 t/s until the
reads finish. Ten fresh 90k prompts took 323 s.

### The on-disk n-gram table needs the host's file cache

With `disk_offload`, the table's hot rows live in the operating system's file cache. Anything that evicts it (we did
it by pinning 19 GiB for a test) makes the next minutes far slower. Leave about 20 GB of host RAM free for it.

## Memory

### The draft depth is paid in pool

MTP-1, 2 and 3 leave 1,054,860, 999,762 and 960,037 tokens on the full memory config. Pick the depth with the
pool you need in mind.

### Utilization 0.97

It gives 4% more pool than 0.96. Our one engine crash happened there, 40 minutes into a mixed 16-way load, with no
trace left to say why. We run 0.96.

### Save the engine's log to a file

If the server runs under a launcher that keeps only a short log buffer, an engine crash leaves nothing behind: the
API server's "engine is dead" message stays and the engine's own trace is gone within minutes.

## Not working on XPU

- `--mamba-ssm-cache-dtype fp8` and `int8`: refused by the Triton state backend. `bfloat16` works.
- The Triton top-k/top-p sampling kernel: vLLM enables it for CUDA and ROCm only. Forcing it on made the engine
  fail an assertion at startup.
- The precompiled Rust front end did not build in our venv; the Python front end is what these numbers use.
