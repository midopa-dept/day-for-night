# vkbw — Vulkan bandwidth and round-trip probe

Answers three questions that decide an MoE offload design on a discrete GPU:

1. How fast can a compute shader read weights that stay in **host RAM**
   (zero-copy over PCIe), compared with VRAM? (`seq`, `gather`, `layers`)
2. How fast is an explicit host->VRAM copy of expert-sized pieces? (`copy`, `copy_regions`)
3. What does one submit -> GPU -> host round trip cost, with a fence wait
   and with busy polling? (`rt_*`) — this bounds the per-layer hand-off cost
   of CPU/GPU split execution.

Memory kinds: `vram` (DEVICE_LOCAL), `host_wc` (HOST_VISIBLE|COHERENT, not
cached), `host_cached` (HOST_VISIBLE|CACHED), `import`
(`VK_EXT_external_memory_host` over an aligned `malloc`).

```
glslc -O read.comp -o read.spv
g++ -O2 -std=c++17 vkbw.cpp -o vkbw -lvulkan
./vkbw --size-mib 1024 --chunk 2580480 --k 8 --layers 28 --reps 10
```
Output is TSV: `test  kind  param  value  unit`. The defaults model one token
of Qwen3.6-35B-A3B UD-Q6_K: 8 routed experts of 2,580,480 bytes in each of 28
CPU-side layers.
