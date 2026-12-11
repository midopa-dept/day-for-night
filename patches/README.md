# Patches against upstream llama.cpp

Applied on top of a release tag (the tag is in each file name's header and in
the result files). Build: `cmake -S . -B build -DGGML_VULKAN=ON && cmake --build build --target llama-bench llama-server`.

| patch | base | what |
|---|---|---|
| `0001-vulkan-host-weights.patch` | b12556 | Discrete GPUs: with `GGML_VK_HOST_WEIGHTS=1`, weights placed in the pinned host buffer type (`-ot <regex>=Vulkan_Host`) are read in place by the Vulkan shaders over PCIe instead of being computed on the CPU. The whole token then runs as one GPU graph: no per-layer CPU<->GPU hand-off. Reuses the existing UMA host-pointer path. |
