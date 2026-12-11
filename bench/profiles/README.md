# llama-bench / llama-imatrix argument lines

Each `.prof` file is `kind <bench|imatrix>` plus `args …` lines; the model
path (`-m`), device and output format are added by the runner. To run one by
hand:

```
llama-bench -m Qwen3.6-35B-A3B-UD-Q6_K.gguf -dev Vulkan0 -o md <args…>
llama-imatrix -m Qwen3.6-35B-A3B-UD-Q6_K.gguf -f input.txt -o imatrix.gguf <args…>
```
`memory_high` lines are a cgroup memory cap of our runner and can be ignored.
