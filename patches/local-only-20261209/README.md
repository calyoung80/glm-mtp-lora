# local-only-20261209 patch archive

Source: `/home/cal/temp/local-only-20261209.bundle`
Branch: `glm-mtp-lora_code-untracked`
Commit: `a6059ab9af4bab4ba3fcb0b6a99503d2d8bbeded`
File: `patch.zip`
SHA-256: `db7ce5f5b8e07f74291d365481dec2cb3ffd0a2778804260d51a8c4e00e7d287`

`patch.zip` contains the untracked dependency-tree and v104_perf patches from the
`code/glm-mtp-lora` worktree:

- `llamafactory_4759a8de_to_83788da4.patch`
- `mc0182_dpa_k_channels.patch`
- `README.md` (dependency-tree application notes)
- `v104_perf/0001` through `0010` patches plus `v104_perf/README.md`

Apply the dependency-tree patches against the matching Megatron-Core 0.18.2 and
LlamaFactory source trees as described in the zip's `README.md`.
