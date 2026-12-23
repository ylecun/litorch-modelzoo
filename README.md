# litorch-modelzoo

Pretrained open-weights model zoo and native Hugging Face LLM runtime packages for LiTorch.

Part of the [LiTorch](https://github.com/ylecun/litorch) package ecosystem.

## Install via `lipip`

```bash
# Install the entire litorch-modelzoo bundle:
./lipip install gh:ylecun/litorch-modelzoo

# Or install any single package:
./lipip install llm
```

## Included Packages (1)

| Package | Description | Install |
| :--- | :--- | :--- |
| [`llm`](packages/llm/README.md) | Native Hugging Face open-weights LLM runtime (Qwen3, Qwen2/2.5, Llama 3, Mistral/Ministral 3, SmolLM2): RoPE, GQA, QK-Norm, SwiGLU, KV-cache, sharded `.safetensors`, C++17 BPE | `./lipip install llm` |

## Running Tests

After installing into LiTorch (`./lipip install gh:ylecun/litorch-modelzoo`), run any test script with:

```bash
./litorch tests/test_<pkg>.scm
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
