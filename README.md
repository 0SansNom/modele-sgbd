# Modèle-SGBD

**Experimental project.** An inference engine for MoE (mixture-of-experts) models on Apple silicon (MLX) that manages expert weights the way a DBMS manages pages: the model's core stays in RAM, experts live on the SSD and go through a buffer pool, and a planner decides, for each token, which experts to read.

The name is French for "model-DBMS" (*SGBD* = *système de gestion de base de données*). Detailed results: [RESULTS.md](RESULTS.md).

## Main result

Qwen3-30B-A3B at 4 bits (17 GB) on an M5 Mac with 16 GB of RAM, keeping the core and 5 GB of experts in memory:

| Method | tokens/s | Same token as the exact model |
|---|---|---|
| Ollama | does not start (swap exhausted) | — |
| llama.cpp, everything on GPU | "Insufficient Memory" | — |
| llama.cpp, experts mmapped on CPU | 1.0 | 100% |
| **this engine, exact mode** | **6.0** | 100% |
| this engine + planner, τ=0.04 | 13.9 | 92% |
| this engine + planner, τ=0.06 | 19.8 | 87% |

τ is the planner's threshold: the higher it is, the more cold experts are skipped, so it gets faster and less faithful.

## Mechanisms, and what they did

| Mechanism (database inspiration) | Measured effect |
|---|---|
| Expert heap file + index, reads bypassing the OS page cache (`F_NOCACHE`) | the engine's foundation |
| Parallel reads, merging of adjacent reads | **+40%** |
| Expert cache ("buffer pool"), LRU or LFU with aging | LFU slightly better on OLMoE, **LRU better on Qwen** |
| Cost-based planner: expert in cache, read from SSD, low-precision version, or skipped | **1.7× to 2.8× faster**, at a cost in quality |
| Lookahead prefetch (next layer's router applied early) | predicts well (94%) but **no gain**: computing a layer (~0.7 ms) takes far less than reading its experts (~4 ms) |
| Expert layout following the co-activation graph | allows merging reads; effect not isolated |
| Multiple versions, 4-bit / 3-bit | **useless**: 3-bit is 22% smaller for 36% error, never chosen |
| Prewarming from past usage (`pg_prewarm`-style), promotion of hot experts | **no gain** over ~1,000 tokens |
| Entropy coding (zlib) | saves 9%, less than its decompression cost |

## Limitations

- Quality is measured as the gap to the exact model (KL divergence, agreement on the most likely token) on a small corpus of 12 generated texts, **not on task benchmarks**.
- Each configuration ran only once, and part of the measurements were taken with the Mac's battery almost empty, which throttles it (flagged in RESULTS.md).
- llama.cpp uses a different 4-bit format (Q4_K_M) than MLX.
- **Novelty not verified**: choosing experts according to what is cached is close to existing work (for example "Mixture of Cache-Conditional Experts", 2024). The literature review is still to do.
- Python prototype: choosing which expert to evict scans the whole cache on every eviction.
- `sgbd/llamacpp_bench.sh` points to a local Ollama model file; edit the path before running it.

## Reproduce

Requirements: Apple silicon Mac, Python 3.12, about 60 GB of free disk space.

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt

# OLMoE-1B-7B (3.6 GB): test model
.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('mlx-community/OLMoE-1B-7B-0125-Instruct-4bit', local_dir='models/olmoe-mlx')"
.venv/bin/python make_corpus.py          # evaluation corpus
.venv/bin/python planner.py              # planner simulation
cd sgbd
../.venv/bin/python profile.py           # usage frequency, co-activation, precedence graph
../.venv/bin/python build_store.py       # expert store on SSD (6.4 GB)
../.venv/bin/python bench.py --round 2   # real engine
cd ..

# Qwen3-30B-A3B (17 GB): the model that does not fit in RAM
.venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('mlx-community/Qwen3-30B-A3B-4bit', local_dir='models/qwen3-30b-mlx')"
cd sgbd
SGBD_MODEL=qwen3 ../.venv/bin/python build_store.py --layout natural --no-low   # 16.3 GB
SGBD_MODEL=qwen3 ../.venv/bin/python bench_big.py
```

## Layout

```
make_corpus.py        evaluation corpus (12 prompts: French, English, code, maths)
planner.py            simulation of the cache-aware planner
sgbd/common.py        model loading, corpus, router, lookahead
sgbd/profile.py       expert usage profile and predictor quality
sgbd/build_store.py   expert file + index, co-activation layout, multiple versions
sgbd/engine.py        the engine: Store, BufferPool, prefetch, planner, sessions
sgbd/bench.py         OLMoE benchmark (mechanisms added one at a time)
sgbd/bench_big.py     Qwen3-30B-A3B benchmark
data/                 corpus, profiles and raw results (JSON; labels in French, as run)
```

## License

Code under the MIT license. Models are not included: OLMoE (Allen AI) and Qwen3 (Alibaba) are under the Apache 2.0 license and can be downloaded from Hugging Face.
