# llama-cpp-skill

> Deployment scripts, skill reference, and integration examples for **llama.cpp** + **TurboQuant.cpp** + **Qwen3.5**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-latest-blue)](https://github.com/ggml-org/llama.cpp)
[![TurboQuant.cpp](https://img.shields.io/badge/TurboQuant.cpp-ICLR%202026-green)](https://github.com/quantumaikr/TurboQuant.cpp)
[![Qwen3.5](https://img.shields.io/badge/Qwen3.5-Apache%202.0-orange)](https://github.com/QwenLM/Qwen3.5)

---

## What is this?

This repository provides:

- **`SKILL.md`** — Comprehensive reference for llama.cpp, TurboQuant.cpp, and Qwen3.5
- **`scripts/linux/`** — Bash deployment scripts (install, download, start, stop, uninstall, TurboQuant, manager)
- **`scripts/windows/`** — Windows .bat equivalents (all English)
- **`examples/`** — C++ integration examples combining llama.cpp + TurboQuant KV compression
- **`USAGE.md`** — Quick operations guide (bilingual)

---

## Quick Start (3 commands)

### Linux

```bash
git clone https://github.com/luckyegg168/llama-cpp-skill.git
cd llama-cpp-skill
bash scripts/linux/install.sh && bash scripts/linux/download-models.sh && bash scripts/linux/start.sh
```

### Windows

```bat
git clone https://github.com/luckyegg168/llama-cpp-skill.git
cd llama-cpp-skill
scripts\windows\install.bat
```

---

## Technology Stack

| Component | Description | License |
|-----------|-------------|---------|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | C/C++ LLM inference engine, GGUF format, OpenAI-compatible server | MIT |
| [TurboQuant.cpp](https://github.com/quantumaikr/TurboQuant.cpp) | ICLR 2026 — RHT+Lloyd-Max+QJL KV cache compression, 1-bit K = 4.9× | Apache-2.0 |
| [Qwen3.5](https://github.com/QwenLM/Qwen3.5) | 0.8B–397B MoE, 201 languages, DeltaNet hybrid architecture | Apache-2.0 |

---

## Hardware Requirements

| Model | Min VRAM | Recommended |
|-------|----------|-------------|
| Qwen3.5-0.5B Q4 | CPU (4 GB RAM) | Any |
| Qwen3.5-1.7B Q4 | CPU (6 GB RAM) | 4 GB GPU |
| Qwen3.5-4B Q4 | 4 GB GPU | 6 GB GPU |
| Qwen3.5-7B Q4 | 6 GB GPU | 8 GB GPU |
| Qwen3.5-14B Q4 | 10 GB GPU | 16 GB GPU |
| TurboQuant 1-bit KV | −60% VRAM vs full cache | GeForce 3090+ |

---

## TurboQuant KV Compression

TurboQuant.cpp achieves **4.9× KV cache compression** with near-zero quality loss:

| Config | Compression | PPL Δ |
|--------|-------------|-------|
| FP16 baseline | 1× | — |
| 4-bit KV | 4× | +0.01% |
| 1-bit K + Q4 V | 4.9× | +0.03% |
| 1-bit KV | 16× | +0.11% |

This enables running **32K context in ~885 MB** on Qwen3.5-7B.

```bash
# Convert any GGUF model for TurboQuant compression:
bash scripts/linux/turboquant-model.sh convert ~/.local/llama-turbo/models/qwen3.5-7b-q4.gguf
```

---

## File Structure

```
llama-cpp-skill/
├── SKILL.md               # Reference skill for AI agents
├── USAGE.md               # Quick operations guide
├── README.md              # This file
├── scripts/
│   ├── linux/
│   │   ├── install.sh         # Install llama.cpp + TurboQuant
│   │   ├── download-models.sh # Download Qwen3.5 / Gemma3 models
│   │   ├── start.sh           # Start llama-server
│   │   ├── stop.sh            # Stop server
│   │   ├── uninstall.sh       # Uninstall
│   │   ├── turboquant-model.sh# TurboQuant conversion/analysis
│   │   └── manager.sh         # Interactive dashboard
│   └── windows/
│       ├── install.bat
│       ├── download-models.bat
│       ├── start.bat
│       ├── stop.bat
│       ├── uninstall.bat
│       ├── turboquant-model.bat
│       └── manager.bat
└── examples/
    └── turboquant_llama_integration.cpp  # C++ integration example
```

---

## License

MIT — See [LICENSE](LICENSE)
