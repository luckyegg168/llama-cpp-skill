# llama.cpp + TurboQuant.cpp + Qwen3.5 Skill

## Overview

Complete reference skill for running local LLMs with **llama.cpp** (C++ inference engine), **TurboQuant.cpp** (advanced KV cache compression), and **Qwen3.5** (Alibaba's state-of-the-art multimodal LLM series). Use when:

- Setting up local LLM inference (CPU/GPU)
- Quantizing models (GGUF, TQM format)
- Deploying OpenAI-compatible API servers
- Compressing KV cache to 4.9–7.1× for long-context tasks
- Running Qwen3.5 (0.8B to 397B-A17B) locally
- Integrating TurboQuant's unbiased KV quantization into llama.cpp pipelines

---

## 1. llama.cpp

### 1.1 Description

**llama.cpp** (ggml-org/llama.cpp) is the primary C/C++ LLM inference engine. 101k+ stars, MIT license, 5,000+ releases.

- **Pure C/C++** — no Python runtime required at inference time
- **First-class Apple Silicon** — ARM NEON, Accelerate, Metal
- **x86**: AVX, AVX2, AVX512, AMX
- **RISC-V**: RVV, ZVFH, ZFH
- **Quantization**: 1.5-bit to 8-bit integer (IQ1, IQ2, Q2–Q8, K-quants)
- **CUDA** custom kernels — NVIDIA GPU acceleration
- **AMD GPU** via HIP; Moore Threads via MUSA
- **Vulkan + SYCL** backend support
- **CPU+GPU hybrid** for models exceeding VRAM
- **OpenAI-compatible REST API** (llama-server)
- **Multimodal support** in llama-server (images + text)
- **WebUI** built-in for llama-server
- **FIM completions** via VS Code / Vim plugins
- Apache 2.0 + MIT licensed

### 1.2 Supported Backends

| Backend | Hardware |
|---------|----------|
| Metal | Apple Silicon |
| BLAS / BLIS | All CPU |
| SYCL | Intel + NVIDIA GPU |
| OpenVINO | Intel CPU/GPU/NPU |
| MUSA | Moore Threads GPU |
| CUDA | NVIDIA GPU |
| HIP | AMD GPU |
| ZenDNN | AMD CPU |
| Vulkan | Cross-platform GPU |
| CANN | Ascend NPU |
| OpenCL | Adreno GPU (Snapdragon) |
| IBM zDNN | IBM Z / LinuxONE |
| WebGPU | (In Progress) all |
| RPC | Distributed inference |
| Hexagon | Snapdragon DSP |

### 1.3 Installation

```bash
# Homebrew (macOS/Linux)
brew install llama.cpp

# winget (Windows)
winget install ggml-org.llama.cpp

# Docker
docker pull ghcr.io/ggml-org/llama.cpp:latest

# From source (Linux)
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)

# From source with CUDA
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)

# From source with Metal (macOS)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --config Release -j$(nproc)
```

### 1.4 Core CLI Tools

#### llama-cli
```bash
# Basic inference from local model
llama-cli -m model.gguf -p "Hello, who are you?"

# Download and run from Hugging Face directly
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF

# Interactive conversation mode
llama-cli -m model.gguf -cnv --chat-template chatml

# With GPU layers
llama-cli -m model.gguf -ngl 35 -p "explain quantum computing"

# Context length control
llama-cli -m model.gguf -c 8192 -p "summarize: ..."
```

#### llama-server (OpenAI-compatible REST API)
```bash
# Start server on port 8080
llama-server -m model.gguf --port 8080

# Download + serve from HuggingFace
llama-server -hf ggml-org/gemma-3-1b-it-GGUF

# With GPU offloading + multi-user parallel decoding
llama-server -m model.gguf -ngl 40 --parallel 4

# Speculative decoding with draft model
llama-server -m large_model.gguf --draft-model small_model.gguf

# Embedding server
llama-server -m embedding_model.gguf --embedding

# Reranking server
llama-server -m rerank_model.gguf --reranking
```

API endpoints:
- `http://localhost:8080/` — WebUI
- `http://localhost:8080/v1/chat/completions` — OpenAI chat
- `http://localhost:8080/v1/completions` — OpenAI completion
- `http://localhost:8080/v1/embeddings` — Embeddings

#### llama-bench
```bash
# Benchmark model performance
llama-bench -m model.gguf

# Custom benchmark params
llama-bench -m model.gguf -p 512 -n 128 -r 3
```

#### llama-perplexity
```bash
# Measure perplexity
llama-perplexity -m model.gguf -f dataset.txt

# KL divergence
llama-perplexity -m model.gguf -f dataset.txt --kl-divergence
```

### 1.5 Model Acquisition & Quantization

```bash
# Direct HF download with specific quantization
llama-cli -hf bartowski/Qwen3.5-35B-A3B-GGUF:Q4_K_M

# Convert HuggingFace model to GGUF
python convert_hf_to_gguf.py /path/to/hf_model --outfile model.gguf --outtype q8_0

# Quantize GGUF to different precision
llama-quantize model_f16.gguf model_q4_k_m.gguf Q4_K_M
llama-quantize model_f16.gguf model_q2_k.gguf Q2_K
llama-quantize model_f16.gguf model_iq2_xxs.gguf IQ2_XXS

# Convert LoRA to GGUF
python convert_lora_to_gguf.py --base model.gguf lora_weights/ --outfile lora.gguf
```

#### Quantization Types

| Type | Bits | Size Reduction | Quality |
|------|------|----------------|---------|
| Q8_0 | 8-bit | ~50% | Near-lossless |
| Q6_K | 6-bit | ~62% | Excellent |
| Q5_K_M | 5-bit | ~69% | Very good |
| Q4_K_M | 4-bit | ~75% | Good (recommended) |
| Q3_K_M | 3-bit | ~81% | Moderate |
| Q2_K | 2-bit | ~88% | Reduced quality |
| IQ2_XXS | ~2.06-bit | ~87% | Extreme, imatrix-based |
| IQ1_M | ~1.75-bit | ~91% | Minimum viable |

### 1.6 Python Usage (llama-cpp-python)

```python
from llama_cpp import Llama

# Load model
llm = Llama(
    model_path="model.gguf",
    n_ctx=4096,          # Context window
    n_gpu_layers=35,     # Layers to offload to GPU
    n_threads=8,
    verbose=False
)

# Simple completion
output = llm("Q: What is 2+2? A:", max_tokens=32)
print(output["choices"][0]["text"])

# Chat completion (OpenAI-compatible)
response = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7,
    max_tokens=512
)
print(response["choices"][0]["message"]["content"])

# Streaming
for chunk in llm.create_chat_completion(
    messages=[{"role": "user", "content": "Count to 5"}],
    stream=True
):
    delta = chunk["choices"][0]["delta"]
    if "content" in delta:
        print(delta["content"], end="", flush=True)

# Embeddings
embedding = llm.create_embedding("Hello world")
```

---

## 2. TurboQuant.cpp

### 2.1 Description

**TurboQuant.cpp** (quantumaikr/TurboQuant.cpp) is a standalone C inference engine implementing the TurboQuant algorithm (ICLR 2026). Zero external dependencies, 20,000+ lines C/C++. Apache-2.0 license.

**Core innovation**: RHT (Randomized Hadamard Transform) + Lloyd-Max codebook + QJL (Quantized Johnson-Lindenstrauss) residual correction provides **provably unbiased** inner product estimation for KV cache attention — unlike llama.cpp's uniform min-max quantization.

### 2.2 Key Features

- **12 KV quantization types** — 1-bit to Q8 keys/values
- **1-bit K + Q4 V = 4.9× compression** with only +0.03% PPL degradation
- **1-bit K + Q2 V = 7.1× compression** (more aggressive)
- **32K context**: 4,352 MB FP16 → 885 MB with 1-bit K + Q4 V
- **Supports GGUF** directly (Q8_0, Q4_K_M, IQ2_XXS verified)
- **NOT a llama.cpp fork** — fully independent engine
- **Information-theoretically optimal** codebook (Lloyd-Max, certified)
- **Perplexity verified**: Gemma 4B PPL = 35.99 (FP16) vs 36.00 (1-bit K + Q4 V)

### 2.3 Supported Models

| Model | Params | Format | Speed | 1-bit K ✓ |
|-------|--------|--------|-------|-----------|
| Qwen3.5-35B-A3B | 35B (3B active) | GGUF IQ2_XXS | ~1.0 tok/s | ✓ byte-identical |
| Gemma 3 4B | 4B | TQM | 20.2 tok/s | ✓ all KV types |
| Qwen3.5-0.8B | 752M | TQM/GGUF | 80.1 tok/s | ✓ all KV types |
| Gemma 3 270M | 270M | TQM | 176 tok/s | ✓ all KV types |

**Architectures**: Gemma 3 (sliding window, GeGLU), Qwen3.5 (DeltaNet hybrid), Qwen2-MoE (top-K routing, shared expert).

### 2.4 GPU Backends

| Backend | Hardware | Status | Lines |
|---------|----------|--------|-------|
| CUDA | NVIDIA | Production | 1,919 |
| Metal | Apple Silicon | Production | 1,494 |
| Vulkan | AMD + cross-platform | New | 2,317 |
| ROCm/HIP | AMD ROCm | New | 2,174 |
| NEON | ARM CPU | Production | 980 |
| AVX2 | x86 CPU | Expanded | 638 |

### 2.5 Installation & Build

```bash
# Clone
git clone https://github.com/quantumaikr/TurboQuant.cpp
cd TurboQuant.cpp

# Basic CPU build
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTQ_BUILD_TESTS=ON
cmake --build build -j$(nproc)

# Run tests (31/31 should pass)
ctest --test-dir build

# CUDA (NVIDIA)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTQ_BUILD_CUDA=ON
cmake --build build -j$(nproc)

# Metal (Apple Silicon)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTQ_BUILD_METAL=ON
cmake --build build -j$(nproc)

# Vulkan (AMD / cross-platform)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTQ_BUILD_VULKAN=ON
cmake --build build -j$(nproc)

# ROCm (AMD native)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTQ_BUILD_ROCM=ON
cmake --build build -j$(nproc)
```

### 2.6 KV Compression Usage

```bash
# 1-bit keys + Q4 values (4.9× compression, +0.03% PPL)
./build/tq_run model.tqm -p "Hello" -k turbo_kv_1b -v q4

# 1-bit keys + Q2 values (7.1× compression, +17.3% PPL)
./build/tq_run model.tqm -p "Hello" -k turbo_kv_1b -v q2

# 3-bit keys + FP16 values
./build/tq_run model.tqm -p "Hello" -k turbo_kv_3b

# Show memory statistics
./build/tq_run model.tqm -p "Hello" -M

# Run with GGUF model directly
./build/tq_run model.gguf -p "Hello" -k turbo_kv_1b -v q4
```

#### KV Compression Table

| Config | Memory | Compression | PPL Delta |
|--------|--------|-------------|-----------|
| FP16 K+V | 136.00 KB | 1.0× | reference |
| 1-bit K + FP16 V | 74.38 KB | 1.8× | +0.00% |
| 1-bit K + Q4 V | 27.62 KB | 4.9× | +0.03% |
| 1-bit K + Q2 V | 19.12 KB | 7.1× | +17.3% |

### 2.7 Analysis Tools

```bash
# Perplexity measurement
./build/tq_run model --ppl input.txt -k turbo_kv_1b -v q4

# Per-layer bit allocation recommendation
./build/tq_run model --recommend -k turbo_kv_1b -p "text"

# Codebook calibration (49.7% MSE improvement)
./build/tq_run model --calibrate -k turbo_kv_1b -p "text"

# Activation distribution profiling
./build/tq_run model --profile-kv -k turbo_kv_1b -p "text"

# Attention entropy analysis
./build/tq_run model --attn-entropy -k turbo_kv_1b -p "text"

# Full automated profiling pipeline
bash bench/auto_profile.sh model
```

### 2.8 The Algorithm

```
Keys:   key → L2 normalize → RHT → Lloyd-Max codebook (b-1 bits) → QJL signs (1 bit)
        1-bit: signs only → attention via XOR + popcount (1.2 ns/key)

Values: value → per-block Q4 or Q2 quantization → fused accumulation from packed nibbles
```

**Key metrics**:
- RHT overhead: 147 ns per 128-dim vector (NEON-vectorized)
- 1-bit attention: 1.2 ns/key
- Attention cosine (1-bit): 0.634 = 2/π theoretical limit
- Lloyd-Max codebook MSE: within 1.18× of information-theoretic optimal

### 2.9 Python Bindings

```python
# TurboQuant Python bindings
import turboquant as tq

# Load model
model = tq.load("model.tqm")

# Run inference with KV compression
output = model.generate(
    prompt="Hello, how are you?",
    kv_key_bits=1,    # 1-bit keys
    kv_val_bits=4,    # Q4 values
    max_tokens=256
)
print(output)
```

---

## 3. Qwen3.5

### 3.1 Overview

**Qwen3.5** (QwenLM/Qwen3.5) is Alibaba Cloud's next-generation multimodal LLM series. Apache-2.0.

**Key innovations**:
- **Unified Vision-Language**: Early fusion training, cross-generational parity with Qwen3
- **Hybrid Architecture**: Gated Delta Networks + sparse MoE
- **Scalable RL**: Million-agent environment training
- **201 languages & dialects** supported
- **Near-100% multimodal training efficiency**
- **DeltaNet hybrid attention** for linear-time recurrent inference

### 3.2 Model Sizes

| Model | Params | Type | Release |
|-------|--------|------|---------|
| Qwen3.5-397B-A17B | 397B (17B active) | MoE | 2026-02-16 |
| Qwen3.5-122B-A10B | 122B (10B active) | MoE | 2026-02-24 |
| Qwen3.5-35B-A3B | 35B (3B active) | MoE | 2026-02-24 |
| Qwen3.5-27B | 27B | Dense | 2026-02-24 |
| Qwen3.5-9B | 9B | Dense | 2026-03-02 |
| Qwen3.5-4B | 4B | Dense | 2026-03-02 |
| Qwen3.5-2B | 2B | Dense | 2026-03-02 |
| Qwen3.5-0.8B | 752M | Dense | 2026-03-02 |

### 3.3 Running with llama.cpp

```bash
# Download Qwen3.5 GGUF from Hugging Face and run
llama-cli -hf bartowski/Qwen3.5-0.8B-Instruct-GGUF:Q4_K_M

# Start OpenAI-compatible server
llama-server -hf bartowski/Qwen3.5-35B-A3B-GGUF:IQ2_XXS --port 8080 -ngl 40

# With specific context length
llama-server -m Qwen3.5-35B-A3B-IQ2_XXS.gguf -c 32768 --port 8080
```

### 3.4 Running with vLLM / SGLang

```bash
# vLLM
vllm serve Qwen/Qwen3.5-35B-A3B --port 8000 \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --reasoning-parser qwen3

# SGLang
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.5-35B-A3B \
  --port 8000 --tp-size 4 \
  --context-length 262144 \
  --reasoning-parser qwen3
```

### 3.5 Python (Transformers)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3.5-4B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto"
)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain DeltaNet attention."}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True))
```

---

## 4. TurboQuant.cpp + llama.cpp Integration

### 4.1 Hybrid Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Hybrid Inference Stack                     │
├─────────────────────────────────────────────────────────────┤
│  llama-server (OpenAI API) ←─── client requests             │
│       ↓                                                      │
│  llama.cpp core inference (matmul, MLP, sampling)            │
│       ↓                                                      │
│  TurboQuant KV Hook (RHT + Lloyd-Max + QJL)                  │
│    ├─ Key path:   FP16 → L2-norm → RHT → 1-bit sign         │
│    └─ Value path: FP16 → Q4 block quant → packed nibbles     │
│       ↓                                                      │
│  Compressed KV Cache (4.9× smaller)                          │
│       ↓                                                      │
│  Attention: XOR + popcount (keys) + nibble dequant (values)  │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Integration Strategy

The integration connects llama.cpp's KV cache management hooks with TurboQuant's compression kernels:

1. **Pre-quantize keys**: Before storing to KV cache, apply RHT + Lloyd-Max → 1-bit
2. **Pre-quantize values**: Apply per-block Q4 min-max packing
3. **Fused attention**: Use `XOR + popcount` for 1-bit key attention; fused dequant-matmul for Q4 values
4. **Context extension**: 32K context fits in 885 MB vs 4,352 MB FP16

See `examples/turboquant_llama_integration.cpp` for full implementation.

---

## 5. Common Patterns

### 5.1 Long-Context Serving (32K+)

```bash
# Without TurboQuant: 32K context = 4,352 MB
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -c 32768 --port 8080

# With TurboQuant integration: 32K context = 885 MB (4.9×)
./build/tq_run Qwen3.5-4B.tqm -c 32768 -k turbo_kv_1b -v q4 --server --port 8080
```

### 5.2 Multi-User Parallel Decoding

```bash
llama-server -m model.gguf \
  --parallel 8 \
  --cont-batching \
  --ctx-size 32768 \
  --port 8080
```

### 5.3 Quantization Pipeline

```bash
# 1. Download HF model
huggingface-cli download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B

# 2. Convert to GGUF F16
python convert_hf_to_gguf.py ./Qwen3.5-4B --outfile qwen3.5-4b-f16.gguf

# 3. Quantize to Q4_K_M
./build/bin/llama-quantize qwen3.5-4b-f16.gguf qwen3.5-4b-q4km.gguf Q4_K_M

# 4. (Optional) Apply TurboQuant KV compression at inference time
./build/tq_run qwen3.5-4b-q4km.gguf -k turbo_kv_1b -v q4 --server
```

### 5.4 OpenAI Client Usage

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed"  # llama-server ignores API key by default
)

response = client.chat.completions.create(
    model="local-model",
    messages=[
        {"role": "system", "content": "You are Qwen3.5, a helpful assistant."},
        {"role": "user", "content": "What is TurboQuant?"}
    ],
    temperature=0.7,
    max_tokens=512
)
print(response.choices[0].message.content)
```

---

## 6. Hardware Requirements

| Use Case | RAM | VRAM | Recommended Model |
|----------|-----|------|-------------------|
| Laptop (8GB RAM) | 8 GB | — | Qwen3.5-0.8B Q4_K_M |
| Desktop (16GB) | 16 GB | — | Qwen3.5-4B Q4_K_M |
| Gaming GPU (8GB VRAM) | 16 GB | 8 GB | Qwen3.5-9B Q4_K_M |
| Workstation (24GB VRAM) | 32 GB | 24 GB | Qwen3.5-27B Q4_K_M |
| Mac M3 (16GB unified) | 16 GB | shared | Qwen3.5-35B-A3B IQ2_XXS |
| Server (2× A100 80GB) | 128 GB | 160 GB | Qwen3.5-122B-A10B Q4_K_M |

**TurboQuant enables**: Qwen3.5-35B MoE (IQ2_XXS, 9.9 GB) on 16 GB Mac Air M3 with RSS ~4.7 GB via mmap.

---

## 7. Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `CUDA out of memory` | Too many GPU layers | Reduce `-ngl` value |
| Slow inference on CPU | No BLAS | Install OpenBLAS, rebuild with `-DGGML_BLAS=ON` |
| Garbled output with IQ2 | DeltaNet layers need Q8_0+ | Use Q8_0 for recurrent layers |
| Low attention cosine with 1-bit | Expected at 0.634 | Use 3-bit (`-k turbo_kv_3b`) for 0.918 cosine |
| llama-server crashes on large context | Insufficient RAM | Enable TurboQuant KV compression |
| GGUF conversion fails | Unsupported architecture | Check `convert_hf_to_gguf.py --help` |

---

## 8. References

- [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp) — MIT license
- [TurboQuant.cpp GitHub](https://github.com/quantumaikr/TurboQuant.cpp) — Apache-2.0
- [Qwen3.5 GitHub](https://github.com/QwenLM/Qwen3.5) — Apache-2.0
- [TurboQuant Paper (ICLR 2026)](https://arxiv.org/abs/2504.19874) — Online Vector Quantization with Near-optimal Distortion Rate
- [QJL Paper (AAAI 2025)](https://arxiv.org/abs/2406.03482) — 1-bit Quantized JL Transform
- [PolarQuant Paper (AISTATS 2026)](https://arxiv.org/abs/2502.02617) — Polar Coordinate Quantization
- [Hugging Face GGUF Models](https://huggingface.co/models?library=gguf&sort=trending)
- [GGUF-my-repo Space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) — Online quantization tool
