# Quick Usage Guide / 快速操作說明

## Linux

### 1. Install / 安裝

```bash
chmod +x scripts/linux/*.sh
bash scripts/linux/install.sh
source ~/.bashrc
```

### 2. Download a Model / 下載模型

```bash
# Interactive menu / 互動式選單
bash scripts/linux/download-models.sh

# Or download specific model / 或下載特定模型
MODEL_CHOICE=1 bash scripts/linux/download-models.sh
```

### 3. Start the Server / 啟動伺服器

```bash
bash scripts/linux/start.sh
# WebUI: http://localhost:8080
# API : http://localhost:8080/v1
```

Custom port / 自訂 port：
```bash
PORT=9000 MODEL=/path/to/model.gguf bash scripts/linux/start.sh
```

### 4. Test the API / 測試 API

```bash
# Chat completion
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello!"}]}'

# Python OpenAI client
python3 - <<'EOF'
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="na")
resp = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
print(resp.choices[0].message.content)
EOF
```

### 5. TurboQuant KV Compression / KV 壓縮

```bash
# Convert model to 1-bit K + Q4 V (4.9× compression)
bash scripts/linux/turboquant-model.sh convert /path/to/model.gguf

# Analyze compression tradeoffs
bash scripts/linux/turboquant-model.sh benchmark /path/to/model.gguf

# Get recommended settings for your GPU
bash scripts/linux/turboquant-model.sh recommend /path/to/model.gguf
```

### 6. Manager Dashboard / 管理儀表板

```bash
bash scripts/linux/manager.sh
```

### 7. Stop Server / 停止伺服器

```bash
bash scripts/linux/stop.sh
```

---

## Windows

### 1. Install

```bat
scripts\windows\install.bat
```

### 2. Download Model

```bat
scripts\windows\download-models.bat
```

### 3. Start / Stop Server

```bat
scripts\windows\start.bat
scripts\windows\stop.bat
```

### 4. Test API

```powershell
Invoke-WebRequest -Uri http://localhost:8080/v1/chat/completions `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"model":"local","messages":[{"role":"user","content":"Hello!"}]}'
```

### 5. TurboQuant

```bat
scripts\windows\turboquant-model.bat convert
scripts\windows\turboquant-model.bat benchmark
```

### 6. Manager

```bat
scripts\windows\manager.bat
```

---

## Environment Variables / 環境變數

| Variable | Default | Description |
|----------|---------|-------------|
| `INSTALL_DIR` | `~/.local/llama-turbo` | Installation directory |
| `MODELS_DIR` | `$INSTALL_DIR/models` | Models directory |
| `PORT` | `8080` | Server port |
| `HOST` | `127.0.0.1` | Server bind host |
| `N_GPU_LAYERS` | `99` | Layers offloaded to GPU (0=CPU) |
| `CTX_SIZE` | `8192` | Context window size |
| `KV_BITS` | `1` | TurboQuant KV bits (1/2/4/8) |
| `HF_TOKEN` | _(none)_ | HuggingFace access token for gated models |

---

## Common Flags Cheatsheet / 常用參數速查

```bash
# CPU-only mode
N_GPU_LAYERS=0 bash scripts/linux/start.sh

# Larger context
CTX_SIZE=32768 bash scripts/linux/start.sh

# Allow external connections
HOST=0.0.0.0 bash scripts/linux/start.sh

# Use TurboQuant compressed model
MODEL=~/.local/llama-turbo/models/my_model_tq_k1.gguf bash scripts/linux/start.sh
```

---

## Troubleshooting / 疑難排解

| Problem | Solution |
|---------|----------|
| `llama-server not found` | Re-run `install.sh` and `source ~/.bashrc` |
| CUDA out of memory | Set `N_GPU_LAYERS=20` (fewer GPU layers) |
| Server won't start | Check log: `cat /tmp/llama-server.log` |
| Download fails | Set `HF_TOKEN=your_token` before running download script |
| TQ convert fails | Ensure `tq_run` is in PATH; check `TQ_DIR/build/src/tq_run` |
