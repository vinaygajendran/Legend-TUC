# Legend-TUC
Token Usage Controller - Acts as a request governer. Middleware layer between you model and the api server, regulating how many requests or tokens are allowed per minute or day and how many tokens are consumed ensuring you dont exceed limits, and logging all usage for tracking . 

## FastAPI + Groq (Llama 8B) server

### Setup
- **Install deps**:

```bash
cd "C:\Users\Vinay P\Documents\code\Legend-TUC"
python -m pip install -r requirements.txt
```

- **Set env vars**:
  - Copy `env.example` to your own env file or set variables in your shell.
  - **Required**: `GROQ_API_KEY`
  - **Default model**: `GROQ_MODEL=llama-3.1-8b-instant` (server will auto-select a valid Llama 8B model if your configured one isn’t available)

### Per-model quotas (RPM/RPD/TPM/TPD)
Edit `model_limits.json` to match Groq’s quota table for each model id you use (example included for `llama-3.1-8b-instant`).

### CSV usage log (simple “logging DB”)
Legend-TUC appends one row per `/chat` request to `LEGEND_USAGE_LOG_FILE` (default: `legend_usage.csv`).

Columns:
- `ts_iso,event,request_id,client_id,model_id,path,status_code,latency_ms,prompt_tokens,completion_tokens,total_tokens,error_code,error_message,remote_ip`

### Run

```bash
cd "C:\Users\Vinay P\Documents\code\Legend-TUC"
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

On startup you’ll see:
- **LEGEND-TUC ONLINE**
- **Connected to groq**
- **Model - LLama 8B**
- **Ready to accept requests.**

### Endpoints
- **GET** `/health`
- **GET** `/limits` (optionally send `X-Client-Id` header)
- **GET** `/models` (shows Groq model ids discovered at startup)
- **GET** `/model-limits` (shows loaded quota config)
- **POST** `/chat`

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/chat" ^
  -H "Content-Type: application/json" ^
  -H "X-Client-Id: demo" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello from Legend-TUC\"}]}"
```