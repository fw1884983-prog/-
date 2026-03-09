# 后端启动说明（FastAPI + GPT-4o）

## 1) 安装依赖

在 `backend/` 目录执行：

```bash
pip install -r requirements.txt
```

## 2) 配置 OpenAI Key

你可以把 Key 放在项目根目录的 `.env` 文件里（推荐），或设置系统环境变量 `OPENAI_API_KEY`。

### 方式 A：使用 `.env`（推荐）

在项目根目录创建/编辑 `.env`：

```env
OPENAI_API_KEY=你的key
```

`.env` 已在 `.gitignore` 中默认忽略，避免误提交。

### Windows PowerShell（当前窗口生效）

```powershell
$env:OPENAI_API_KEY="你的key"
```

### Windows（永久写入用户环境变量）

```powershell
setx OPENAI_API_KEY "你的key"
```

设置后重新打开终端再运行。

## 3) 启动服务

```bash
uvicorn main:app --reload --port 8000
```

## 4) 接口说明

- `POST /analyze_emotion`：上传音频片段，调用 GPT-4o 输出情绪（`EmotionInfo` + `confidence`）
- `POST /recommend_place`：输入 `emotion_id` + `city` + `count`，GPT-4o 从 `data/demo_places.json` 里挑地点并生成“联觉感”推荐语（覆盖 place.description）

