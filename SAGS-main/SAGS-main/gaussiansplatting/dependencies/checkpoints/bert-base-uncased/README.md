# bert-base-uncased（本地模型目录）

GroundingDINO 的文本编码器从这里加载，**不需要访问 HuggingFace**。

## 内容

- 已随仓库提交（小文件）：`config.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.txt`、`special_tokens_map.json`
- **未入库**（约 420 MB，超 GitHub 单文件上限，见 `.gitignore` 的 `*.safetensors`）：`model.safetensors`

## 填充 model.safetensors（二选一）

```powershell
# 方式 A：走 hf-mirror.com 镜像自动下载填充（setup_sags.ps1 第 5 步已内置）
$env:HF_ENDPOINT = `https://hf-mirror.com`
.venv`\`Scripts`\`python.exe -c `import os; from transformers import AutoTokenizer, BertModel; d=r'SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased'; os.makedirs(d, exist_ok=True); AutoTokenizer.from_pretrained('bert-base-uncased').save_pretrained(d); BertModel.from_pretrained('bert-base-uncased').save_pretrained(d)`

# 方式 B（离线现场推荐）：从已配置好的机器整体拷贝本目录
Copy-Item -Recurse `源机`/SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased .`\`SAGS-main`\`SAGS-main`\`gaussiansplatting`\`dependencies`\`checkpoints`\`
```

## 加载机制

`groundingdino/config/GroundingDINO_SwinT_OGC.py` 的 `text_encoder_type` 指向本目录的仓库相对路径；`groundingdino/util/get_tokenlizer.py` 的 `_local_text_encoder()` 自动锚定仓库根解析为绝对路径（找不到本地目录时回退 HuggingFace 下载）。