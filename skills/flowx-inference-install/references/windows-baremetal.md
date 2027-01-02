# Windows 裸机推理服务运维手册（1080 / 任何 Windows 直跑 uvicorn 的机器）

> 2026-12-28 在用户 cheny 的家庭机（100.123.186.100，GTX 1080 8GB，Windows 22 裸机直跑 uvicorn）实战沉淀。
> 适用：**没有 Docker、没有 WSL2 转发、Windows 上直接 `python -m uvicorn app.main:app` 起服务** 的部署形态。

---

## 0. 形态识别（先确认再动手）

```bash
ssh -o StrictHostKeyChecking=no cheny@100.123.186.100 \
  "wmic process where \"name like '%python%'\" get ProcessId,CommandLine /format:list"
```

裸机特征：`D:\Sofeware\miniconda3\envs\<env>\python.exe -u -m uvicorn app.main:app --host 0.0.0.0 --port 8101`，
**没有 docker / wsl / 端口转发层** → 服务只监听本机 8101（容器时代的 8100 映射不再存在）。

关键路径：
| 用途 | 路径 |
|---|---|
| 代码/工作目录 | uvicorn 的 cwd（含 `app/` 包，Windows 上用 `dir /b /ad /s D:\...\app` 定位） |
| 模型根 | `D:\flowx-data\models`（旧容器 bind mount 同路径） |
| 插件目录 | `D:\flowx-data\models\plugins.d`（裸机下由节点 `ensure_plugin` 自注册） |

服务 token：从任意历史执行的快照里挖 —— `flowx-studio execution yaml --id <E> | grep service_token` 的 `Param.service_token`。

---

## 1. 🔴 头号坑：并发节点请求互相拖死 → 工作流必须串行化

### 症状
- 节点随机失败：`Ensure` / `EmptyLatent` / `LoadCheckpoint` / `EncodePos` → `step run failed: command exited with code 1`
- 节点 stdout 真因（要看 execution logs，不是 nodes 摘要）：
  ```
  RuntimeError: GET http://<host>:8101/ops failed: timed out
  RuntimeError: POST http://<host>:8101/leases/acquire failed: timed out
  ```
- 同时 `curl /health` 也时通时断（20~30s 超时）

### 根因
裸机 Windows 的 uvicorn 是**单进程 event loop**。加载 6.9GB 权重 / GGUF 反量化 / 采样都是**同步重活**，
执行期间 event loop 无法处理其它 HTTP 请求 → 并发节点请求排队 → 节点端 urllib timeout（**硬编码不可调**）→ 集体失败。
`GET /ops`（51KB / 168 算子）是每个节点 `ensure_plugin` 的必经调用，它一超时 = 全链节点一起死。

### ✅ 解法：只改 mermaid 边，把 DAG 串成链（不动节点代码）

```yaml
Graph: |
  flowchart LR
  [*] --> Ensure
  Ensure --> LoadCheckpoint
  LoadCheckpoint --> EmptyLatent
  EmptyLatent --> EncodePos
  EncodePos --> EncodeNeg
  EncodeNeg --> KSampler
  LoadCheckpoint --> KSampler
  KSampler --> VaeDecode
  LoadCheckpoint --> VaeDecode
  VaeDecode --> SaveImage
  SaveImage --> [*]
```

要点：**保留原有数据依赖边**（LoadCheckpoint→KSampler 等），只**补上顺序边**把并列节点首尾相接。

### 配套纪律
1. **一次只跑一个 execution**（并发 `workflow run` 两次 → 两个 Ensure 互杀）
2. `max_resident_models=2`，切模型会 LRU 逐出 → **切模型后首个执行常失败，重跑即可**
3. 服务重启后组件缓存清空（FLUX GGUF unet 54s、SDXL ~3min）
4. 整机挂死时（ping 全断 / SSH banner 超时）只能等用户重启；恢复后**服务端模型对象仍在**，Studio 侧执行判 failed → 重跑

---

## 2. 排障工具优先级（别用错命令）

| 目的 | 命令 | 注意 |
|---|---|---|
| 真实节点状态/错误摘要 | `flowx-studio execution nodes --id E --json` | 输出里的 `nodeName`/`status`/`error` 才是真的 |
| **完整 traceback** | `flowx-studio execution logs --id E --limit 60` | `--limit` 分页；`total=N` 看总数；**这里才有 urllib timeout 真因** |
| 服务是否活 | `curl -H "Authorization: Bearer <tok>" http://<host>:8101/health` | 偶发超时 = event loop 阻塞 |
| GPU 是否在算 | `ssh cheny@<host> "nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv"` | 利用率 100% = 正常在算，别误判卡死 |
| 查卡住的 job | `GET /jobs`（看 status 非 done/failed 的） | |

⚠️ `flowx-studio execution watch` 输出的「运行中节点：无」是 **CLI 显示 bug**，节点其实在跑，不要据此判断死锁。

---

## 3. FLUX 在 8GB 卡上的耗时基线（实测，裸机）

| 阶段 | 耗时 | 说明 |
|---|---|---|
| `flux.unet_load`（GGUF Q4_K_S） | 54s | 低内存路径 `from_single_file + GGUFQuantizationConfig` |
| `flux.dual_clip_load` | 9s | CLIP-L + T5-XXL Q4 |
| `flux.clip_encode` | **11 分钟**（max_seq 128） | T5 只能 CPU 编码（bf16 9.5GB 装不进 8GB 卡）；max_seq 256 → 22 分钟 |
| `flux.sample`（4 步 768×512） | **28 分钟** | 1024×576 约 52 分钟；显存贴顶 7980/8192MB |
| `flux.vae_decode` + `save` | 10s | |

⇒ 预算 **~40 分钟**；**低负载参数**：768×512 + max_seq 128 + steps 4。

---

## 4. 整机挂死的识别与处置

- 判别：ping 100% 丢包 + SSH `Connection timed out during banner exchange` + HTTP `000` → **用户态挂死**，非服务问题
- 期间任何远端操作都无效；**不要反复重试烧时间**
- 恢复后第一件事：`curl /health` 看 `resident_models`（还在 = 服务没重启，模型可复用）
- Windows 宿主机若 Docker 时代还在用：重启后 `docker restart flowx-inference-server`；**裸机形态需让用户重新拉起 uvicorn**（或自己 ssh 拉起，命令见 §0）

---

## 5. compshare 备选机的密码陷阱（2026-12-28 实证）

- `instance show --json --show-sensitive` 的 `Password` 是 **base64**，需解码后使用
- **base64 解出来的密码也可能失效**（迁移/重建后）
- `instance password <id> --password '<含大小写+数字+特殊字符>' --yes` 重置后**必须 stop→start 才生效**
- 用户可能有"不要开机 compshare、用某台固定机器"的偏好 —— **开之前先问**
