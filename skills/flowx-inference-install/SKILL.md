---
name: flowx-inference-install
description: 在新 GPU 机器上安装/升级/迁移 flowx-pixelforge 推理服务（inference-server）。当用户要求在 GPU 机器上部署推理服务、排查安装问题、放置模型权重、重启/管理服务、或在隧道/远程环境下运维推理服务时使用。节点包开发用 flowx-node-dev skill，流水线编排用 flowx-studio skill。
---

# FlowX 推理服务安装

推理服务 = flowx-pixelforge 仓库的 `inference-server/`（FastAPI + diffusers），部署在 GPU 机器上为 FlowX 节点提供算子能力（`/ops` `/op` `/jobs` `/health`）。

**仓库权威文档（细节以它们为准，本 skill 是操作向导）**：
- `inference-server/DEPLOY.md` —— 完整部署文档（环境要求/两栈矩阵/配置项/故障排查）
- `inference-server/install.sh` —— 一键安装脚本（`--help` 查全部参数）
- `inference-server/scripts/detect.sh` —— 显卡分栈检测
- `inference-server/scripts/verify.sh` —— 安装后验证

## 1. 前置判断（先想清楚再动手）

### 显卡分栈（不是一个版本通吃）

CUDA 13.x 移除了 Maxwell/Pascal/Volta 支持，因此**两栈并存，分档只认 compute capability + 驱动版本，不认型号名**：

| 栈 | 显卡 | sm | 驱动要求 | torch/CUDA |
|---|---|---|---|---|
| pascal（旧栈） | GTX 10xx / P4/P40/P100 / V100 | sm_60/61/70 | ≥530（cu121）或 ≥450（cu118 变体） | torch 2.3.x + cu121 |
| modern（新栈） | 20/30/40/50 系（GTX 16xx 是 sm_75 走新栈） | sm_75~sm_120 | ≥580 | torch 2.13 + cu13.2 |

跑 `scripts/detect.sh` 自动判定，不要凭型号名猜。

### 安装模式选择

| 模式 | 适用 | 命令 |
|---|---|---|
| docker（默认） | 生产机、有 docker + nvidia-container-toolkit | `bash install.sh` |
| native | 无 docker 的机器（如 compshare 实例） | `bash install.sh --mode native`（micromamba 自包含 Python + systemd 常驻，不动系统 python） |
| 远程 docker | GPU 在另一台机器 | `bash install.sh --docker-host tcp://<ip>:2375` |

**先空跑**：`bash install.sh --dry-run` 只打印判定结果与将执行的命令，不改动系统。

## 2. 安装与验证

1. `bash install.sh --dry-run` 确认分栈与模式
2. `bash install.sh [--mode native]` 执行（幂等 8 步，可重入；详见 DEPLOY.md §2.0）
3. 放模型（见下节）
4. 验证：`scripts/verify.sh` + `curl -H "Authorization: Bearer <token>" http://<host>:8100/health` 应返回 `{"status":"ok","cuda_available":true,...}`，`GET /ops` 应有核心算子
5. 冒烟链路：最小 load→encode→sample→decode 走一遍（走流水线，不要游离 curl 测试）

服务管理：
- docker 模式：`docker restart <容器>` / `docker logs`
- native 模式：systemd 或 `start-inference.sh`（setsid 后台）；机器上的部署副本记得与仓库同步
- 配置项（环境变量）见 DEPLOY.md §3：`MAX_RESIDENT_MODELS` / `OFFLOAD_MODE` / `INFERENCE_TOKEN` 等

## 3. 模型落位纪律（铁律）

🔴 **任何权重文件（主模型/LoRA/VAE/TE/ControlNet/SAM 等）一律先查 compshare 共享盘 `/model`（50T 只读），有则软链进 models 目录（软链前逐字节比对大小），没有再 hf-mirror 下载。**

- 共享盘按 `HuggingFace/<org>`、`ModelScope/<org>`、`comfyui` 分类；机器关机时用无卡模式开机查（不计 GPU 费）
- `/model` UPFS 是高速网络盘（存储劣化期实测仍 579MB/s，比实例本地盘快得多）——**能软链就不下载**；只有共享盘没有的格式转换产物（如 diffusers 版 Wan-Animate transformer）才放本地盘
- 模型目录约定：`/var/lib/flowx-inference/models/`（`MODELS_DIR`）；服务内常挂 `/models` 软链
- 支持单文件 checkpoint 与 diffusers 目录格式（含 model_index.json 的整个目录拷进 models/）；LoRA 放 `loras/`
- 检查残留软链健康：`find /models /var/lib/flowx-inference/models -type l | while read l; do readlink "$l" | grep -q "^/model/" && echo "$l"; done`
- **模型资产盘点（3090 实例，2026-12-12）**：各模型族就绪状态/软链目标/格式类型/缺失重建清单见 [models-inventory.md](models-inventory.md)。要点：H3 视频+H3-Image+tela+Qwen-Image+工具模型全就绪；**Wan 系列全部丢失需重建**（单文件系可全软链共享盘，Wan-VACE 1.3B diffusers 与 Wan-Animate bf16 transformer 需下载/转换）。
- ⚠️ 共享盘只读不可控（被删/更新会断链，hf-mirror 可兜底重下）

## 4. 服务管理实战纪律

- **job 失败不自动卸载模型**（显存残留）——跑对照实验前先重启服务或用 /leases 接口释放，否则必 OOM
- **改组件加载逻辑 / 装新 pip 包后必须重启进程**（diffusers 对新包的探测在 import 期）；插件热加载 `/admin/plugins` 只覆盖算子层
- **pascal 生产机（docker 容器）不要用 SIGTERM 优雅重启**——进程会卡 D 状态（Windows 挂载卷 IO/CUDA 释放），容器 running 但端口不通、exec 无响应，唯一解是重启 Docker Desktop。要重启就 `docker restart`
- `/model/unload` 遇 lease 保护会 skipped，真正清场只有重启进程
- 插件算子热加载（`/admin/plugins` 上传）即传即生效、免重启——但**只允许节点 ensure_plugin 自注册通道**（见 flowx-node-dev skill 的部署纪律）
- **Windows 裸机形态（无 Docker/WSL）**：单进程 uvicorn 的 event loop 会被同步重活（加载权重/采样）阻塞，**并发节点请求会互相拖死**（`/ops`、`/leases/acquire` 超时 → 节点 exit code 1）→ **慢加载工作流必须把 mermaid Graph 改成串行链**。完整排障手册见 [references/windows-baremetal.md](references/windows-baremetal.md)（含形态识别、串行化模板、FLUX 8GB 耗时基线、整机挂死处置）

## 5. 远程/隧道环境运维（cpolar 等）

推理服务常经隧道暴露，**隧道能力有边界**（实测）：

| 操作 | 可用性 |
|---|---|
| 普通 JSON API（/health /ops /jobs /model/policy） | ✅ 但同步 `/op` 超 ~60s 会断——**长任务必须走 `/jobs` 异步** |
| `/admin/plugins` 插件上传 | ✅（唯一能远程传代码的通道） |
| docker API 读操作（GET version/containers/logs 小 tail） | ✅ |
| docker API 写操作（kill/stop/restart/commit）与流式（archive/exec start） | ❌ 全部超时——**隧道下无法重启容器，只能让用户在宿主机执行** |

- **token 闸门**：`INFERENCE_TOKEN` 为空时 `/admin/*` 一律 404（上传接口=远程代码执行，公网隧道必配 token）；流水线 `service_token` 必须同值否则全 401
- 框架代码（app/*.py）隧道下传不了——应急可用「插件副作用部署」技巧（插件 import 期顶层代码以 root 写 /app，带 marker 防重复+备份+原子写），事后必须由用户在宿主机 docker cp + restart 固化
- SSH 隧道（`ssh -N -L <local>:127.0.0.1:<port>`）比公网隧道稳，能用就用（setsid 起，等 5s 再验证）

## 6. 装机检查清单

- [ ] `detect.sh` 分栈判定符合预期（sm 值 + 驱动版本）
- [ ] `install.sh --dry-run` 输出已过目
- [ ] `/health` 返回 cuda_available=true
- [ ] `/ops` 核心算子在位（checkpoint.load / clip.encode / sample / vae.decode）
- [ ] `INFERENCE_TOKEN` 已配置（公网/隧道暴露时）
- [ ] 模型按铁律落位（先查共享盘）
- [ ] 最小冒烟链路通过（走流水线）
- [ ] 第三方租赁机器（compshare 等）：数据不留机、长任务可断点续跑、**验证完按铁律关机止费**

## 7. 节点/算子开发常见坑 checklist（2026-12-03 实证，第一章项目沉淀）

服务端算子（server_op.py）与节点包（flowx.json + main.py）开发后、import 之前逐条自查：

1. **params 声明完整性**：main.py 里每个 `param("xxx")` 读取的参数，都必须在 flowx.json
   的 `parameters` 里声明——引擎对「引用未声明参数」的节点**直接拒绝展开**
   （`config.params references undeclared parameter "xxx"`），执行 0ms 失败。
   特别注意**惯例参数**：`service_url_host`（画布可达地址）——本地 IO 类节点也常需要，
   漏声明 = 上游传了就炸。
2. **param() 裸名回退撞车系统环境变量**：`flowx_client.param()` 的匹配链是
   `VIBE_X → FLOWX_PARAM_X → X`（裸名大写）。参数名撞系统环境变量会拿到系统值：
   实证 `param("path")` 拿到了 shell 的 `PATH`（ffmpeg `-i $PATH` 报错）。
   **参数名避开 PATH/HOME/USER/TERM/SHELL/LANG 等**；或跳过裸名回退直接
   `os.environ.get("FLOWX_PARAM_PATH", "")`。
3. **executor 必须显式声明**：不写 `executor` 的节点默认走 docker 执行器——
   本地 CLI/文件 IO 类节点在 docker daemon 不可达的环境全灭（实测 inference-op
   默认 docker 探测超时全灭）。本地节点一律写：
   `"executor": {"supportedTypes": ["local"], "preferredType": "local"}`。
4. **files 列表的依赖文件必须实际存在**：`files` 里列的 `flowx_client.py` /
   `executor_base.py` 等，import 时会校验文件存在——从成熟节点（如 video-trim）
   **拷贝依赖文件**，别只写文件名。
5. **服务端对象 TTL 1 小时——本地大文件直连（path 模式）优于对象传递**：
   服务端对象（image/video）TTL 1 小时，排查/重试周期一超就
   「expired or never created」级联失败。本地执行器节点优先支持 `path` 参数直连
   本地文件。**注意 `POST /videos` 只是把文件落到服务端 input 目录，不创建视频
   对象**——创建对象必须走节点（load-video）或算子（video.trim path 模式）。
6. **服务重启 = 对象全灭 + job 表清空**：推理服务进程重启（崩溃/手动）后，
   内存态对象与 job 全部丢失——跨重启引用对象 ID 必 404。长链路的产物
   **Save 落盘到本地**（save-video/save-image 的 output_dir），续跑用本地文件
   path 直连重建对象。
