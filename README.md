# flowx-pixelforge（推理服务）

[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

FlowX Studio 上的 ComfyUI 风格文生图 / 图生图 / 音频 / 视频推理服务：真实推理（diffusers）
+ 常驻 FastAPI 服务 + 插件化算子注册表 + 异步任务与显存治理。

## 仓库关系

| 仓库 | 角色 |
| --- | --- |
| [flowx](https://github.com/LerkoX/flowx) | DAG 执行引擎 |
| [flowx-studio](https://github.com/LerkoX/flowx-studio) | AI 可视化工作流平台（节点执行机） |
| **flowx-pixelforge**（本仓） | 推理服务本体（`inference-server/`） |
| [flowx-pixelforge-nodes](https://github.com/LerkoX/flowx-pixelforge-nodes) | 节点包单一事实源：节点包 + 算子族（`_common/server_ops/`）+ 共享镜像 + 参数面板 UI |
| [flowx-vibe-coding](https://github.com/LerkoX/flowx-vibe-coding) | vibe coding 节点包与编排技能 |

> 节点包（原 `nodes/`）已迁到独立仓库 [flowx-pixelforge-nodes](https://github.com/LerkoX/flowx-pixelforge-nodes)；
> `pipeline/` 历史 yaml 已移除。`docs/dev-log.md` / `docs/dev-plan.md` 是拆分前的历史记录，
> 其中 `nodes/…`、`pipeline/…` 路径指当时的同仓位置，已不再存在于本仓。

```
文生图：Checkpoint Loader → CLIP Text Encode(正/反) → Empty Latent → KSampler → VAE Decode → Save Image
图生图：Checkpoint Loader → CLIP Text Encode(正/反) → Load Image → VAE Encode → KSampler(denoise<1) → VAE Decode → Save Image
```

## 架构

```
FlowX Studio / 节点（本地或 docker 执行器，Python 瘦客户端，零依赖）
          │ HTTP：节点间只传对象 ID，张量驻留 GPU 内存；分钟级任务走异步 /jobs
远程 GPU 机器
  └─ Docker / 裸机: flowx-inference-server (FastAPI + diffusers + torch)
      ├─ 算子注册表 + 图执行引擎（/op /graph，ComfyUI 式能力运行时）
      ├─ 插件机制：/admin/plugins 自注册（内容 hash 版本化，PLUGINS_DIR 持久化）
      ├─ 异步任务体系：/jobs 提交轮询 + /interrupt 协作式取消 + 进度/预览上报
      ├─ 模型管理：常驻显存 + LRU 淘汰 + 显存闸门 + 租约（/leases）
      ├─ 外部引擎账本：sidecar（tela / magi2 等）登记、探活、预占与自动释放
      └─ 对象仓库：MODEL/CLIP/VAE/COND/LATENT/IMAGE/VIDEO/AUDIO，TTL 回收 + 磁盘缓存 + checkpoint 存档
```

## 目录

| 路径 | 说明 |
| --- | --- |
| `inference-server/` | 推理服务（FastAPI + diffusers），含 `install.sh` 一键安装、Pascal/Modern 两栈 Dockerfile/compose |
| `inference-server/DEPLOY.md` | 部署与运维手册（环境要求、配置项、网络、显存治理、验证） |
| `inference-server/ROADMAP.md` | 演进路线图 |
| `inference-server/UPGRADE-MULTI-ARCH.md` | 多架构升级说明 |
| `inference-server/app/` | 服务实现（`main.py` 路由、`ops.py` 引擎、`model_manager.py`、`plugins.py`、`ext_engines.py`、`object_store.py`、`checkpoints.py` …） |
| `inference-server/tests/` | 引擎单测（无 GPU 可跑） |
| `skills/` | 安装/运维 skill（`flowx-inference-install`） |
| `docs/dev-log.md`、`docs/dev-plan.md` | 拆分前历史开发日志与规划 |

## GPU 机器部署（一键，支持 10/20/30/40/50 全系）

```bash
cd inference-server
bash install.sh --dry-run    # 先看判定：检测到什么卡 → 选哪个栈 → 将执行什么
bash install.sh              # 容器模式；GPU 在别的机器加 --docker-host tcp://<host>:2375
sudo bash install.sh --mode native   # 裸机模式（micromamba + systemd，不动系统 python）
```

脚本按 **compute capability + 驱动版本** 自动分栈（CUDA 13 已移除 Pascal/Volta，
故 10 系走旧栈、20~50 系走 modern 栈），起服务后跑 `/health` 断言装对了栈：

| 栈 | 显卡 | torch / CUDA / Python | 最低驱动 |
| --- | --- | --- | --- |
| P | 10 系、P4/P40/P100、V100 | 2.3.1 / 12.1 / 3.10 | ≥530 |
| M | 20/30/40/50 系、T4、A100、H100 | 2.13.0 / 13.2 / 3.12 | ≥580 |

手动 compose 部署（等价路径）：

```bash
docker compose -f docker-compose.yml -f docker-compose.pascal.yml up -d --build   # P 栈
docker compose -f docker-compose.modern.yml up -d                                 # M 栈
```

前置要求：NVIDIA 驱动 + nvidia-container-toolkit；防火墙开放 8100 端口（或走 SSH tunnel：
`ssh -L 8100:127.0.0.1:8100 user@gpu-host`，然后 `service_url` 用 `http://127.0.0.1:8100`）。

模型权重放到 `MODELS_DIR`（可软链共享盘），LoRA 放 `LORAS_DIR`。详见
[inference-server/DEPLOY.md](inference-server/DEPLOY.md)。

### 常用环境变量（完整清单见 DEPLOY.md §3）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `MODELS_DIR` | `/models` | 模型根目录 |
| `LORAS_DIR` | `<MODELS_DIR>/loras` | LoRA 目录 |
| `PLUGINS_DIR` | `/models/plugins.d` | 插件（算子族）持久化目录 |
| `INFERENCE_TOKEN` | — | 请求鉴权 token（`Authorization: Bearer …`） |
| `VRAM_STRICT` | `1` | 显存闸门严格模式（`0` 放行超估任务，如大模型逐层 offload） |
| `MAX_RESIDENT_MODELS` | — | 常驻模型数上限（LRU 淘汰） |
| `OBJECT_DISK_CACHE` | `1` | 对象仓库磁盘缓存（重启/过期后旧对象 id 可回载） |
| `OBJECT_TTL_SECONDS` | — | 对象 TTL |
| `OBJECT_CACHE_MAX_GB` | `20` | 磁盘缓存配额（FIFO 清理） |
| `CHECKPOINTS_DIR` | — | checkpoint 存档目录（不受缓存配额清理） |

## 能力运行时（远程 ComfyUI 公共能力层）

服务端**没有固定功能端点**，所有计算都通过算子注册表 + 图执行引擎暴露：

- `GET /ops`：列出全部已注册算子（名称/输入输出端口类型/描述）
- `POST /op`：单算子调用。对象端口用 `{"$id": "uuid"}` 引用，字面量直接传值
- `POST /graph`：整图执行（对齐 ComfyUI `/prompt` 语义）。对象端口用 `["节点ID", "端口"]` 引用，
  引擎做拓扑排序、类型校验、逐算子调度，并按「输入内容哈希」缓存中间结果
- 异步任务：`POST /jobs`（提交 graph/op 任务，分钟级视频生成走此通道）、`GET /jobs/{id}`（状态/进度）、
  `POST /interrupt`（协作式取消）、`GET /preview/{key}`（进度预览图）
- 媒体入出：`POST /images` `/videos` `/audios` 上传登记，`GET /images/{id}` `/videos/{id}` `/audios/{id}` 下载
- 运维：`GET /health`（健康检查 + GPU/显存 + 外部引擎）、`GET /models`、`POST /model/unload`、
  `GET/POST /model/policy`（显存策略）、`GET /leases`、`GET /gpu`、`GET /monitor`（监控页）、
  `POST /gc`（清对象仓库 + 执行缓存）
- 外部引擎：`GET /engines`、`POST /engines/register|unregister|reserve|reservation/cancel|release`
- 对象缓存与存档：`GET/POST /objects/disk-cache`、`POST/GET /checkpoints`、`POST /checkpoints/{name}/materialize`
- 插件管理：`GET/POST /admin/plugins`、`DELETE /admin/plugins/{filename}`

**新增能力 = 在节点包写 `server_op.py`（算子族）经 `/admin/plugins` 自注册**，
FlowX 侧用通用节点 `inference-op` 即可立即使用；高频能力再补专属瘦节点。

### 对象类型系统 & 算子插件化

对象类型（对齐 ComfyUI）：`MODEL` / `CLIP` / `VAE` / `COND` / `LATENT` / `IMAGE` / `VIDEO` / `AUDIO`
（+ `TRANSFORMER` / `TEXT_ENCODER` / `IMAGE_ENCODER` / `CLIP_VISION` 等模型组件类型）；
字面量类型：`INT` / `FLOAT` / `STRING` / `BOOL`。

算子全面插件化（v1.7.0 起）：服务端核心不内置任何算子，全部由节点包携带
`server_op.py` 经 `POST /admin/plugins` 自注册（内容 hash 幂等，`PLUGINS_DIR` 持久化）。
算子族单一事实源在节点仓 [`_common/server_ops/`](https://github.com/LerkoX/flowx-pixelforge-nodes/tree/main/_common/server_ops)
（40+ 族：`sd` / `sd3` / `flux` / `minimax_h3` / `minimax_h3_image` / `qwen_image` / `wan` /
`moss_image` / `tela` / `magi2` / `video_flow` / `video_mask` / `preprocess*` / `seg` / `upscale` /
`matting` / `face_restore` / `iclight` / `ipadapter` / `instantid` / `vton` …），
由节点仓 `_tools/sync-common.py` 分发为成员节点的 `server_op.py`，`_tools/check-ops.py` 做一致性门禁。
直接调 `/op` 的验收脚本需先 `python3 inference-server/scripts/push_plugins.py --base ... --token ...` 预热
（脚本按 `FLOWX_NODES_DIR` 或并列同级目录 `../flowx-pixelforge-nodes` 定位节点包）。

## FlowX 侧操作

```bash
# 节点导入（节点仓；改代码后重新 import 同名同版本需 --overwrite）
flowx-studio node import --type folder --path ../flowx-pixelforge-nodes/<name> [--overwrite]
flowx-studio node mock --id <N>          # 单节点 mock 测试（无需 GPU）

# workflow（流水线在 Studio 画布上维护，或用 workflow list --json 导出 yaml）
flowx-studio workflow run --id <N> --follow
```

运行前确认流水线节点 Param 的 `service_url` / 模型名指向你的 GPU 机器与模型
（改 Param 后需 `workflow update --id <N> --file <改好的 yaml>`）。

## 测试

```bash
cd inference-server && python3 tests/test_engine.py    # 无需 GPU
```

## Contributing

欢迎提交 Pull Request。首次贡献请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（含 CLA 签署说明）。

## 引用与致谢

如果你的项目参考、借鉴或基于本项目构建，请在你的 README 或文档中放上本项目链接：

[flowx-pixelforge](https://github.com/LerkoX/flowx-pixelforge)

这是对我们工作的支持，也是我们持续维护的动力。
