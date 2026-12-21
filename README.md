# flowx-pixelforge（推理服务）

[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

FlowX Studio 上的 ComfyUI 风格文生图/图生图/视频方案：真实推理（diffusers）+ 常驻推理服务。

> **仓库边界（2026-11 拆分）**：节点包（原 `nodes/`，127 个）已迁到独立仓库
> [`flowx-pixelforge-nodes`](../flowx-pixelforge-nodes)；`pipeline/` 历史 yaml 已移除。
> 本仓只保留推理服务本体（`inference-server/`）。节点侧的算子族单一事实源
> （`_common/server_ops/`）、共享镜像、参数面板 UI 全部在新仓。
> `docs/dev-log.md` / `docs/dev-plan.md` 是拆分前的历史记录，其中 `nodes/…`、`pipeline/…`
> 路径指当时的同仓位置，已不再存在于本仓。

```
文生图：Checkpoint Loader → CLIP Text Encode(正/反) → Empty Latent → KSampler → VAE Decode → Save Image
图生图：Checkpoint Loader → CLIP Text Encode(正/反) → Load Image → VAE Encode → KSampler(denoise<1) → VAE Decode → Save Image
```

## 架构

```
Termux (FlowX Server, 本地 executor)
  └─ 127 个节点 = Python 瘦客户端（stdlib HTTP，零依赖）—— 见节点仓 flowx-pixelforge-nodes
          │ HTTP（节点间只传对象 ID，张量驻留 GPU 内存；分钟级任务走异步 /jobs）
远程 GPU 机器
  └─ Docker: flowx-inference-server (FastAPI + diffusers)
      ├─ 算子注册表 + 图执行引擎（/op /graph，ComfyUI 式能力运行时）
      ├─ 异步任务体系：/jobs 提交轮询 + /interrupt 协作式取消（视频等分钟级任务）
      ├─ 模型缓存：checkpoint 常驻显存，LRU 淘汰（MAX_RESIDENT_MODELS）
      └─ 对象仓库：MODEL/CLIP/VAE/COND/LATENT/IMAGE/VIDEO 以 UUID 登记，TTL 1h（VIDEO 落盘 mp4）
```

## 目录

| 路径 | 说明 |
| --- | --- |
| `inference-server/` | 推理服务 = 远程能力运行时（FastAPI + diffusers），含 `install.sh` 一键安装、两个栈的 Dockerfile/compose，部署见 [inference-server/DEPLOY.md](inference-server/DEPLOY.md) |
| `../flowx-pixelforge-nodes/` | **独立仓库**：127 个 FlowX 节点包 + 算子族单一事实源（`_common/server_ops/`）+ 共享镜像（`Dockerfile`/`BUNDLE_VERSION`/`check-bundle.py`）+ 节点参数面板 UI（`_common/widget-base.js`） |
| `docs/dev-log.md`、`docs/dev-plan.md` | 开发日志与规划（历史记录，含拆分前的 `nodes/`、`pipeline/` 路径） |
| `inference-server/ROADMAP.md`、`UPGRADE-MULTI-ARCH.md`、`DEPLOY.md` | 路线图 / 多架构升级 / 部署运维 |

## GPU 机器部署（一键，支持 10/20/30/40/50 全系）

```bash
cd inference-server
bash install.sh --dry-run    # 先看判定：检测到什么卡 → 选哪个栈 → 将执行什么
bash install.sh              # 容器模式；GPU 在别的机器加 --docker-host tcp://<host>:2375
sudo bash install.sh --mode native   # 裸机模式（micromamba + systemd，不动系统 python）
```

脚本按 **compute capability + 驱动版本**自动分栈（CUDA 13 已移除 Pascal/Volta，
故 10 系走旧栈、20~50 系走 modern 栈），起服务后跑 `/health` 断言装对了栈：

| 栈 | 显卡 | torch / CUDA / Python | 最低驱动 |
| --- | --- | --- | --- |
| P | 10 系、P4/P40/P100、V100 | 2.3.1 / 12.1 / 3.10 | ≥530 |
| M | 20/30/40/50 系、T4、A100、H100 | 2.13.0 / 13.2 / 3.12 | ≥580 |

手动 compose 部署（等价路径）仍可用：

```bash
# P 栈（10 系）
docker compose -f docker-compose.yml -f docker-compose.pascal.yml up -d --build
# M 栈（20/30/40/50 系）
docker compose -f docker-compose.modern.yml up -d
```

前置要求：NVIDIA 驱动 + nvidia-container-toolkit；防火墙开放 8100 端口（或走 SSH tunnel：
`ssh -L 8100:127.0.0.1:8100 user@gpu-host`，然后 service_url 用 `http://127.0.0.1:8100`）。

## FlowX 侧操作（本仓库 Termux 环境已完成）

```bash
# 节点导入（节点仓；改代码后重新 import 同名同版本需 --overwrite）
flowx-studio node import --type folder --path ../flowx-pixelforge-nodes/<name> [--overwrite]
flowx-studio node mock --id <N>          # 单节点 mock 测试（无需 GPU）

# workflow（`pipeline/` 已移除；流水线在 Studio 画布上维护，或用 workflow list --json 导出 yaml）
flowx-studio workflow run --id <N> --follow
# 图像输出在 SaveImage 节点日志/metadata 的 file_path（默认 ~/flowx-output/）
```

运行前确认流水线节点 Param 的 `service_url` / `ckpt_name` 指向你的 GPU 机器与模型
（改 Param 后需 `workflow update --id <N> --file <改好的 yaml>`）。

## 能力运行时（远程 ComfyUI 公共能力层）

服务端**没有固定功能端点**，所有计算都通过算子注册表 + 图执行引擎暴露（全部 FlowX 节点内部也都是调 `/op`）：

- `GET /ops`：列出全部已注册算子（名称/输入输出端口类型/描述）
- `POST /op`：单算子调用。对象端口用 `{"$id": "uuid"}` 引用，字面量直接传值
- `POST /graph`：整图执行（对齐 ComfyUI `/prompt` 语义）。对象端口用 `["节点ID", "端口"]` 引用，
  引擎做拓扑排序、类型校验、逐算子调度，并按「输入内容哈希」缓存中间结果——
  改一个 seed 重跑时上游编码/加载全部命中缓存
- 系统端点：`/health`（健康检查 + GPU/显存上报）、`POST /images`（上传图片登记为 IMAGE 对象，供图生图）、`/images/{id}`（PNG 下载，`?thumb=256` 取 JPEG 缩略图）、`/videos/{id}`（mp4 下载）、`/gc`（清对象仓库 + 执行缓存）、`/models`（常驻模型列表）
- 异步任务：`POST /jobs`（提交 graph/op 任务，分钟级视频生成走此通道）、`GET /jobs/{id}`（状态/进度轮询）、`POST /interrupt`（协作式取消）

**新增能力 = 在 `app/main.py` 注册一个算子函数**（纯算法，不碰网络/ID），
FlowX 侧用通用节点 `inference-op` 即可立即使用，无需新增节点包；
高频能力再补专属瘦节点（参数面板 + 画布 UI 更友好）。

对象类型系统（对齐 ComfyUI）：`MODEL` / `CLIP` / `VAE` / `COND` / `LATENT` / `IMAGE` / `VIDEO`（落盘 mp4），
字面量类型：`INT` / `FLOAT` / `STRING` / `BOOL`。

算子全面插件化（v1.7.0 起）：服务端核心不内置任何算子，全部由节点包携带
`server_op.py` 经 `POST /admin/plugins` 自注册（hash 幂等，PLUGINS_DIR 持久化）。
族文件单一事实源在**节点仓** `flowx-pixelforge-nodes` 的 `_common/server_ops/`
（cond_latent / preprocess / preprocess_g7 / ipadapter / instantid / upscale / seg /
tiled / colorize / iclight / vton / matting / face_restore / flux / video_sample /
video_flow 十六族），由节点仓的 `_tools/sync-common.py` 分发为成员节点的
`server_op.py`。直接调 `/op` 的验收脚本需先
`python3 inference-server/scripts/push_plugins.py --base ... --token ...` 预热
（脚本按 `FLOWX_NODES_DIR` 或并列同级目录 `../flowx-pixelforge-nodes` 定位节点包）。

主要算子族：`sd.*`（SD1.x/SDXL：checkpoint.load/clip.encode/latent.empty/sample/
vae.*/lora.apply/controlnet.*/embedding.load/motion.load）、`sd3.*`、`flux.*`、
`cond.*`/`latent.*`、`preprocess.*`、`ipadapter.*`/`clip_vision.load`、
`instantid.*`/`face.*`、`upscale_model.*`/`image.upscale_with_model`、
`video.sample`/`video.sample_latent`/`video.vae.decode`、`image.load`/`image.upscale`、
`model.unload`、`detail.refine`。

引擎测试（无 GPU 可跑）：`cd inference-server && python3 tests/test_engine.py`

## 采样器支持

`euler` / `euler_a` / `ddim` / `lms` / `dpmpp_2m` / `dpmpp_2m_karras` / `dpmpp_2m_sde` / `uni_pc`

## 后续演进

完整演进计划见 [inference-server/ROADMAP.md](inference-server/ROADMAP.md)（对标 ComfyUI 的 8 阶段路线）。

- 多模型：服务端已内置 LRU 常驻缓存，sd.checkpoint.load 换 ckpt 名即可
- 多机器：在节点前加一层按 model 名路由的反向代理，节点零改动
- 新增能力：节点包加 `server_op.py` 自注册（参考节点仓的 `detail-refine/`），不动服务端

## Contributing

欢迎提交 Pull Request。首次贡献请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（含 CLA 签署说明）。

## 引用与致谢

如果你的项目参考、借鉴或基于本项目构建，请在你的 README 或文档中放上本项目链接：

[flowx-pixelforge](https://github.com/LerkoX/flowx-pixelforge)

这是对我们工作的支持，也是我们持续维护的动力。
