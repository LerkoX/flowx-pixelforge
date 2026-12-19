# 模型资产清单（compshare 3090 实例 uhost-1xovm88fdvav，2026-12-12 无卡模式盘点）

> 盘点方法：`/var/lib/flowx-inference/models/`（= `/models` 视图）逐个目录区分
> **本地实体文件** vs **软链共享盘 `/model`**；共享盘（50T 只读 UPFS）按
> `HuggingFace/<org>` / `ModelScope/<org>` / `comfyui` 分类。
> 铁律不变：新权重先查 `/model`，有则软链（逐字节比对大小），没有再 hf-mirror 下载。

## 权重格式类型速查（记录/沟通时用这个词汇表）

| 格式 | 识别特征 | 加载方式 | 例子 |
|---|---|---|---|
| **ComfyUI 单文件 safetensors** | 单文件，key 为 Comfy 命名；量化变体后缀 `int8_convrot`（Hadamard 旋转域）/ `fp8_scaled` / `w6a8` | 我们的 `comfy_quant.py` 适配层 / tela / ComfyUI | H3 全家桶、Wan repackaged split_files |
| **diffusers 目录格式** | 目录含 `model_index.json` + `transformer/ text_encoder/ vae/ tokenizer/ scheduler/` 子目录 | `from_pretrained` | Qwen-Image-2512、Wan2.2-T2V-A14B-Diffusers |
| **GGUF** | `.gguf` 单文件（llama.cpp 系量化，Q4_K_S 等） | diffusers `GGUFQuantizationConfig + from_single_file` | flux1-schnell-Q4_K_S.gguf |
| **tela 自含 int4** | metadata `format=tela_w4a4_v1`，11.8GB 单文件 | 仅 tela 引擎 | minimax-h3-ref2va-int4.safetensors |
| **官方原始 checkpoint** | fp32 多分片 + index.json（Wan 系官方发布格式） | 需转换（from_single_file / 转 bf16） | Wan2.2-Animate-14B（4 分片 65GB fp32） |
| **onnx** | 预处理器 | onnxruntime | DWPose、YuNet、antelopev2 |
| **.pth/.ckpt** | torch pickle | 各工具库 | GFPGAN、RealESRGAN、RVM、FlashVSR 小件 |

---

## A. MiniMax-H3 视频（diffusers 栈 `minimax_h3.py`）——✅ 全部就绪（几乎全软链）

目录 `/var/lib/flowx-inference/models/minimax-h3/`：

| 资产 | 状态 | 来源（软链目标） | 格式 |
|---|---|---|---|
| transformer fl2va / ref2va（int8_convrot） | ✅ 软链 | `ModelScope/Comfy-Org/MiniMax-H3/diffusion_models/` | ComfyUI int8_convrot 单文件（各 ~21-34GB） |
| transformer pruned 变体（fl2va/ref2va/viggle pruned） | ✅ 软链 | 同上 + viggle 来自 `comfyui/models/diffusion_models/minimax/` | 同上（pruned 用 adaln curves） |
| TE qwen3vl_32b int8_convrot | ✅ 软链 | `ModelScope/Comfy-Org/MiniMax-H3/text_encoders/` | ComfyUI int8_convrot 单文件 ~27GB |
| 视频 VAE int8_convrot | ✅ 软链 | `ModelScope/Comfy-Org/MiniMax-H3/vae/` | ComfyUI 单文件 |
| 音频 VAE official | ✅ 软链 | `ModelScope/MiniMax/MiniMax-H3/FL2VA/audio_vae/` | 官方 diffusers safetensors |
| 视频 VAE diffusers 目录（`vae-diffusers`） | ✅ 软链 | `ModelScope/MiniMax/MiniMax-H3/vae` | diffusers 目录（config+3 分片） |
| Fun ControlNet-Union 1.0/2.0 | ✅ 软链 | `ModelScope/Comfy-Org/MiniMax-H3/model_patches/` | ComfyUI int8_convrot |
| turbo LoRA（fl2v 4/8step、ref2v 4step） | ✅ 软链 | `ModelScope/Comfy-Org/MiniMax-H3/loras/` + `ModelScope/lightx2v/Minimax-h3-Turbo/` | bf16 safetensors |
| akatz 人物替换 LoRA v1.5 | ✅ 软链 | `ModelScope/akatz-ai/MiniMax-H3-Character-Swap-LoRA/` | safetensors |
| Viggle DMD LoRA r64 | ✅ 软链 | `comfyui/models/loras/minimax/` | safetensors |
| 362-token 冻结文本嵌入 | ✅ 软链 | `comfyui/models/text_cond/fixed_embed_fwd_anyframe.safetensors` | safetensors（Viggle 路线省 TE） |
| SS_FaceSwap LoRA | ⚠️ 本地实体 63M | 共享盘未见 | safetensors |
| h3_realism_people LoRA | ✅ 软链 | `comfyui/models/loras/minimax/` | safetensors |
| 官方 config（`minimax-h3-config/FL2VA/`） | ✅ 本地实体（34M，小文件） | HF MiniMaxAI/MiniMax-H3 下载 | diffusers config（model_index.json 体系） |

**共享盘冗余**：H3 还有 bf16/fp8_scaled/w6a8 全精度变体 + 46 个社区 LoRA（`comfyui/models/loras/minimax/`，含 wushu/hyperflow/live_wallpaper 等）随取随用。

## B. MiniMax-H3-Image 图像（`minimax_h3_image.py` 族）——✅ 就绪

目录 `/var/lib/flowx-inference/models/minimax-h3-image/`：
- transformer pruned int8_convrot 单文件（21GB）→ 软链 `ModelScope/Comfy-Org/MiniMax-H3-Image/diffusion_models/`
- TE 复用 H3 视频同款 qwen3vl int8 软链；VAE fp16 单文件软链 `Comfy-Org/MiniMax-H3-Image/vae/`
- `vae-diffusers` 软链 `ModelScope/MiniMax/MiniMax-H3-Image/vae`；`vae-diffusers-hf/` 本地实体 2.2G（官方 HF 格式，HF 下载）
- `processor`、`tokenizer` 软链 `ModelScope/MiniMax/MiniMax-H3-Image/`；`config/`（transformer/vae/scheduler）本地实体小文件

## C. tela（C++ sidecar 引擎）——✅ 就绪

目录 `/var/lib/flowx-inference/models/tela/`：
- **ref2va int4 自含 checkpoint 11G 本地实体**——⚠️ 共享盘没有 sfumato-ai 的任何资产，丢了只能 HF 重下（`sfumato-ai/MiniMax-H3-INT4/dit/`）
- TE/视频 VAE/音频 VAE fp32 → 软链 Comfy-Org H3
- pika_h3_flex LoRA 软链
- 二进制 `/opt/tela` → 软链 `/opt/tela-0.5.19`（旧版备份 `/opt/tela-0.4.11`）——同样共享盘没有，HF releases 下载

## D. Qwen-Image（T2I/Edit/Inpaint）——✅ 就绪（全软链）

目录 `/var/lib/flowx-inference/models/qwen-image/`：
- `Qwen-Image-2512` / `Qwen-Image-Edit-2511` → 软链 `ModelScope/Qwen/`（**diffusers 目录格式**，transformer 39GB bf16 + TE 16.5GB + VAE；Edit-2511 含 `processor/`）
- Lightning 加速 LoRA 全套（4/8 步 × T2I/Edit）→ 软链 `ModelScope/HuggingFace lightx2v/`
- character_turnaround_sheet LoRA → 本地实体（LiblibAI 下载）
- 共享盘冗余：`Qwen/Qwen-Image-2.1`、`Qwen-Image-Layered` 也在（未接入）

## E. FLUX ——⚠️ 部分就绪（本机链路旁路验证过 encode，sample 未通过）

目录 `/var/lib/flowx-inference/models/flux/`：
- `flux1-schnell-Q4_K_S.gguf` 6.4G **本地实体**（共享盘无 Q4_K_S；有 city96 `FLUX.1-dev-gguf` 其他量化档）
- schnell bf16/fp8 单文件 → 软链 `f5aiteam/Diffusion_Models/`
- Kontext fp8 单文件 + kontext-transformer 目录 → 软链 `6chan/` + `black-forest-labs/FLUX.1-Kontext-dev`
- TE/tokenizer/VAE/scheduler → 软链 `black-forest-labs/FLUX.1-dev/`（diffusers 目录）
- ⚠️ 坑：本地 `t5xxl-Q4_K_S.gguf` 软链名字与内容不符（实际指向 `comfyanonymous/flux_text_encoders/t5xxl_fp8_e4m3fn.safetensors`）；`transformer/config.json` 是本地手写
- 共享盘还有 FLUX.2 全系 NVFP4（未接入）

## F. Wan 系列——🔴 **全部丢失，需重建**（迁移/清理时没了）

本地 `/models/wan`、`wan-animate-diffusers` 均不存在。重建来源：

| 资产 | 共享盘有？ | 路径/动作 |
|---|---|---|
| wan2.1_t2v_14B bf16 单文件 | ✅ 软链即可 | `HuggingFace/Comfy-Org/Wan_2.1_ComfyUI_repackaged/split_files/diffusion_models/`（还有 i2v 480p/720p 14B、fun control/camera） |
| UMT5-XXL TE fp16 | ✅ 软链 | 同上 `split_files/text_encoders/umt5_xxl_fp16.safetensors` |
| wan_2.1_vae | ✅ 软链 | `Wan_2.2_ComfyUI_Repackaged/split_files/vae/`（注意在 2.2 仓） |
| clip_vision_h | ✅ 软链 | `Wan_2.1_ComfyUI_repackaged/split_files/clip_vision/` |
| config 小件（tokenizer/scheduler/text_encoder 目录） | ✅ 软链 | `HuggingFace/Wan-AI/Wan2.2-T2V-A14B-Diffusers/`（diffusers 目录） |
| **Wan-VACE 1.3B diffusers** | ❌ 需下载 | 共享盘只有 Kijai VACE module 单文件（`Kijai/WanVideo_comfy/`，含 14B bf16）和 `QuantStack/Wan2.1-14B-T2V-FusionX-VACE`；1.3B Diffusers 版需 ModelScope `Wan-AI/Wan2.1-VACE-1.3B-Diffusers` 重下（~18GB） |
| **Wan-Animate diffusers transformer bf16 33G** | ❌ 需下载+转换 | 是我们自己的转换产物（fp32→bf16），随机身丢失。两条路：① HF 下 `Wan-AI/Wan2.2-Animate-14B-Diffusers`（fp32 65GB）重新转 bf16（`/root/conv_bf16.py` 脚本也已丢失需从笔记重建）；② 共享盘原始格式 `HuggingFace/Wan-AI/Wan2.2-Animate-14B`（4 分片 fp32）用 `from_single_file` 转换 |
| Wan-Animate relighting LoRA | ✅ 软链 | `HuggingFace/Wan-AI/Wan2.2-Animate-14B/relighting_lora/` |
| Wan2.2-T2V/I2V-A14B（MoE 双专家）、TI2V-5B、S2V-14B | ✅ 软链可扩 | `HuggingFace/Wan-AI/`（raw + Diffusers 双格式都有，未接入） |

## G. 工具/预处理/增强模型——✅ 就绪

| 资产 | 状态 | 格式/来源 |
|---|---|---|
| FlashVSR v1.1（DiT streaming dmd + LQ_proj + TCDecoder + Wan2.1_VAE） | ✅ 软链 `HuggingFace/JunhaoZhuang/FlashVSR-v1.1/` | safetensors/ckpt 混合；posi_prompt.pth 是 `/opt/flashvsr` 本地实体 |
| SAM3（视频分割追踪） | ✅ 本地实体 6.7G（`sam3-video/`，含 sam3.pt + HF 格式 model.safetensors + tokenizer） | HF 格式 + 官方 .pt 双格式 |
| SAM2 | ✅ 本地实体 309M | HF 目录格式 |
| DWPose（yolox_l + dw-ll_ucoco_384） | ✅ 软链 `HuggingFace/XuGuo699/DreamID-V/` | onnx |
| depth-anything-v2 | ✅ 本地实体 372M | HF 目录格式 |
| GFPGANv1.3 / RealESRGAN_x2 / YuNet / face_yolov8n/s | ✅ 全软链（nlightcho / ai-forever / uwg / Bingsu） | pth/onnx |
| BiRefNet（matting/main） | ✅ 本地实体 424M + RMBG-2.0 软链 | HF 格式 safetensors |
| LaMa big-lama | ✅ 软链 `ModelScope/zhl438443467/` | pt |
| RVM rvm_mobilenetv3 | ✅ 本地实体 15M | pth |
| insightface antelopev2（5 个 onnx） | ✅ 本地实体 | onnx |
| H3 latent upscaler 2d conv | ✅ 本地实体 348M（`h3-upscaler/`） | safetensors fp16 |
| ControlNet SD1.5 tile/depth | ✅ 软链 `comfyui/models/controlnet/1.5/` | safetensors fp16 |

## H. SD1.5 / SDXL ——✅ 软链

- `Realistic_Vision_V5.1.safetensors` → 软链 `ModelScope/AI-ModelScope/Realistic_Vision_V5.1_noVAE/`（fp16 no-ema 单文件）
- `sd_xl_base_1.0.safetensors` → 软链 `HuggingFace/stabilityai/stable-diffusion-xl-base-1.0/`
- ⚠️ majicmixRealistic_v7 在 1080 生产机，本机无；共享盘 `comfyui/models/checkpoints/` 有几十个社区 checkpoint 可补

## 磁盘占用快照（2026-12-12）

- 实例盘 79G：已用 40G（52%），`/var/lib/flowx-inference/models` 占 22G（本地实体部分）
- 本地实体大头：tela int4 11G > flux gguf 6.4G > sam3 6.7G > h3-image vae-hf 2.2G
- 共享盘 `/model` 只读，不占实例盘
