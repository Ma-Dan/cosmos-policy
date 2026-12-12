# Mac (Apple Silicon) 推理指南

在无 NVIDIA GPU 的 Mac 上运行 Cosmos Policy LIBERO 推理(MPS 后端,不支持时回退 CPU)。
上游 Docker/CUDA 流程见 [SETUP.md](SETUP.md);本文件是 Mac 路径。

## 1. 环境

```bash
conda create -n cosmos python=3.10 -y
conda activate cosmos
pip install -r requirements-mac.txt   # torch 2.7.0 PyPI arm64(MPS),不含 CUDA-only 包
pip install -e . --no-deps            # 安装 cosmos_policy 包本身,跳过 CUDA 依赖解析
```

- CUDA-only 包(flash-attn、natten、transformer-engine、triton 等)不安装;对应代码路径走 CPU/MPS 回退(见第 4 节)。
- 训练路径不支持 Mac;只支持推理。

## 2. 权重与 LIBERO 资源

从 https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B 下载 4 个文件到
`./Cosmos-Policy-LIBERO-Predict2-2B/`:

- `Cosmos-Policy-LIBERO-Predict2-2B.pt`(~3.9 GB)
- `libero_dataset_statistics.json`
- `libero_t5_embeddings.pkl`
- `config.json`

运行时默认 `HF_HUB_OFFLINE=1`(两个脚本内设置),避免联网重试;需要运行时补拉文件则删除该行。

闭环评测(`realtime_libero_test.py`)另需 LIBERO 场景资源(404 MB)安装在 libero 包内
(`<env>/lib/python3.10/site-packages/libero/libero/assets/`,含 scenes 等 5 个子目录)。
若 `OffScreenRenderEnv` 报 `FileNotFoundError: .../assets/scenes/*.xml` 即缺失。获取方式:

```bash
# 方式一:本机已有(如 openpi 的 third_party),直接复制
cp -R /Users/dan/robot/openpi/third_party/libero/libero/libero/assets \
      <env>/lib/python3.10/site-packages/libero/libero/assets

# 方式二:从镜像下载(huggingface.co 直连不可达时;镜像 API 偶发 429,需重试)
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 python -c \
  "from libero.libero.utils.download_utils import download_assets_from_huggingface as d; \
   d(download_dir='<env>/lib/python3.10/site-packages/libero/libero/assets')"
```

## 3. 运行

### 3.1 离线单步推理(README Quick Start 的 Mac 等价物)

```bash
/Users/dan/miniconda3/envs/cosmos/bin/python quickstart_mac.py
```

输入:仓库自带样例观测 `sample_libero_10_observation.pkl`(任务:put both the alphabet soup
and the tomato sauce in the basket)。输出:

- 动作块 `actions`(16 × 7,已反归一化)
- 未来图像预测 `future_image.png` / `future_wrist_image.png`(224×224)
- 价值预测 `value_prediction`

模型加载需数分钟;单次推理在 MPS 上约数秒到数十秒。

### 3.2 LIBERO 闭环实时渲染测试(推荐)

```bash
# 列出任务
/Users/dan/miniconda3/envs/cosmos/bin/python realtime_libero_test.py --suite libero_10 --list-tasks

# 跑单个任务,实时窗口看控制效果
/Users/dan/miniconda3/envs/cosmos/bin/python realtime_libero_test.py --suite libero_10 --task-id 0

# 常用参数
#   --task-name basket          # 按任务描述子串选任务
#   --episodes 3                # 跑多个初始状态
#   --seed 195                  # 与官方评测相同的种子(195/196/197)
#   --hz 20                     # 动作执行节奏(0=最快);推理期间窗口会暂停
#   --no-render                 # 无窗口(纯测速)
#   --save-video                # 保存回放 MP4 到 rollouts/realtime_test/
#   --device cpu                # 指定推理设备(auto/cpu/mps/cuda);CPU 远慢于 MPS,仅调试用
#   --flip-display              # 全部面板切到原始渲染朝向(默认正立,real 与 predict 同朝向)
```

窗口 2×2:上排为真实 agentview/腕部相机,下排为模型预测的未来图像。所有面板统一为
正立朝向(原始渲染是上下颠倒的,显示时已翻转;预测本身即正立),real 与 predict 不会镜像。

推理设备默认自动选择(cuda → mps → cpu),可用 `--device cpu` 强制(等价于环境变量
`COSMOS_DEVICE=cpu`)。MPS 上每块查询约 30s;CPU 远慢于 MPS(见第 6 节),仅调试用。
每个动作块 16 步开环执行,队列空时重新查询模型(打印 query 耗时与 value)。

## 4. Mac/MPS 适配补丁(相对上游)

| 位置 | 修改 |
| --- | --- |
| `cosmos_policy/utils/utils.py` | 新增 `get_inference_device()`:cuda:0 → mps → cpu |
| `cosmos_utils.py`、conditioner、model_loader 等 | 硬编码 `cuda:0` / `.cuda()` 改为运行时设备解析 |
| `cosmos_sampler.py`、`runge_kutta.py`、`res_sampler.py` | 采样数学 float64 → MPS 上用 float32(MPS 不支持 float64) |
| `_src/predict2/networks/attention.py`、`minimal_v4_dit.py` | 非 CUDA/CPU 设备的 SDPA 后端回退为 MATH;transformer_engine 导入加保护 |
| `text2world_model.py` 等 | `torch.amp.autocast("cuda")` 在非 CUDA 设备用 `nullcontext()`;`torch.cuda.synchronize()` 封装为 no-op |

## 5. 查看预测图像(非多模态环境)

终端 LLM 无法直接看图时,用本地视觉服务(Qwen4-35B MLX)识别:

```bash
python image_recognition.py --api-base http://192.168.1.132:8080 \
  --model VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB \
  --format openai_vision ./future_image.png
```

注意:小模型对图像细节的批评(伪影/崩坏)可能不可靠,LIBERO 渲染本身风格较"平",以人工目测为准。

## 6. MPS vs CPU 实测速度(libero_10 task 0,5 步去噪,单次动作块查询)

- **MPS**:约 27–35s/块(可用)
- **CPU**:远慢于 MPS,单块都难以完成,实测放弃——不要用 CPU 跑推理

结论:Mac 上保持默认自动选择(落到 MPS)即可;`--device cpu` 仅用于调试。

