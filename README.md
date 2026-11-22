# Dex-Retarget

将人体动作转换为 **Dex 29 关节、50 Hz 的机器人运动学参考**，用于动作预览和训练数据准备。支持已适配的 BVH 骨架及 SMPL-X 人体参数（`.pt`、`.npz`、`.pkl`）。

当前版本为 **0.8.4**。版本与验证结果见 [CURRENT_VERSION.md](docs/CURRENT_VERSION.md)。

## 安装

使用 Python **3.11 或 3.12**。在项目根目录执行；以下以 Python 3.12 为例。

若交付目录中没有 `Dex-StanfordASL-frax/`，先获取 Frax：

```sh
git clone https://github.com/StanfordASL/frax.git Dex-StanfordASL-frax
git -C Dex-StanfordASL-frax checkout f5e87ab59a0b82ba43095e882c1b88c9b0dacf07
```

然后安装：

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e './Dex-StanfordASL-frax[ik]'
.venv/bin/python -m pip install -e '.[preview]'
.venv/bin/dex-frax --help
```

目录搬迁后重新创建虚拟环境，不复制 `.venv`。运行依赖见 [pyproject.toml](pyproject.toml)，验证环境的版本快照见 [requirements-lock.txt](requirements-lock.txt)。

完整 Git 源码目录自带机器人资产和两个示例输入。单独安装 wheel 或源码分发包时，须另备机器人资产并设置 `DEX_FRAX_ASSETS`。Linux 批处理还需可用的 systemd 用户会话。详见 [输入规范](docs/INPUTS.md) 和 [批处理运行前准备](docs/BATCH.md#运行前准备)。

### 按输入准备外部文件

| 输入 | 另外需要准备的文件 | 放置位置 |
|---|---|---|
| 附带的 `nobody.bvh`（`--source mocap`） | 无 | 使用仓库自带的机器人资产 |
| SMPL-X（`--source smplx`） | 与输入性别匹配的 `SMPLX_NEUTRAL.npz`、`SMPLX_MALE.npz` 或 `SMPLX_FEMALE.npz`。`gbtc.pt` 用中性模型。 | `${SMPLX_MODEL_DIR}/smplx/` |
| LAFAN1 BVH（`--source lafan`） | `lafan1_surfaces.json` | `src/dex_frax/v8/reference/lafan1_surfaces.json` |
| SOMA BVH（`--source soma`） | `soma_surfaces.json` | `src/dex_frax/v8/reference/soma_surfaces.json` |

SMPL-X 需要安装 `.[smplx]`，也可复用已有的 SMPL-X Python 环境。`SMPLX_MODEL_DIR` 指向包含 `smplx/` 子目录的父目录。模型权重须按许可从官方渠道取得。[SMPL-X 模型下载](https://smpl-x.is.tue.mpg.de/) · [环境和模型配置](docs/INPUTS.md#smpl-x)

LAFAN1 和 SOMA 的参考几何表须按来源许可另行取得。上表是 Git 源码安装的位置。wheel 安装时，放入实际安装包的 `dex_frax/v8/reference/` 目录。[参考表来源与许可](src/dex_frax/v8/reference/SOURCE_GEOMETRY.md) · [查找 wheel 的参考目录](docs/INPUTS.md#bvh)

### Git 干净安装验证

在 macOS arm64 上，从 GitHub 克隆 0.8.4 的 `d884297`，按上述步骤新建 Python 3.12.14 环境并安装 README 固定的 Frax 提交。CLI 和 `pip check` 均通过。两条示例用默认 `fast` 和足部接触 v2 跑完整动作。

| 示例 | 导出帧数 | 验收结果 |
|---|---:|---|
| `nobody.bvh` | 1,158 帧，50 Hz | `review`，仍有自碰撞 |
| `gbtc.pt` | 699 帧，50 Hz | `review`，仍有自碰撞、关节抖动和持续手臂姿态偏差 |

两条均导出 `motion.npz`。训练文件 `training.npz` 只在验收为 `accepted` 时生成。`nobody.bvh` 也完成了 `explain`，并在 macOS 桌面图形会话中生成了 MP4 和 GIF。

## 转换动作

先运行附带的 BVH 示例，输出目录必须尚不存在：

```sh
.venv/bin/dex-frax convert \
  examples/bvh/nobody/nobody.bvh \
  outputs/nobody --source mocap
```

| 模式 | 行为 |
|---|---|
| `--mode fast`（默认） | 完整 Frax 求解、导出和质量检查 |
| `--mode refine` | 自动选择腿脚初解路线，再修复问题窗口并整片复查 |

`--mode` 只有这两个取值；旧版的 `auto`、`v8`、`hybrid` 和 `--pipeline two-stage` 已移除，传入会被参数校验拒绝。

`refine` 检查原始 Frax 轨迹的下肢碰撞。碰撞少时保留原始腿脚，仅修对应窗口；碰撞多或窗口修复未通过检查时，使用整片腿脚求解。实际路线记录在 `motion.json` 的 `frax.body_priority.lower_routing`。

```sh
.venv/bin/dex-frax convert input.bvh outputs/refined \
  --source mocap --mode refine --repair-budget 240
```

`--repair-budget` 限制局部修复时间；预算结束时保留已采用的改进及待处理记录。单文件 `--budget` 限制包含准备、初解和检查在内的总时间，默认 86400 秒。精修续跑见 [流程说明](docs/PIPELINE.md#检查点与续跑)。

BVH 来源使用 `lafan`、`soma` 或 `mocap`；`mocap` 需要已适配的骨架，不能直接接收任意 BVH。BVH 默认厘米、`absolute` 位置通道，可通过 `--bvh-units` 和 `--bvh-translations` 指定。

`examples/` 提供人体输入、两版机器人动作和逐帧对照：

| 路径 | 内容 |
|---|---|
| `examples/bvh/nobody/nobody.bvh` | 2085 帧、90 fps 的 mocap 骨架 BVH（厘米、Y-up），配合 `--source mocap` |
| `examples/bvh/nobody/` | `nobody_v1-50Hz-Retarget.npz`、`nobody_v2-50Hz-Retarget.npz`，各 1158 帧；`nobody_逐帧对照.csv` |
| `examples/smplx/gbtc/gbtc.pt` | 420 帧、30 fps 的 GVHMR SMPL-X 参数缓存，需另备人体模型与依赖 |
| `examples/smplx/gbtc/` | `gbtc_v1-50Hz-Retarget.npz`、`gbtc_v2-50Hz-Retarget.npz`，各 699 帧；`gbtc_逐帧对照.csv` |

`v1` / `v2` 对应 `--foot-contact v1` / `v2`（默认 v2，见下文）。两版 NPZ 均为 50 Hz，与转换生成的 `motion.npz` 同格式：`root_pos`、`root_rot`（XYZW）、`dof_pos`、`joint_names`、`quat_order`、`model_sha256`、`robot`。逐帧 CSV 对比两版的关节最大差异和根平移差异，以及左右脚的支撑相位、目标与实际 roll、sole 三轴角、鞋底与外缘最低点。

![人体输入与 v1 / v2 参考动作同屏回放](docs/pt-v1-v2.gif)

同一段人体动作与两版 50 Hz 参考动作在一个查看器里同步回放：初始状态左为人体骨架，中为 `v1`，右为 `v2`。回放是运动学示意，不含动力学。

`preview` 只接受转换结果中的 `motion.pkl`，不能直接播放这些参考 NPZ；它们用于数值对照，不代表当前 `accepted` 结论。

跑 `gbtc.pt` 时，在新环境中安装 SMPL-X 依赖，把模型目录改为自己准备权重的位置，再检查和转换：

```sh
.venv/bin/python -m pip install -e '.[smplx]'
export SMPLX_PYTHON="$PWD/.venv/bin/python"
export SMPLX_MODEL_DIR="/path/to/body_models"

.venv/bin/dex-frax check-input examples/smplx/gbtc/gbtc.pt \
  --smplx-python "$SMPLX_PYTHON" --input-fps 30
.venv/bin/dex-frax convert examples/smplx/gbtc/gbtc.pt outputs/gbtc \
  --source smplx --body-models "$SMPLX_MODEL_DIR" \
  --smplx-python "$SMPLX_PYTHON" --input-fps 30 --grounding contact
```

`--input-fps` 应填真实源帧率，`.pt` 后缀本身不代表 30 Hz。示例中的 `.pt` 是人体输入，已有机器人 `.npz` / `.pkl` 不能作为 SMPL-X 参数输入。

### 足部接触规则

单文件转换和 BVH 批处理默认使用 v2.0。单端支撑要求另一端持续抬起，足姿修正以约 0.1 秒过渡。SMPL-X 鞋底四区域的几何用于调节支撑侧倾，BVH 使用保守的侧倾目标。

复算 v1.0 动作时加 `--foot-contact v1`。续跑时使用与原任务相同的足部接触规则。

原动作标记为腾空的帧保留未吸附地面的脚部目标，不施加地面支撑锚点，也不计入“静止悬浮”失败；穿地、自碰撞、限位和限速仍检查。腾空标记来自源动作几何估计，跳跃、越障及平台动作仍需结合原动作与场景复核，详见[腾空与地面支撑](docs/PIPELINE.md#腾空与地面支撑)。

## 查看与使用结果

输出根目录的 `selection.json` 记录结果选择，动作及检查报告位于 `frax/`；实际模式查看 `profile` 字段。

| 结果 | 含义 |
|---|---|
| `accepted` | 通过当前配置的运动学质量检查，生成 `training.npz` |
| `review` | 已生成完整动作，但仍有未通过项；查看 `frax/quality.json` 的 `flags` |
| `failed` / `input_error` / 中断或超时 | 转换未完成；查看执行记录和日志 |

完整结果包含 `motion.pkl`、`motion.npz`、`quality.json`、`identity.json` 和 `run.json`。预览动作使用米、弧度、根四元数 **XYZW**；训练导出的根四元数为 **WXYZ**，格式为 `root_joint_lossless_v1`，读取方式见 [输出格式](docs/INPUTS.md#输出格式)。

```sh
.venv/bin/dex-frax preview outputs/nobody/frax/motion.pkl \
  --output outputs/nobody/preview.mp4
.venv/bin/dex-frax explain outputs/nobody
```

`preview` 生成 MP4、GIF 和关键帧；`explain` 只读解释已有报告。播放成功或执行状态为 `complete`，均不代表质量通过。下游训练入口读取 `accepted.json` 的 `motions`，其中路径相对于输出根目录。

## 帧率与时间对齐

机器人输出固定 **50 Hz**，第 `i` 帧的播放时间是 `i / 50` 秒，帧号从 0 开始。

默认保持源动作时间尺度。仅 `refine --allow-local-slowdown` 允许将骨盆运动过快的片段放慢，**这会延长动作时长，并改变其与原视频或音乐的同步关系**。该选项不默认开启，续跑时须保持一致。

启用后，`source_time_s[i]` 表示输出第 `i` 帧对应的原人体时刻；它可以非均匀，不能当作机器人播放时钟。人体对照应按此映射插值，详见 [时间映射](docs/PIPELINE.md#帧率与时间映射)。

## 批量转换

批处理支持 BVH。先按[批处理说明](docs/BATCH.md)准备环境、生成带输入哈希的清单，再选择一种模式启动。新批次的输出目录必须不存在：

```sh
# 完整转换与检查（fast 是默认模式）
.venv/bin/dex-frax batch manifest.json outputs/batch-fast --budget 86400

# 需要窗口修复时，改用 refine；两条命令择一执行
.venv/bin/dex-frax batch manifest.json outputs/batch-refine \
  --mode refine --repair-budget 1800 --budget 86400 --workers auto
```

示例给整批 24 小时；`--repair-budget 1800` 只给每条动作的局部修复 30 分钟，不是每条完整转换的时限。不写 `--budget` 时，**整批默认仅运行 1800 秒，排队也计时**。磁盘默认预留 80 GiB；请按数据量和实际空间设置预算。单条时限、停止与续跑见[启动与预算](docs/BATCH.md#启动与预算)。

启动时先校验全部输入、准备模型缓存，再按内存预算并行派发正式任务。初次编译可能让 CPU 利用率暂时偏低；无须先手动跑一条校准，也无须另开一条“最大任务”。终端约每 30 秒打印进度；查看当前运行、等待和排队数量的方法见[查看进度与结果](docs/BATCH.md#查看进度与结果)。

### 并发、内存预算与复用

`--workers auto` 使用 CPU 配额及亲和性允许的逻辑核数作为上限；`--workers 32` 要求环境至少允许 32 个逻辑核。两者都不保证同时运行 32 条动作：实际数量还受内存预算限制。

| 用户关心的问题 | 当前行为 |
|---|---|
| 怎么决定启动几条？ | 给系统留出内存后，按每条动作的输出长度预测完整峰值，能放下多少就派发多少；编译开销另计 |
| 是否先串行试跑？ | 不需要。首批就是正式转换，同时给其中一条保留更大的完整流程预算，优先保障它向后推进 |
| 动作后面需要更多内存怎么办？ | 在安全阶段入口申请更大预算；不足时保留进程原位等待，已获许可的任务继续，任务结束后再派发队列 |
| 公用的是什么？ | 磁盘上的模型与 JAX 编译缓存供后续进程、批次复用；同一个 worker 也复用自身的模型和编译结果，无须额外开关 |
| 每条动作的工作内存也公用吗？ | 每个 worker 的求解数组和 JAX 工作内存各自独立；复用缓存主要省去重复准备，不会让 32 个进程只占一份内存 |

内存参数是调度估算，调低数字不会让求解器少用内存。默认按整台主机保留至少 10% 的内存，并持续学习已完成动作的实测峰值。阶段申请不能拦截库内部的每次分配；若实测突破预测，调度器会回收空闲进程，必要时把个别未完成动作放回队列重算。参数默认值、长度计算和硬上限见[资源设置](docs/BATCH.md#资源设置)，复用范围见[模型与编译缓存](docs/BATCH.md#模型与编译缓存)。

资源等待受整批总预算限制。预算耗尽、手动停止、磁盘不足及身份校验失败仍会结束本次执行；停止后按[续跑步骤](docs/BATCH.md#停止与续跑)处理。内存不足无需删除转换结果或缓存。上述多任务调度属于 `batch`，单文件 `convert` 不运行这套并发队列。

## 检查范围

质量检查覆盖配置中的限位、限速、自碰撞、地面、支撑、抖动及姿态指标。碰撞基于声明的凸几何与帧间有限采样；同侧脚—小腿在踝 pitch、roll 均处于模型限位内时按既定规则排除，跨腿和双脚检查保留。

`accepted` 的具体范围以 `quality.json` 为准。腿形、前臂轴向和根位置等部分相似度默认仅记录指标，未设硬门槛；本项目输出尚不构成动力学平衡、控制器跟踪或真机验证结果。

## 文档

- [输入、模型与输出格式](docs/INPUTS.md)
- [转换流程与验收标准](docs/PIPELINE.md)
- [批处理、资源与续跑](docs/BATCH.md)
- [修复与回归规则](docs/SAFETY_REPAIR_RULES.md)
- [版本与验证记录](docs/CURRENT_VERSION.md)
- [第三方来源与许可](THIRD_PARTY.md)
