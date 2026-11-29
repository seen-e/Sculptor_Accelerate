# 机械臂轨迹加速（Retime）工具

把遥操作采集的 LeRobot v3.0 数据集"加速"：吸盘取/放附近的保护窗口保持原速，其余部分在
**关节速度 / 加速度限制**内最多加速 `--frame-step` 倍，输出仍为 30 Hz 的完整 LeRobot 数据集
（state / action / 视频全部重建并对齐）。

所有脚本都用 isaaclab 环境的 Python 运行：

```bash
PY=/home/seene/miniconda3/envs/isaaclab/bin/python
cd /home/seene/data_test2
```

## 脚本一览

| 脚本 | 作用 | 输入 |
| --- | --- | --- |
| [retime_lerobot.py](retime_lerobot.py) | **主脚本**：整个 LeRobot 数据集做时间最优加速（含 EE 悬停剪切） | LeRobot 数据集目录 |
| [subsample_lerobot.py](subsample_lerobot.py) | 只抽帧的加速（不插值，每帧都是原始帧） | LeRobot 数据集目录 |
| [retime_ep.py](retime_ep.py) | 单条 EVT 轨迹加速（算法原型，retime_lerobot.py 沿用其核心） | `EVT五条轨迹_.../01_修改前_原始state30/EPxxx/state30.npz` |
| [check_sync.py](check_sync.py) | 检查图像与关节状态的时间延迟，对比加速前后 | LeRobot 数据集目录 |
| [isaac_show_lerobot.py](isaac_show_lerobot.py) | 在 Isaac Sim 里回放某个 episode，旁边显示数据集视频帧 | LeRobot 数据集目录 |
| [isaac_show_ep.py](isaac_show_ep.py) | 在 Isaac Sim 里对比单条 EVT 轨迹加速前后 | EVT 五条轨迹目录 |

---

## 一、速度 / 加速度限制在哪里修改

### YAML 配置（推荐）

主脚本自动读取脚本目录下的 [`config/config.yaml`](config/config.yaml)。文件内已列出所有现有运行参数，初始值与原有默认值相同；本配置仅用于 `retime_lerobot.py`。

首次使用 YAML，请在运行脚本的 Python 环境安装依赖：

```bash
python -m pip install "PyYAML>=6,<7"
```

修改配置中的 `src` 为数据集目录列表后，直接运行 `python retime_lerobot.py`；也可以保留 `src: null`，用命令行传入输入目录：

```bash
python retime_lerobot.py --src /path/to/dataset
python retime_lerobot.py --config config/config.yaml --src /path/to/dataset --frame-step 2
python retime_lerobot.py --no-config --src /path/to/dataset
```

优先级：**命令行参数 > YAML 配置 > 代码默认值**。`--no-config` 完全跳过配置；默认配置文件不存在时沿用代码默认值，显式指定的配置文件不存在则报错。配置文件路径、文件中的输入和输出相对路径均按运行命令时的工作目录解释；默认配置的位置始终按脚本目录查找。建议数据路径使用绝对路径。

YAML 键名使用下划线，例如 `frame_step` 对应 `--frame-step`。布尔值填写 `true` / `false`；六关节限制填写六元素列表。未知键、重复键、错误类型和错误列表长度会报错。配置中的可选限制 `null` 表示关闭。

布尔值也可在命令行双向覆盖：`--no-dwell-cut` / `--dwell-cut`、`--no-plot` / `--plot`、`--overwrite` / `--no-overwrite`。例如配置为 `no_plot: true` 时，可通过 `--plot` 临时恢复绘图。

### 命令行参数（临时覆盖配置）

```bash
$PY retime_lerobot.py --src openpi_sculptor_dataset/lerobot_20260918_fixed640_guard_12eps \
    --vmax-deg 63 36 90 108 162 162 \
    --amax-deg 120 60 90 96 192 192 \
    --margin 0.98 \
    --frame-step 3.0
```

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--vmax-deg` | 6 个关节（elfin_joint1~6）的**最大角速度**，单位 **deg/s**，必须给 6 个数 | `63 36 90 108 162 162` |
| `--amax-deg` | 6 个关节的**最大角加速度**，单位 **deg/s²**，必须给 6 个数 | `120 60 90 96 192 192` |
| `--margin` | 实际规划用 `margin × 限值`，留安全余量 | `0.98` |
| `--frame-step` | 保护窗口外的**最大加速倍数**（3 = 最多 3 倍速） | `3.0` |
| `--fit-fps` | 普通段的真实输入采样率；保护段仍逐帧保留 | `-1`（原流程） |

> 速度/加速度限值只约束机械臂 6 个关节；保护窗口内的帧原样保留，不受限值约束。

### 代码内置默认值

这些默认值只在参数没有被 YAML 或命令行指定时生效。通常直接修改 YAML 即可；使用 `--no-config` 可跳过 YAML。

各脚本中对应的 `argparse` 默认值位置：

- [retime_lerobot.py:72-75](retime_lerobot.py#L72-L75) — `--frame-step`、`--vmax-deg`、`--amax-deg`、`--margin`
- [subsample_lerobot.py:59-62](subsample_lerobot.py#L59-L62) — `--stride`（最大抽帧步长）、`--vmax-deg`、`--amax-deg`、`--margin`
- [retime_ep.py:38-42](retime_ep.py#L38-L42) — 同 retime_lerobot.py

代码内部会把 deg 转成 rad 使用（[retime_lerobot.py:107-108](retime_lerobot.py#L107-L108)：`V = np.deg2rad(args.vmax_deg)`，`A = np.deg2rad(args.amax_deg)`），一般不需要动这里。

### 其他相关参数（retime_lerobot.py）

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--guard-pre` / `--guard-post` | 吸盘事件前 / 后保护窗口长度（秒），窗口内保持 1 倍速 | `0.8` / `0.8` |
| `--pick-pressure` | 气压低于该值视为"取"事件 | `-30.0` |
| `--no-dwell-cut` | 关闭 EE 悬停剪切 | 默认开启剪切 |
| `--dwell-lin` / `--dwell-ang` | 末端线速度 < m/s 且角速度 < rad/s 视为悬停 | `0.01` / `0.1` |
| `--dwell-base-v` / `--dwell-base-w` | 底盘同时静止的阈值 | `0.02` / `0.05` |
| `--dwell-min` | 悬停至少持续多少秒才剪掉 | `0.3` |

---

## 二、数据路径怎么用

### 普通段低 FPS 输入：`--fit-fps`

```bash
python retime_lerobot.py --src /path/to/dataset --fit-fps 5 --subdiv 4 --encoder x264
```

也可在 `config/config.yaml` 中设置 `fit_fps: 5`。`-1` 或等于原始 FPS 时完全沿用原路径；正数且低于原始 FPS 时启用分段稀疏输入。`0`、其他负数、非有限数、高于源 FPS 的值会报错。输出 FPS 仍取数据集的原始 FPS。

处理顺序：

1. 用完整原始数据和现有检测方法确定取放保护区 `[L, R]`。检测沿用原始帧时钟，以免保存为 float32 的时间戳舍入使边界相对基线错一帧。
2. 在原始序列上识别悬停剪除，独立保存悬停保留索引。仅真实悬停被压缩时间；正常降采样不压缩输入点之间的时间。
3. 每个普通段从段首重新计时，每隔 `1/fit_fps` 秒选择最近真实帧，等距时取前一帧，去重并强制保留段首尾。使用实际选中帧的时间戳。保护区完整保留；若存在悬停剪除，同时强制保留剪除区间两端，避免混淆跳帧原因。
4. 各普通段独立拟合六轴路径，六轴共用选帧索引。至少 5 点时沿用平滑样条；2 点用线性插值，3～4 点用三次样条的短序列插值（3 点退化为抛物线）；单点直接保留。未选中普通段姿态不进入此路径拟合。完整原始数据拟合只服务于保护区检测，不作为稀疏段的路径。
5. 保留原有五次端点修正使路径端点等于实测姿态；每对相邻输入点恰好细分 `subdiv` 份，在该非均匀网格上求解。保护接头固定 `s_dot=1`；低 FPS 分支通过速度平方曲线的组合对齐输出时长，不再统一缩放保护端点倍率。该处理固定位置与倍率，**不强制拟合端点关节速度等于保护段记录速度**，速度差单独报告。
6. 普通段关节路径按 `fit_fps` 抽样拟合，视频则从原始 FPS 的真实图像中按时间就近匹配，可以重复使用；已剪除的悬停帧不参与匹配。保护段逐帧输出原始图像和状态，边界 L/R 的最终行仅由保护区输出。普通段非关节 action 的来源跟随悬停剪除后的原始图像序列；连续保护帧对保留原 action。

低 FPS 输出另外包含：

- `sampling_map.parquet`：每个原始帧的原始时间、`dwell_kept`、`fit_kept`、保护标记和悬停压缩后的规划时间，分别记录两种索引。
- `fit_plans/epXXX.json`：每段选帧、实际时间戳、细分网格、样条多项式系数、速度平方与路径加速度、接头速度检查，以及碰撞未验证标记。
- `retime_report.json` 的 episode 记录：普通段时长、独立密采样限值检查、图像姿态误差和接头速度差。密采样不用于重新拟合或优化。

稀疏网格上的限值满足不代表网格之间也满足，现有 TOPP 的不可行回退也会被记录；`dense_effective_limits_passed` 为 false 时不能将该结果视为限值验收通过。没有可靠场景、整臂和所携货箱几何时，碰撞检查标记为未验证，包括可能的窄间隙。

测试：`python -m unittest discover -s tests -v`。实验比较脚本 `compare_fit_fps_run.py` 对基线与 5 FPS 输出做独立密采样、边界/选帧检查、视频检查并生成报告；默认详细比较 episode 0、9、22、23。

### 在原有网格上加入关节角极值：`--grid-extrema`

```bash
python retime_lerobot.py --src /path/to/dataset --fit-fps -1 --subdiv 4 --grid-extrema --encoder x264
```

也可在 `config/config.yaml` 设置 `grid_extrema: true`；默认 `false` 保留基线行为，CLI `--no-grid-extrema` 可以覆盖 YAML 关闭。该功能也支持低 `fit_fps`，本轮对照实验使用原始 FPS。

- 在普通段的最终路径（样条加端点位置修正）上，对六个关节分别求一阶导数的分段多项式根，只保留导数变号的角度波峰、波谷；恒定区间不产生无限多个点，驻点拐点不作为极值加入。
- 六轴极值位置合并到原有网格，保留全部基础节点、路径和保护边界。`subdiv` 定义基础细分份数，开启该功能后每个输入区间可有额外节点。新增点只用于求解，不成为新的实测拟合输入，也不对应新增原始图片。
- 分段多项式在局部 `[0, 1]` 坐标求根；仅按 `1e-9` 秒容差合并近重合点，原有节点优先保留。常数区间判定使用浮点精度级的系数容差，不设运动幅度筛选阈值。
- 原始 FPS 分支在 `retime_report.json` 的 episode `grid_extrema` 中记录每段六轴极值、实际新增节点、节点数量和最小步长；低 FPS 分支在 `fit_plans/epXXX.json` 的运动段中记录同样的信息。

增加角度极值点不等于消除加速度超限。该开关不修改原有保护边界约束放宽和不可行回退逻辑，也不会自动补加速度峰值点。应检查节点内部的速度、加速度；特别短的新增区间也需要关注数值稳定性。

`compare_grid_extrema.py --run RUN_DIR --source SOURCE --baseline BASELINE_DATASET` 对 `RUN_DIR/extrema` 的导出数据和基线逐 episode 重算、验证路径不变、原节点保留及极值纳入，再独立密采样每个求解区间 201 点，分别报告配置上限、margin 目标、保护接头和不可行回退情况，并生成 HTML 报告。该比较脚本当前面向本实验的 30 FPS 数据。

### 输入：`--src`

`--src` 指向一个（或多个）**LeRobot v3.0 数据集目录**，目录下应有 `meta/info.json`、`data/`、`videos/`：

```text
openpi_sculptor_dataset/
└── lerobot_20260918_fixed640_guard_12eps/
    ├── meta/        (info.json, episodes/, stats.json, tasks.parquet)
    ├── data/
    └── videos/
```

```bash
# 处理单个数据集
$PY retime_lerobot.py --src openpi_sculptor_dataset/lerobot_20260918_fixed640_guard_12eps

# 一次处理多个 / 全部数据集（shell 通配符展开成多个路径）
$PY retime_lerobot.py --src openpi_sculptor_dataset/lerobot_*

# 任意位置的数据集，用绝对路径即可
$PY retime_lerobot.py --src /path/to/my_lerobot_dataset
```

### 输出：`--out-root`

- **不指定**时，输出到 `<src 的上级目录>_retime/<数据集名>_retime/`，例如：
  `openpi_sculptor_dataset/lerobot_xxx` → `openpi_sculptor_dataset_retime/lerobot_xxx_retime/`
- **指定** `--out-root /some/dir` 时，输出到 `/some/dir/<数据集名>_retime/`
- 输出目录已存在会跳过，加 `--overwrite` 覆盖。处理过程中先写到 `*.partial`，全部成功后才改名。

输出内容：

```text
lerobot_xxx_retime/
├── meta/ data/ videos/     加速后的完整 LeRobot 数据集，可直接用于训练
├── frame_map.parquet       每个新帧对应的原始时间 source_time_s、原始帧号、速度倍率、是否保护帧
├── retime_report.json      每个 episode 的加速比、速度/加速度利用率、图像时间偏差
└── plots/epXXX_retime.png  每个 episode 的加速倍率、v/Vmax、a/Amax 曲线（--no-plot 跳过）
```

### 运行性能相关参数

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `--workers` | 并行处理 episode 的进程数 | `16` |
| `--jobs` | 并行视频重编码数 | `6` |
| `--encoder` | `nvenc`（需 NVIDIA GPU）或 `x264`（CPU） | `nvenc` |
| `--qp` | 视频编码质量，越小越好 | `18` |
| `--verify` | 每个数据集抽查多少个 episode 做像素校验，0 关闭 | `2` |

### 其他脚本的路径

- **subsample_lerobot.py**：与 retime_lerobot.py 相同，用 `--src` / `--out-root`，默认输出到 `<src 上级>_<mode>_s<stride>/<数据集名>_<mode>_s<stride>/`（如 `openpi_sculptor_dataset_variable_s3/`）。
- **retime_ep.py**：输入路径写死在 [retime_ep.py:30](retime_ep.py#L30)（`SRC = EVT五条轨迹_state修改前后_20261106/01_修改前_原始state30`），用 `--ep 35` 选轨迹，`--out` 指定输出目录（默认 `modified_v1/EPxxx/`）。换数据源需改第 30 行。
- **check_sync.py / isaac_show_lerobot.py**：用 `--dataset` 指定数据集目录，例如：

```bash
ORIG=openpi_sculptor_dataset/lerobot_20260918_fixed640_guard_12eps
RT=openpi_sculptor_dataset_retime/lerobot_20260918_fixed640_guard_12eps_retime

# 对比加速前后图像-关节延迟
$PY check_sync.py --dataset $ORIG $RT --eps 0 1 2 3

# Isaac Sim 中按原始时间对齐回放，检查轨迹是否一致
$PY isaac_show_lerobot.py --dataset $RT --ref $ORIG --ep 0 --sync source --start 30 --end 60
```

> 注意：isaac_show_*.py 中的机器人模型路径 `ROBOT_USD` 写死为 `/home/seene/Tele_Isaac/...`，换机器时需要修改。

---

## 三、常用示例

### 连续区间检查与前向倍率二分（实验开关）

`--continuous-limits`（配置项 `continuous_limits: true`）启用连续关节限值规划；
默认关闭，`--no-continuous-limits` 可覆盖配置。适用于默认 FPS 和 `--fit-fps` 路径，
也可与 `--grid-extrema` 同用；目前不支持叠加 jerk 或底盘加速度限制，传入时明确报错。

当前节点的倍率确定后，试探下一节点的倍率。整段超限时，先找到已确认合格的较低倍率，
然后在它与已确认超限的较高倍率之间二分，最后返回合格的一侧。每个候选值通过
`u = (下一节点倍率² - 当前节点倍率²) / (2 Δs)` 换算。检查所有六轴在整个区间的速度和
加速度多项式极值，包括样条分段边界与位置修正分段边界；并非仅检查网格端点。
倍率更低也可能因减速过猛而不合格，因此不能把任意低倍率当作合格下界。

`--bisection-u-tol` / `bisection_u_tol` 默认 `0.001`：相邻两次二分试探的
`|u_next-u_previous| < bisection_u_tol` 时提前停止，仍返回已经通过整段限值检查的候选值。
可以设为 `0.0001` 等更小值；`0` 关闭这项提前停止，沿用原来的精度条件和每轮最多 48 次。
这里比较的是试探值，而不是可能连续不变的合格端点；阈值不用于放宽速度或加速度约束。
当前路径参数 s 使用原始时间单位，因此此 u 差值的单位是 1/s。
后向重算时，对同一区间完全相同的起点倍率、候选范围、搜索方向和阈值复用已验证的成功结果；
改变范围或起点后，旧候选必须重新通过当前整段约束检查，才能作为搜索起点；最终连续极值验证仍完整执行。
若已知合格/超限两端的 u 差值已经小于阈值，也直接结束，该条件比相邻试探差值更严格。

局部找不到合格值时，将超限位置作为额外不等式约束反馈给后向计算；不改变拟合路径或基础网格，
不放宽保护边界限值，也不输出不可行回退值。30 FPS 时间对齐使用可行平方倍率序列的凸组合，
保留固定接头倍率并重新验证。多项式数值求根的相对限值容差为 `2e-8`。
有 episode 规划失败时，中止最终数据集导出，原因写入 `.partial/planning_failures.json`。

这项检查覆盖普通运动段及其自身端点侧。保护段原始运动、保护接头的速度连续性、最终 state/action
离散差分和碰撞情况仍需单独验证；普通段通过不能解释为整条 episode 可直接用于机器人执行。

```bash
$PY retime_lerobot.py --src ... --continuous-limits --out-root /data/retime_continuous
```

```bash
# 默认参数加速全部数据集
$PY retime_lerobot.py --src openpi_sculptor_dataset/lerobot_*

# 更保守：最多 2 倍速，速度/加速度限值留 10% 余量，保护窗口加长到 1 秒
$PY retime_lerobot.py --src openpi_sculptor_dataset/lerobot_20260918_fixed640_guard_12eps \
    --frame-step 2 --margin 0.9 --guard-pre 1.0 --guard-post 1.0 \
    --out-root /data/retime_conservative --overwrite

# 没有 NVIDIA GPU 时用 CPU 编码
$PY retime_lerobot.py --src ... --encoder x264
```
