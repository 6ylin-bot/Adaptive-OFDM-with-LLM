# LLM-Assisted Adaptive OFDM System with USRP

基于双 USRP 和本地大语言模型的自适应 OFDM 实验系统。MATLAB App 负责实时信号收发、同步、解调、性能测量与可视化；Python 控制器通过 TCP/JSON 获取链路状态，结合本地 Ollama 模型与确定性安全规则，在线调整调制阶数、FFT 长度及收发增益。

> 项目状态：科研原型。当前版本主要用于实验室环境下的功能验证和演示，不建议直接用于生产系统或未经许可的射频环境。

## 系统目标

系统按照以下优先级进行自适应控制：

1. 首先满足 `SNR >= 24 dB` 且 `BER <= 1e-3` 的可靠性约束；
2. 在链路质量允许时，提高调制阶数或 FFT 长度以提升有效吞吐量；
3. 吞吐量达到当前上限且仍有充足链路余量时，逐步降低收发增益；
4. 对弱信道、严重误码、疑似饱和及无效测量值执行保护或降级操作。

## 系统架构

```mermaid
flowchart LR
    A["Python 自适应控制器"] <-->|"TCP/JSON :40000"| B["MATLAB App"]
    A <-->|"Ollama /api/chat"| C["本地大语言模型"]
    B --> D["TX USRP"]
    E["RX USRP"] --> B
    D -. "无线 OFDM 链路" .-> E
```

一次典型控制周期如下：

1. MATLAB App 发送并接收 OFDM 帧，计算 SNR、EVM、BER、载荷速率和估算 Goodput；
2. Python 每 5 秒读取一次状态，并判断当前属于弱信道、良好信道、严重误码、余量过大或疑似饱和等状态；
3. 状态连续出现达到指定次数且不处于冷却期时，调用本地大模型生成 JSON 决策；
4. 决策在下发前经过参数范围、单步变化、目标函数和 FFT 防振荡保护；
5. 大模型不可用、输出非法或调用超时时，系统自动使用规则控制器兜底。

## 仓库结构

```text
.
├── RIS_USRP09_english_version_bitrate.mlapp
├── ofdm_llm_controller_adaptive_v5.py
└── README.md
```

| 文件 | 作用 |
| --- | --- |
| `RIS_USRP09_english_version_bitrate.mlapp` | MATLAB App Designer 程序；控制两台 USRP，生成与解调 OFDM 信号，显示性能指标，并在 TCP 40000 端口提供控制接口。 |
| `ofdm_llm_controller_adaptive_v5.py` | Python 控制器；轮询 MATLAB 状态，调用 Ollama 模型，验证决策并下发自适应参数。 |

## 主要功能

- 双 USRP OFDM 实时收发，当前硬件平台配置为 `X310`；
- QAM 调制、帧同步、CFO 校正、信道估计与频域均衡；
- 实时显示接收功率、频谱、CFR、CIR、星座图和 EVM 曲线；
- 输出 SNR、EVM、BER、Payload Rate、Estimated Goodput、PAPR、CFO、TX 欠载及 RX 溢出；
- 在线切换调制阶数、FFT 长度、TX Gain 和 RX Gain；
- 调制与部分 OFDM 参数采用运行时重构，减少不必要的硬件重启；
- 大模型决策、确定性规则兜底、动作冷却、连续状态确认和 FFT 反向调整锁。

## 环境要求

### 硬件

- 2 台 NI USRP-2943R / Ettus X310 兼容设备，分别作为发射端与接收端；
- 与工作频段匹配的天线及射频连接组件；
- MATLAB 主机与两台 USRP 之间的以太网连接；
- 一台可运行 Ollama 的计算设备。Ollama 可以与 MATLAB/Python 同机，也可以部署在局域网内的另一台设备上。

### 软件

- MATLAB：建议使用 R2023b；
- Communications Toolbox；
- Communications Toolbox Support Package for USRP Radio；
- Python 3.9 或更高版本；
- Python 第三方依赖：`requests`；
- Ollama，以及代码中配置的模型 `qwen3.5:35b`。

> `.mlapp` 元数据显示该文件由 MATLAB R2023b Update 3 保存。其他版本可能可以打开，但建议协作者优先使用相同或更高的兼容版本。

## 首次配置

### 1. 获取代码并安装 Python 依赖

```bash
git clone <repository-url>
cd <repository-directory>

python -m venv .venv
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install requests
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install requests
```

### 2. 准备 Ollama 模型

在 Ollama 所在设备上确认服务已启动，并拉取模型：

```bash
ollama pull qwen3.5:35b
ollama list
```

如果模型名称或规模不同，请同步修改 Python 文件中的 `MODEL_NAME`。

### 3. 修改 Python 连接配置

打开 `ofdm_llm_controller_adaptive_v5.py`，检查文件开头的配置：

```python
MATLAB_IP = "127.0.0.1"
MATLAB_PORT = 40000

OLLAMA_IP = "192.168.1.109"
OLLAMA_CHAT_URL = f"http://{OLLAMA_IP}:11434/api/chat"
MODEL_NAME = "qwen3.5:35b"
```

| 配置项 | 当前值 | 何时修改 |
| --- | --- | --- |
| `MATLAB_IP` | `127.0.0.1` | Python 与 MATLAB 不在同一台机器时，改为 MATLAB 主机的局域网 IP。 |
| `MATLAB_PORT` | `40000` | 仅当 MATLAB App 监听端口也同步修改时再更改。 |
| `OLLAMA_IP` | `192.168.1.109` | 改为实际运行 Ollama 的设备 IP；同机运行可使用 `127.0.0.1`。 |
| `MODEL_NAME` | `qwen3.5:35b` | 改为 `ollama list` 中实际存在的模型名称。 |

如需改变控制目标、时间间隔或安全边界，可继续调整文件顶部的阈值常量。建议在提交代码时说明阈值变化及对应实验条件。

### 4. 配置 MATLAB App 与 USRP

1. 为 MATLAB 主机网卡配置能够访问两台 USRP 的静态地址；
2. 给两台 USRP 上电，并确认网络连通；
3. 在 MATLAB 中打开 `RIS_USRP09_english_version_bitrate.mlapp`；
4. 根据实际硬件填写 App 左侧参数。

当前 App 默认值如下：

| 参数 | 默认值 |
| --- | ---: |
| TX USRP IP | `192.168.10.11` |
| RX USRP IP | `192.168.10.4` |
| 中心频率 | `2.4 GHz` |
| TX Gain | `10 dB` |
| RX Gain | `10 dB` |
| FFT Length | `64` |
| 采样率 | `1 MHz`，当前在代码中固定 |

请确保所用频率符合当地法规和实验室授权。首次联调建议从较低增益开始，并在受控环境中进行。

## 运行方法

推荐按以下顺序启动：

1. 启动两台 USRP 并确认网络正常；
2. 启动 Ollama 服务并确认模型可用；
3. 在 MATLAB 中运行 App，确认 Metrics 区域出现 TCP 服务已在 40000 端口启动的提示；
4. 保持 MATLAB App 打开，在终端运行：

```bash
python ofdm_llm_controller_adaptive_v5.py
```

5. 按提示输入：

```text
start
```

Python 控制器将依次预热大模型、向 MATLAB 发送 `start_monitor`、等待首批有效链路指标，然后进入自适应控制循环。硬件与信道初始化最长等待 120 秒。

使用 `Ctrl+C` 结束实验。控制器会向 MATLAB 发送停止命令，并释放 USRP 资源。也可以在 MATLAB App 中手动停止监测后再关闭窗口。

## 当前控制范围

| 参数 | Python 控制器允许值 | 调整规则 |
| --- | --- | --- |
| 调制阶数 | `4`、`16`、`64` | 每次最多升降一级。 |
| FFT Length | `64`、`128`、`256`、`512` | 每次最多升降一级；反向调整默认锁定 60 秒。 |
| TX Gain | `0`–`30 dB` | 每次最多变化 `2 dB`；常规软上限为 `24 dB`。 |
| RX Gain | `0`–`30 dB` | 每次最多变化 `2 dB`；常规软上限为 `24 dB`。 |

MATLAB App 本身还接受 `2-QAM` 并在下拉框中提供 `1024` 点 FFT，但 v5 Python 控制器有意将自适应范围限制为上表中的集合。若要扩展范围，应同时检查 MATLAB 帧结构、控制器合法值、提示词和保护逻辑。

## TCP/JSON 控制接口

MATLAB App 使用换行符分隔的 JSON 消息，监听 `0.0.0.0:40000`。每个 TCP 连接发送一条命令，并接收一条 JSON 响应。

| 动作 | 请求示例 | 说明 |
| --- | --- | --- |
| 获取状态 | `{"action":"get_status"}` | 返回运行状态、FFT、增益、调制阶数、SNR、EVM、BER、Payload Rate 和 Goodput。 |
| 启动监测 | `{"action":"start_monitor"}` | 启动 OFDM 收发与性能监测。 |
| 停止监测 | `{"action":"stop_monitor"}` | 停止监测并释放 USRP 对象。 |
| 更新调制 | `{"action":"update_modulation","mod":16}` | 在线切换调制阶数。 |
| 更新 OFDM 参数 | `{"action":"update_ofdm_params","fft_len":128,"tx_gain":12,"rx_gain":12}` | 更新 FFT 长度与收发增益。 |

状态响应格式示例（数值仅作说明）：

```json
{
  "status": "success",
  "is_running": true,
  "fft_len": 128,
  "tx_gain": 12,
  "rx_gain": 12,
  "mod": 16,
  "snr": 29.4,
  "evm": 3.39,
  "ber": 0.0,
  "payload_rate_mbps": 2.851,
  "estimated_goodput_mbps": 2.851
}
```

## 关键控制参数

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `SNR_REQUIREMENT` | `24.0` | 最低目标 SNR。 |
| `BER_REQUIREMENT` | `1e-3` | 最大目标 BER。 |
| `THROUGHPUT_UPGRADE_SNR` | `28.0` | 允许提高吞吐量的 SNR 门限。 |
| `THROUGHPUT_UPGRADE_BER` | `1e-5` | 允许提高吞吐量的 BER 门限。 |
| `MONITOR_INTERVAL_SEC` | `5` | MATLAB 状态轮询周期。 |
| `ACTION_COOLDOWN_SEC` | `10` | 参数调整后的动作冷却时间。 |
| `LLM_DECISION_INTERVAL_SEC` | `10` | 大模型调用的最小时间间隔。 |
| `LLM_TIMEOUT_SEC` | `60` | 单次决策超时时间。 |
| `FFT_REVERSAL_LOCK_SEC` | `60` | FFT 反向调整锁定时间。 |

## 常见问题

### Python 提示 MATLAB 连接被拒绝

- 确认 MATLAB App 已经运行，而不仅是处于编辑状态；
- 确认 App 的 Metrics 区域显示 TCP 40000 端口启动成功；
- 确认 `MATLAB_IP` 和 `MATLAB_PORT` 配置正确；
- 检查主机防火墙；
- 避免同时运行多个 App 实例占用同一端口。

### MATLAB 提示 USRP 连接失败

- 检查设备供电、网线、USRP IP 和主机静态 IP；
- 确认两台设备均可从 MATLAB 主机访问；
- 确认 USRP 支持包已安装，且固件/FPGA 镜像与当前 MATLAB 版本兼容；
- 关闭可能占用同一 USRP 的其他 MATLAB、GNU Radio 或 UHD 进程。

### Ollama 调用超时或模型不存在

- 在 Ollama 设备上运行 `ollama list`，核对模型名称；
- 检查 `OLLAMA_IP:11434` 是否可从 Python 主机访问；
- 首次加载 35B 模型可能耗时较长，程序已为预热阶段设置更长超时；
- 模型不可用时，程序仍会继续运行，并在需要决策时使用规则控制器兜底。

### 指标长时间为 NaN 或系统无法锁定

- 检查收发天线方向、距离、中心频率及增益；
- 确认 TX/RX 使用相同的采样率和中心频率；
- 查看 App 中的 CFO、TX 欠载和 RX 溢出计数；
- 从 `4-QAM + FFT 64 + 较低增益` 的保守配置开始排查。

### App 中的校徽图片未显示

App 当前引用外部文件 `nanjing-university-of-posts-and-telecommunications.png`。该图片不是核心运行依赖；若仓库中未包含它，可以将图片放到 `.mlapp` 同级目录，或在 App Designer 中删除/替换对应 `ImageSource`。

## 协作建议

- 从功能分支开发，并通过 Pull Request 合并到主分支；
- 不要直接提交个人设备 IP、临时模型名称或未经说明的实验阈值；
- 每次修改控制策略时，记录测试场景、初始参数、SNR/BER/EVM 变化和最终动作；
- MATLAB 与 Python 的接口字段发生变化时，必须同步修改两端并更新本 README；
- 建议后续增加 `requirements.txt`、独立配置文件、实验日志目录及自动化接口测试；
- 当前 TCP 接口无身份认证或加密，只应在可信实验室网络中使用。

## 后续拓展

- 将 MATLAB 中的 OFDM 信号处理与 USRP 控制逐步迁移到 Python，使系统能够完整部署到 NVIDIA DGX Spark；
- 将硬件参数、模型地址、控制阈值和实验场景移出源码，形成统一配置文件；
- 增加更多可控通信参数和更完善的跨参数联合优化策略；
- 建立规则控制、纯大模型控制和混合安全控制的可重复对比实验与性能评估；
- 增加结构化实验日志、前端可视化、自动回放及异常恢复能力。

## License

本仓库暂未声明开源许可证。在公开分发或允许外部复用前，请根据合作方式补充合适的 `LICENSE` 文件。
