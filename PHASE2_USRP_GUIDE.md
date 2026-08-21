# Phase 2：USRP 硬件测试指引

> 目标：把 `SimulatedChannel`（仿真信道）换成真实 USRP 收发，其余代码
> （监控循环 / 指标 / TCP API / GUI）**全部不变**。
>
> **状态（2026-08-18）：`UsrpChannel` 已实现**（`api/usrp_channel.py`），
> `main.py` / `run_gui.py` **只走真实 USRP，无仿真回退**；仿真仅存在于
> `tests/sim_channel.py` 供自动化测试。出错会打印完整 traceback / 弹窗。
> 本节剩余工作是：装 UHD 运行时 → 接硬件 → 跑测试清单。

## 0. 现状回顾

`api/channel.py` 中的 `SimulatedChannel` 只有 1 个接口方法，硬件版实现同样的接口即可：

```python
class SimulatedChannel:
    def transmit_receive(self, tx_frame: np.ndarray) -> np.ndarray:
        # 返回接收到的 1-D 复样本（长度 = 延迟 + 帧长）
```

`MonitorThread`（`api/server.py`）每帧调用它一次，然后交给
`OfdmSystem.process_frame` 做同步/CFO/均衡/指标。所以硬件接入点非常集中。

## 1. 硬件与网络（与 MATLAB App 相同的配置）

| 项 | 值 |
| --- | --- |
| TX USRP | X310 / NI USRP-2943R，IP `192.168.10.11` |
| RX USRP | X310 / NI USRP-2943R，IP `192.168.10.4` |
| 主机网卡 | 静态 IP，`192.168.10.x` 网段（与两台 USRP 互通） |
| 中心频率 | 2.4 GHz（实验室授权频段） |
| 采样率 | 1 MHz（MasterClockRate 200 MHz，插值/抽取 200） |
| 帧长 | 100000 样本/帧 |

先**射频线缆直连** TX→RX 自环调试，确认同步/CFO/SNR 正常后再上天线。

## 2. 软件依赖（关键：必须先装 UHD 运行时）

```powershell
pip install uhd          # Python 绑定（已装 4.10.0）
```

- `pip install uhd` 只提供 Python 绑定，**在 Windows 上还必须单独安装 UHD
  运行时**（`uhd.dll`）。本机当前没有 `uhd.dll`，`import uhd` 会报
  `DLL load failed`。
- 安装方法（二选一）：
  1. **Ettus UHD Windows 安装器**（推荐）：从
     `https://files.ettus.com/uhd/` 下载 UHD 4.x Windows installer 并安装，
     装完把 `C:\Program Files\UHD\bin` 加入 PATH（或设置环境变量
     `UHD_PKG_DIR` 指向该目录）。
  2. 使用已安装 UHD 的机器上的 `uhd.dll`：把它所在目录加入 PATH。
- 核对：`python -c "import uhd; print(uhd.__version__)"` 不再报 DLL 错误；
  `uhd_usrp_probe`（或 `python -m uhd.usrp.usrp_probe`）能发现两台设备。
- 版本要与 X310 固件兼容（建议 UHD 4.x + 最新固件/FPGA 镜像）。

## 3. 实现（已就绪：api/usrp_channel.py）

`UsrpChannel` 已完整实现，接口与 `SimulatedChannel` 相同（`transmit_receive`
返回一帧 100000 复样本），并内置：
- 与 MATLAB App 相同的 SDR 配置：X310、MasterClockRate 200 MHz、采样率
  1 MHz（插值/抽取 200）、CenterFrequency、Gain、Channel 1；
- `underrun_count` / `overrun_count`（TX 欠载 / RX 溢出，GUI 直接显示）；
- `configure()`：Start 时按 UI 值应用（IP/频率变了会重连，镜像 MATLAB 每次
  Start 重建 SDR 对象）；`set_gain()`：无缝重构时实时写入增益。

（以下是历史骨架，供参考，无需再实现。）

```python
# api/channel.py 里新增（或新文件 api/usrp_channel.py）
import numpy as np
import uhd

class UsrpChannel:
    """与 SimulatedChannel 相同接口，驱动两台 USRP。"""

    def __init__(self, tx_ip="192.168.10.11", rx_ip="192.168.10.4",
                 center_freq=2.4e9, tx_gain=10.0, rx_gain=10.0,
                 sample_rate=1e6, master_clock_rate=200e6, frame_len=100000):
        self.sample_rate = sample_rate
        self.frame_len = frame_len
        # TX
        self.tx = uhd.usrp.MultiUSRP(f"addr={tx_ip}")
        self.tx.set_master_clock_rate(master_clock_rate)
        self.tx.set_tx_rate(sample_rate)
        self.tx.set_tx_freq(center_freq)
        self.tx.set_tx_gain(tx_gain)
        # RX
        self.rx = uhd.usrp.MultiUSRP(f"addr={rx_ip}")
        self.rx.set_master_clock_rate(master_clock_rate)
        self.rx.set_rx_rate(sample_rate)
        self.rx.set_rx_freq(center_freq)
        self.rx.set_rx_gain(rx_gain)
        # 流
        self.tx_streamer = self.tx.get_tx_stream(
            uhd.usrp.StreamArgs("fc32", "sc16"))
        self.rx_streamer = self.rx.get_rx_stream(
            uhd.usrp.StreamArgs("fc32", "sc16"))
        self.rx_metadata = uhd.types.RXMetadata()
        self.tx_metadata = uhd.types.TXMetadata()

    def transmit_receive(self, tx_frame: np.ndarray) -> np.ndarray:
        # TX：把整帧写成 fc32（可拆包为 sc16 提升吞吐）
        tx_buffer = np.ascontiguousarray(tx_frame.astype(np.complex64))
        self.tx_streamer.send(tx_buffer, self.tx_metadata)
        # RX：收满一帧
        rx_buffer = np.zeros(self.frame_len, dtype=np.complex64)
        self.rx_streamer.recv(rx_buffer, self.rx_metadata)
        return rx_buffer.astype(np.complex128)  # 1-D，供 process_frame 使用

    def set_gain(self, tx_gain=None, rx_gain=None):
        if tx_gain is not None:
            self.tx.set_tx_gain(tx_gain)
        if rx_gain is not None:
            self.rx.set_rx_gain(rx_gain)

    def release(self):
        self.tx_streamer = None
        self.rx_streamer = None
```

> 注意：真实 USRP 收上来的样本**不是**把整帧发出去就能恰好收到一帧——需要
> 在 `transmit_receive` 里做"连续收发"：发送端持续发 `tx_frame`，接收端持续收，
> 每帧把 `frame_len` 个样本交给 `process_frame`（帧同步会自行找到包起始）。
> 这与 MATLAB App 的行为一致（`tx(tx_frame)` + `rx()` 循环）。

## 4. 运行方式（默认已是真实 USRP）

```powershell
python main.py            # 无头：TCP API :40000，真 USRP
python run_gui.py         # GUI：真 USRP
```

`main.py` / `run_gui.py` 只构造 `UsrpChannel`；若 UHD 运行时缺失或设备不通，
会打印完整 traceback（GUI 弹窗）并退出——方便直接查验错误。

## 5. 测试清单（建议顺序）

1. **冒烟**：`python -c "import uhd"` + `uhd_usrp_probe` 能看到两台设备。
2. **线缆自环**：TX→RX 直连，`run_gui.py` 点开始，看是否锁定、SNR 是否 >20 dB、
   BER 是否 <1e-3。
3. **与 MATLAB 版并跑对比**：相同参数（4-QAM/FFT64/同增益/同频点），对比
   SNR/EVM/BER 量级一致。
4. **在线重构**：通过 `ofdm_llm_controller_adaptive_v5.py` 下发
   `update_modulation` / `update_ofdm_params`，观察链路跟随。
5. **天线上电**：确认授权频段与功率，先低增益（TX 6-10 dB）逐步调高。

## 6. 常见问题

- **USRP 连接失败**：检查 IP/网线/固件；`uhd_usrp_probe` 能发现设备再继续。
- **欠载/溢出**：发送/接收线程要快；若 `tx_streamer.send` 返回 `underflow`，
  说明送数太慢——可把 TX 帧预生成（`tx_frame` 固定，不用每帧重建）。
- **EVM 偏高/星座发散**：先查增益是否过大（ADC 饱和）或过小（SNR 不足）；
  再确认 TX/RX 频率一致、时钟同步。
- **帧不同步**：确认两机采样率一致（都 1 MHz）；线缆自环应先通过。
