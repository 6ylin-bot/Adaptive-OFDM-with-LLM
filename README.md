# Adaptive OFDM —— 纯 Python 版（MATLAB 1:1 迁移）

将 MATLAB App（`RIS_USRP09_english_version_bitrate.mlapp`）完整迁移为
**纯 Python** 系统：OFDM 信号处理内核、TCP/JSON 控制接口、PySide6 GUI、
真实 USRP 硬件收发（Phase 2），并与 MATLAB R2025b 做了逐点 1:1 验证。

> 运行链路**只有 Python**；MATLAB 仅存在于 `cross_check/matlab/run_reference.m`
> （跨语言对比测试用的参考脚本）与 `work/`（提取的源码参考资料），不参与运行。

## 目录结构

```text
adaptive_ofdm_python/
├── ofdm/               # 纯 numpy 信号处理内核（与 MATLAB 1:1）
│   ├── qam.py          #   QAM 调制/解调（Gray + UnitAveragePower）+ de2bi
│   ├── dsp_utils.py    #   lfilter / hann(periodic) / polyfit1
│   ├── ofdm_core.py    #   OFDM 调制/解调 + 帧构造（preamble/训练/载荷/gap）
│   ├── rx.py           #   接收流水线（同步/CFO/信道估计/均衡/相位漂移/EVM/SNR/BER）
│   └── system.py       #   OfdmSystem：TX+RX + 无缝重构（切调制/FFT/增益）
├── api/
│   ├── usrp_channel.py # UsrpChannel：真实 USRP 收发（唯一生产信道，Phase 2）
│   └── server.py       # TCP/JSON API（:40000，对接 LLM 控制器）+ 监控循环
├── gui/
│   ├── plots.py        # 纯 Qt 绘图控件（折线/散点/茎图/基线，无 matplotlib 依赖）
│   └── main_window.py  # 主窗口（复刻 MATLAB App：左面板 + 6 图 + Metrics）
├── cross_check/        # MATLAB ↔ Python 跨语言对比（详见其 README）
│   ├── matlab/run_reference.m
│   ├── python/run_python.py
│   └── compare.py
├── docs/PHASE2_USRP_GUIDE.md   # USRP 硬件测试指引
├── main.py             # 无头入口：TCP API + 真实 USRP
├── run_gui.py          # GUI 入口
├── tests/              # 33 项测试（零依赖运行器）+ 测试专用仿真信道 sim_channel.py
├── requirements.txt
└── .gitignore
```

## 环境要求

- Python 3.9+
- 依赖（见 `requirements.txt`）：`numpy`、`PySide6`、`uhd`
- **硬件运行**还需安装 Ettus **UHD 运行时**（`uhd.dll`，Windows 安装器，
  把 `C:\Program Files\UHD\bin` 加入 PATH）——MATLAB 支持包内部的 UHD 不通用。
- 两台 X310 / NI USRP-2943R，静态 IP：TX `192.168.10.11`、RX `192.168.10.4`，
  采样率 1 MHz（主时钟 200 MHz，插值/抽取 200），中心频率默认 2.4 GHz。

### UHD 是什么？

**UHD**（USRP Hardware Driver）是 Ettus Research 为 USRP 软件无线电提供的**硬件驱动层**，做三件事：

1. **发现与配置**：枚举网内的 USRP（如 X310），设置主时钟/采样率/中心频率/增益；
2. **收发数据**：把基带 I/Q 复样本经网口流式发到 TX、从 RX 收回——本项目 `UsrpChannel` 干的就是这个；
3. **时钟/时间同步**：多设备间同步采样时钟与触发。

对应本项目：`pip install uhd` 装的是 **Python 绑定**，真正干活的 `uhd.dll`（UHD 运行时）需单独安装；`api/usrp_channel.py` 通过这套绑定控制两台 X310 完成"发一帧、收一帧"。

## 运行

```powershell
# 1) 安装依赖
python -m pip install -r requirements.txt

# 2) 无头模式：TCP API :40000（供 ofdm_llm_controller_adaptive_v5.py 连接）
python main.py

# 3) GUI
python run_gui.py

# 4) 测试（33 项；USRP 项无硬件自动跳过）
python tests\run_all.py
```

> 无仿真回退：生产路径只走真实 USRP。UHD 运行时缺失或设备不通时会打印完整
> traceback（GUI 弹窗）并退出，方便查验。仿真仅存在于 `tests/sim_channel.py`
> 供自动化测试使用。

## 与 MATLAB 的 1:1 验证

- 跨语言对比：`cross_check/`——MATLAB 用与 App 相同的信号链生成黄金数据，
  Python 用相同输入重建帧并处理，`compare.py` 逐字段比对。
  在本机 MATLAB R2025b 实跑 **314/314 一致**，最差数组差异 ~3e-12。
- 已知版本差异（已按 R2025b 复刻）：`qammod` 星座为 R2023b 的 Q 轴镜像、
  OFDM 子载波映射为"负频率在前"、`comm.EVM` 因 App 参数传反而按接收功率
  归一化。详见 `cross_check/README.md`。
- 硬件层：`UsrpChannel` 与 MATLAB `comm.SDRu*` 配置一致（X310 / 200 MHz
  主时钟 / 1 MHz / 增益 / 欠载溢出计数）。上硬件流程见
  `docs/PHASE2_USRP_GUIDE.md`。

## 关键数值语义（已逐点对齐）

1. QAM Gray 映射：前半比特→I 轴、后半比特→Q 轴，每轴独立 Gray 编码，
   `UnitAveragePower` 缩放 `√(3/(2(M-1)))`。
2. 子载波映射：`mod_indices`（调制/解调，负频率在前）与 `data_indices`
   （CIR 放置，App 公式）分离；时域波形按 MATLAB 列优先（symbol-major）展平。
3. 帧同步：滑动相关峰值定位后回退 `floor(CPLen/4)`，`cmax>0.5` 才锁定。
4. CFO：前导码两半相关相位 → 频移校正。
5. 均衡：训练符号 ZF 信道估计 + 逐符号相位漂移补偿（unwrap→polyfit）。
6. EVM：`√(mean|rx−tx|²/mean|rx|²)×100`（复刻 App 的 comm.EVM 参数顺序），
   50 点滑动平均、>40% 丢弃；SNR 由 EVM 推导，平滑 α=0.8。
7. BER：`de2bi(qamdemod(rxSym), Nb, 'left-msb')` 与发送比特逐位比较。
8. 速率：`N_DSC×NumPaySym×Nb×Fs/pktLen`；Goodput = 速率×max(0,1−BER)。
9. 失锁语义：SNR/EVM/BER 输出 NaN（API 序列化为 null，控制器按无效处理）。

## TCP/JSON 接口（与 MATLAB 完全一致）

监听 `0.0.0.0:40000`，换行分隔 JSON，一命令一响应；动作：
`get_status` / `start_monitor` / `stop_monitor` / `update_modulation`
（2/4/16/64）/ `update_ofdm_params`（fft_len/tx_gain/rx_gain）。
延迟生效（下一锁定帧应用）、NaN→null、停止后指标保持等语义均已复刻。
