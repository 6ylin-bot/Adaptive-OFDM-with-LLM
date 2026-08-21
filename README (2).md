# 外部对比测试：MATLAB ↔ Python 1:1 校验

在**有 MATLAB（R2023b + Communications Toolbox）的机器**上，用完全相同的输入
（同一组随机整数、同一段接收样本）分别跑 MATLAB 参考脚本和 Python 内核，再由
`compare.py` 逐字段比对，验证 Python 移植是否与 MATLAB 一致。**无需 USRP 硬件。**

## 验证结果（2026-08-18，本机 MATLAB R2025b）

`compare.py --mode matlab`：**314/314 全部通过**，最差数组差异 ~3e-12（浮点精度级）。
覆盖：QAM 全星座、8 个帧构造场景（FFT 64/128/256/512/1024 × 2/4/16/64-QAM）、
11 个单帧 RX 场景（clean / ±CFO / AWGN × 多种组合）、2 个多帧平滑场景
（每帧的 pwr_smooth / evm_rms / current_snr / current_evm / current_ber /
current_goodput / evm_window_len 全部一致）。

对比过程中发现并修复了 3 个"MATLAB 版本行为"差异（均已 1:1 复刻到 Python）：

1. **qammod 星座映射**：R2025b 的 QAM 星座是 R2023b 的 Q 轴镜像（每轴
   `c(v)=(2·MSB−1)·((L−1)−2·gray(低 k−1 位))`，Q 轴再取负）。`bin2gray`
   已在 R2025b 中移除。两版本仅星座取向不同，所有指标（EVM/SNR/BER）不变。
2. **OFDM 子载波映射**：R2025b 的 `comm.OFDMModulator` 是"负频率在前、正频率
   在后"（单冲激探测确认：data idx 1→bin 38），与 App 源码中用于 CIR 的
   `dataIndices` 公式（正频率在前）用途不同——Python 中分离为
   `mod_indices`（调制/解调）与 `data_indices`（CIR 放置）。
3. **comm.EVM 参数顺序**：App 调用 `evmObj(rxSym, txSym)`，而文档语法是
   `evm(refSym, rxSym)`——参数传反导致归一化用的是"接收符号功率"而非参考
   功率。Python 已按 App 的实际行为复刻（EVM=sqrt(mean|rx−tx|²/mean|rx|²)）。

另外发现 `comm.OFDMModulator` 多符号输出是 720×1 列向量（符号按时间拼接），
MATLAB `reshape` 为列优先——这些约定已在 Python 内核中对齐。

细化测试补充说明（2026-08-18 第二轮）：
- 新增中间量导出与对比：`phi_vec`（逐符号未包裹相位）、`p_phi`（相位拟合
  斜率+截距）、`h_est`（复数信道估计）。
- `h_est` 采用**相位不变**比较：CFO 场景下 MATLAB 与 Python 可能锁定到不同
  的等价重复包，CFO 校正会保留每包的绝对公共相位（2π·cfo·Δstart/Fs），
  而 `yEq` 经 Hest 相除后该相位已消去（故 rx_sym/phi_vec 仍逐点一致）。
  比较时先移除最佳公共旋转，验证幅度与相对子载波相位。
- 新增多帧平滑状态对比（`ofdm_rx_multi`）：复刻 App 的 p_smooth(α=0.85)、
  evm_window(MA=50)、snr_smooth(α=0.8) 状态机，5 帧逐帧比对发布指标。
- 容差全面收紧：帧/星座 rtol 1e-9；rx_sym/CFR/CIR 1e-9；EVM 1e-6；
  SNR 1e-4 dB；相位漂移 1e-8；多帧指标 1e-6。

## 原理

| 步骤 | 谁 | 做什么 |
| --- | --- | --- |
| 1 | MATLAB | `run_reference.m` 用与 App 完全相同的信号链（`rng(123)`、`qammod`、`comm.OFDMModulator/Demodulator`、`comm.EVM`）生成黄金参考，写入 `data/matlab/*.json` |
| 2 | Python | `run_python.py` 读取 MATLAB 导出的**随机整数**与**接收样本**，用 numpy 内核重建帧并跑接收流水线，写入 `data/python/*.json` |
| 3 | 对比器 | `compare.py` 逐字段比对，输出 PASS/FAIL |

关键设计：**PRNG 差异被排除**。MATLAB 导出它生成的随机整数
（`pre_int/tr_int/pay_int`），Python 用同一组整数重建帧——比较的是算法本身，
而不是随机序列。接收样本（`r_valid`）也由 MATLAB 直接导出，Python 处理完全
相同的输入，因此所有指标（同步点/CFO/EVM/SNR/BER/CFR/CIR/星座）都可逐点比对。

## 在 MATLAB 机器上运行

```text
# 1) MATLAB 侧（打开 run_reference.m 并运行）
#    生成 3 个场景的参考：QAM 星座、OFDM 帧构造、RX 流水线
#    （clean / CFO 2kHz / AWGN 30dB / FFT128+16QAM+CFO+AWGN）

# 2) Python 侧（同一仓库，任意有 numpy 的机器）
python cross_check/python/run_python.py --mode matlab
python cross_check/compare.py --mode matlab
```

`compare.py` 退出码 0 = 全部一致；非 0 = 有差异（会在对应字段打印 ref/got 值）。

## 无 MATLAB 时自检（仅验证工具链本身）

```text
python cross_check/python/run_python.py --mode selfcheck
python cross_check/compare.py --mode selfcheck
```

selfcheck 用 Python 内核自产参考再自比，**只验证文件格式与对比器逻辑**，
不代表 MATLAB 一致。真正的跨语言验证必须跑 MATLAB 侧。

## 对比项与容差

| 对比项 | 容差 |
| --- | --- |
| QAM 星座（2/4/16/64-QAM） | rtol 1e-5, atol 1e-9 |
| 帧构造（preamble/tr_grid/pay_grid/packet/tx_frame、pkt_len 等） | rtol 1e-5, atol 1e-8；整数严格相等 |
| RX：lock / start_idx / ber | 严格相等 |
| RX：cmax / EVM / SNR / CFO / 相位漂移 | cmax 1e-6、EVM rtol 1e-3、SNR 0.01 dB、CFO 1e-3 Hz、相位 1e-6 |
| RX：CFR / CIR / rx_sym | rtol 1e-4, atol 1e-8 |

容差远大于浮点/JSON 精度，远小于任何真实算法差异（例如一个星座点映射错，
误差会是 O(1) 量级）。

## 场景清单（run_reference.m）

| 场景 | 参数 | 验证点 |
| --- | --- | --- |
| qam | M = 2/4/16/64 | 星座逐点一致 |
| frame/fft64_qam4 | FFT 64, 4-QAM | 帧结构/调制映射 |
| frame/fft128_qam16 | FFT 128, 16-QAM | 帧结构/调制映射 |
| rx/clean_fft64_qam4 | 延迟 997，无 CFO 无噪声 | 同步点、EVM≈0、SNR≈120dB、BER=0 |
| rx/cfo_fft64_qam4 | CFO 2000 Hz | CFO 估计与校正 |
| rx/noisy_fft64_qam4 | AWGN 30 dB | EVM/SNR/BER |
| rx/noisy_fft128_qam16 | FFT 128, 16-QAM, CFO 1500 Hz, AWGN 30 dB | 组合场景 |

## 常见问题

- **MATLAB 注释乱码**：`.m` 文件为 UTF-8；Windows 版 MATLAB 若按 GBK 显示会
  乱码，但不影响运行。介意的话可用编辑器另存为 GBK。
- **JSON 体积**：帧参考含 10 万点 `tx_frame`，单个文件约 6 MB，属正常。
- **个别字段差在容差边缘**：多为 MATLAB `jsonencode` 浮点精度所致，先确认
  差值是否在容差内；若算法真不一致，差值通常会在 1e-2 以上。
