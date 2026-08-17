import socket
import json
import time
import math
import requests

# ==========================================
# 1. 基础配置
# ==========================================
# MATLAB TCP 配置
MATLAB_IP = "127.0.0.1"
MATLAB_PORT = 40000

# Ollama 本地 API 配置
OLLAMA_IP = "192.168.1.109"
OLLAMA_CHAT_URL = f"http://{OLLAMA_IP}:11434/api/chat"
MODEL_NAME = "qwen3.5:35b"

# ==========================================
# 1.1 控制安全边界
# ==========================================
VALID_MODS = [4, 16, 64]
VALID_FFTS = [64, 128, 256, 512]

MIN_GAIN = 0
MAX_GAIN = 30

# 不建议把 tx_gain 长期推到 30。这里设置一个“常规上限”，规则兜底会尽量避免超过它。
SOFT_TX_GAIN_LIMIT = 24
SOFT_RX_GAIN_LIMIT = 24

# 低功率展示时，避免一味把功率降到 0。
MIN_USEFUL_TX_GAIN = 6
MIN_USEFUL_RX_GAIN = 6

# ==========================================
# 1.2 系统优化目标
# ==========================================
# 目标：在满足最低 SNR/BER 要求的前提下，最大化吞吐量；吞吐量到顶后再降低收发增益。
# 这里把“吞吐量升级阈值”设置得比最低要求更高，避免刚过门限就升档导致链路掉回不稳定区。
SNR_REQUIREMENT = 24.0
BER_REQUIREMENT = 1e-3
THROUGHPUT_UPGRADE_SNR = 28.0
THROUGHPUT_UPGRADE_BER = 1e-5
POWER_SAVE_SNR = 28.0
POWER_SAVE_BER = 1e-5

# 防止 fft_len 在弱信道中 64/128 来回横跳。
# 在弱信道/高误码/疑似饱和状态下，禁止为了吞吐量而提高 fft_len。
# 刚发生 FFT 方向调整后，短时间内禁止无充分依据的反向调整。
FFT_REVERSAL_LOCK_SEC = 60

# weak_snr 状态下，SNR 未达标，不能升吞吐量；只允许增益微调、降调制或降低 fft_len。
FORBID_FFT_INCREASE_WHEN_WEAK = True

# MATLAB/USRP 状态轮询周期
MONITOR_INTERVAL_SEC = 5

# 参数修改后的冷却时间，防止刚改完参数马上又改 15
ACTION_COOLDOWN_SEC = 10

# 大模型调用限频：即使系统每 5 秒采样，也不要每 5 秒调用 35B 20
LLM_DECISION_INTERVAL_SEC = 10

# 大模型单次决策超时时间。超过该时间则使用规则控制器兜底。
LLM_TIMEOUT_SEC = 60

# 预热阶段允许更长时间，因为第一次加载模型可能很慢
LLM_WARMUP_TIMEOUT_SEC = 300

# 连续多少个周期满足同一类状态，才允许执行非 do_nothing 动作
REQUIRED_STREAK = {
    "bad_ber": 2,              # BER 严重，连续 2 次确认后降级
    "good_channel": 3,         # 信道很好，连续 3 次确认后升吞吐量
    "weak_snr": 2,             # SNR 偏弱，连续 2 次确认后调整
    "excess_margin": 3,        # 链路余量过大，连续 3 次确认后考虑升吞吐量或降功率
    "possible_saturation": 2,  # 疑似饱和/失真，连续 2 次确认后降 gain
    "balanced": 1,
    "other": 4                 # 灰区连续较久，才允许让模型参与判断
}


# ==========================================
# 2. 通信底层函数：Python <-> MATLAB
# ==========================================
def recv_json_line(sock, max_bytes=65536):
    """
    从 TCP socket 中读取一条以 \\n 结尾的 JSON 消息。
    解决 recv(1024) 可能半包、粘包、截断的问题。

    注意：
    MATLAB 返回端也应尽量使用 newline 作为每条 JSON 的结束符。
    """
    buffer = b""

    while b"\n" not in buffer:
        chunk = sock.recv(4096)

        if not chunk:
            break

        buffer += chunk

        if len(buffer) > max_bytes:
            raise ValueError("MATLAB 返回数据过大，疑似异常响应。")

    line = buffer.split(b"\n", 1)[0].strip()

    if not line:
        return {"status": "ok", "msg": "no return data"}

    return json.loads(line.decode("utf-8", errors="ignore"))


def send_to_matlab(payload, quiet=False, timeout=5):
    """向 MATLAB 发送一条 JSON 指令，并等待 MATLAB 返回一条 JSON 响应。"""
    json_string = json.dumps(payload, ensure_ascii=False) + "\n"

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect((MATLAB_IP, MATLAB_PORT))
            s.sendall(json_string.encode("utf-8"))

            response = recv_json_line(s)
            return response

    except Exception as e:
        if not quiet:
            print(f"❌ MATLAB 通信异常: {e}")
        return None


# ==========================================
# 3. 通用工具函数
# ==========================================
def is_finite_number(x):
    """判断 x 是否是有限数字，排除 None、NaN、inf。"""
    try:
        x = float(x)
    except Exception:
        return False
    return math.isfinite(x)


def parse_int_or_default(value, default_value):
    """把 value 尽量转成 int，失败则返回默认值。"""
    try:
        return int(value)
    except Exception:
        return default_value


def normalize_number(value):
    """把 NaN/inf 统一变成 None，避免 JSON prompt 中出现异常数值。"""
    if value is None:
        return None

    try:
        v = float(value)
    except Exception:
        return value

    if not math.isfinite(v):
        return None

    if abs(v - round(v)) < 1e-9:
        return int(round(v))

    return round(v, 6)


def compact_state(state):
    """
    只把决策必要字段发给大模型。
    现在额外加入 evm，因为 EVM 对判断过驱动、饱和、失真很重要。
    """
    return {
        "fft_len": normalize_number(state.get("fft_len")),
        "tx_gain": normalize_number(state.get("tx_gain")),
        "rx_gain": normalize_number(state.get("rx_gain")),
        "mod": normalize_number(state.get("mod")),
        "snr": normalize_number(state.get("snr")),
        "evm": normalize_number(state.get("evm")),
        "ber": normalize_number(state.get("ber"))
    }


def lower_value(current_value, valid_values):
    """在合法列表里向下调整一级。"""
    if current_value not in valid_values:
        return valid_values[0]
    idx = valid_values.index(current_value)
    return valid_values[max(0, idx - 1)]


def higher_value(current_value, valid_values):
    """在合法列表里向上调整一级。"""
    if current_value not in valid_values:
        return valid_values[0]
    idx = valid_values.index(current_value)
    return valid_values[min(len(valid_values) - 1, idx + 1)]


def delta_value(current_state, previous_state, key, digits=4):
    """计算 current_state[key] - previous_state[key]。不可计算则返回 None。"""
    if not current_state or not previous_state:
        return None

    current = current_state.get(key)
    previous = previous_state.get(key)

    if not is_finite_number(current) or not is_finite_number(previous):
        return None

    return round(float(current) - float(previous), digits)


def build_decision_context(current_state, previous_state=None, last_action=None):
    """
    构造给大模型看的上下文。
    关键：让模型看到上一轮动作和动作后的指标变化，避免机械重复加 tx_gain。
    """
    current = compact_state(current_state)

    context = {
        "current": current,
        "condition": classify_channel_state(current_state),
        "last_action": last_action or {"action": "none"}
    }

    if previous_state:
        previous = compact_state(previous_state)
        context["previous"] = {
            "snr": previous.get("snr"),
            "evm": previous.get("evm"),
            "ber": previous.get("ber"),
            "fft_len": previous.get("fft_len"),
            "mod": previous.get("mod"),
            "tx_gain": previous.get("tx_gain"),
            "rx_gain": previous.get("rx_gain")
        }

        delta = {}
        for key in ["snr", "evm", "ber"]:
            d = delta_value(current_state, previous_state, key)
            if d is not None:
                delta[key] = d

        context["delta_after_last_action"] = delta

    return context


def classify_channel_state(state):
    """
    将当前信道状态分类，用于连续状态确认和触发大模型。
    分类不是最终动作，只是控制器判断“是否值得决策”的依据。
    """
    snr = state.get("snr")
    ber = state.get("ber")
    evm = state.get("evm")
    tx_gain = state.get("tx_gain", 15)
    rx_gain = state.get("rx_gain", 15)

    if not is_finite_number(snr) or not is_finite_number(ber):
        return "invalid"

    snr = float(snr)
    ber = float(ber)

    evm_valid = is_finite_number(evm)
    evm = float(evm) if evm_valid else None

    tx_gain = float(tx_gain) if is_finite_number(tx_gain) else 15
    rx_gain = float(rx_gain) if is_finite_number(rx_gain) else 15

    # 1. 严重误码：优先可靠性
    if ber > 0.01:
        return "bad_ber"

    # 2. SNR 高但 EVM 差，可能是发射非线性、接收饱和、同步异常或频偏问题
    # 这里的 EVM 阈值可根据你 MATLAB 里 EVM 的单位/量纲继续微调。
    if evm_valid and snr > 28 and evm > 6 and (tx_gain >= 20 or rx_gain >= 20):
        return "possible_saturation"

    # 3. 链路余量过大：可以升吞吐量；如果吞吐量到顶，可以降功率
    if snr > 32 and ber <= 1e-5:
        return "excess_margin"

    # 4. 信道很好：适合升吞吐量
    if ber <= 1e-5 and snr > 28:
        return "good_channel"

    # 5. 信号偏弱但还没有严重误码
    if snr < 24 and ber < 0.01:
        return "weak_snr"

    # 6. 平衡态
    if 24 <= snr <= 28 and ber < 0.001:
        return "balanced"

    # 7. 灰区：指标有效但没有明确动作方向
    return "other"


# ==========================================
# 4. 动作构造函数
# ==========================================
def clamp_gain(value, default_value):
    """将增益限制在合法范围内。"""
    try:
        value = float(value)
    except Exception:
        value = default_value

    try:
        default_value = float(default_value)
    except Exception:
        default_value = 15

    value = max(MIN_GAIN, min(MAX_GAIN, value))

    if abs(value - round(value)) < 1e-9:
        return int(round(value))

    return value


def current_params(state):
    """提取并清洗当前可控参数。"""
    mod = parse_int_or_default(state.get("mod"), 4)
    fft_len = parse_int_or_default(state.get("fft_len"), 128)
    tx_gain = clamp_gain(state.get("tx_gain", 15), 15)
    rx_gain = clamp_gain(state.get("rx_gain", 15), 15)

    if mod not in VALID_MODS:
        mod = 4

    if fft_len not in VALID_FFTS:
        fft_len = 128

    return mod, fft_len, tx_gain, rx_gain


def build_good_channel_upgrade_action(state):
    """
    信道很好时的吞吐量提升动作：
    1. 优先提高调制阶数；
    2. 如果调制阶数已经到 64QAM，则提高 fft_len；
    3. 如果 mod=64 且 fft_len=512，说明吞吐量到顶，维持现状。
    """
    current_mod, current_fft, current_tx, current_rx = current_params(state)

    if current_mod < max(VALID_MODS):
        return {
            "action": "update_modulation",
            "mod": higher_value(current_mod, VALID_MODS),
            "reason_code": "good_channel_increase_mod"
        }

    if current_fft < max(VALID_FFTS):
        return {
            "action": "update_ofdm_params",
            "fft_len": higher_value(current_fft, VALID_FFTS),
            "tx_gain": current_tx,
            "rx_gain": current_rx,
            "reason_code": "good_channel_mod_max_increase_fft"
        }

    return {"action": "do_nothing", "reason_code": "throughput_already_max"}


def build_power_save_action(state):
    """
    链路余量很大且吞吐量已经不需要继续提升时，降低不必要的功率/增益。
    优先降 tx_gain，因为它更符合低干扰、节能、避免前端非线性的展示目标。
    """
    _, current_fft, current_tx, current_rx = current_params(state)

    if current_tx > MIN_USEFUL_TX_GAIN:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": max(MIN_GAIN, current_tx - 2),
            "rx_gain": current_rx,
            "reason_code": "excess_margin_reduce_tx_gain"
        }

    if current_rx > MIN_USEFUL_RX_GAIN:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": current_tx,
            "rx_gain": max(MIN_GAIN, current_rx - 2),
            "reason_code": "excess_margin_reduce_rx_gain"
        }

    return {"action": "do_nothing", "reason_code": "power_already_low"}


def build_excess_margin_action(state):
    """
    余量过大时的策略：
    - 如果吞吐量还没到顶，先升吞吐量；
    - 如果吞吐量已到顶，再降功率。
    """
    current_mod, current_fft, _, _ = current_params(state)

    if current_mod < max(VALID_MODS) or current_fft < max(VALID_FFTS):
        return build_good_channel_upgrade_action(state)

    return build_power_save_action(state)


def throughput_is_maxed(state):
    """判断吞吐量相关参数是否已经到达当前允许上限。"""
    current_mod, current_fft, _, _ = current_params(state)
    return current_mod == max(VALID_MODS) and current_fft == max(VALID_FFTS)


def has_throughput_upgrade_margin(state):
    """
    判断是否有足够余量继续提高吞吐量。
    这不是最低工作门限，而是“允许升档”的保守门限。
    """
    snr = state.get("snr")
    ber = state.get("ber")

    if not is_finite_number(snr) or not is_finite_number(ber):
        return False

    if classify_channel_state(state) == "possible_saturation":
        return False

    return float(snr) >= THROUGHPUT_UPGRADE_SNR and float(ber) <= THROUGHPUT_UPGRADE_BER


def has_power_save_margin(state):
    """吞吐量已到顶时，判断是否有余量降低收发增益。"""
    snr = state.get("snr")
    ber = state.get("ber")

    if not is_finite_number(snr) or not is_finite_number(ber):
        return False

    if classify_channel_state(state) == "possible_saturation":
        return True

    return float(snr) > POWER_SAVE_SNR and float(ber) <= POWER_SAVE_BER


def build_objective_guard_action(state):
    """
    确定性的目标函数保护层。
    防止大模型在明显有吞吐量提升空间时输出 do_nothing。

    优先级：
    1. 若疑似饱和，先降 gain；
    2. 若满足升吞吐量余量且吞吐量未到顶，升 mod/fft_len；
    3. 若吞吐量已到顶且仍有 SNR/BER 余量，降 gain；
    4. 否则 do_nothing。
    """
    condition = classify_channel_state(state)

    if condition == "possible_saturation":
        return build_saturation_relief_action(state)

    if has_throughput_upgrade_margin(state) and not throughput_is_maxed(state):
        action = build_good_channel_upgrade_action(state)
        if action.get("action") != "do_nothing":
            action["reason_code"] = "objective_guard_increase_throughput"
            return action

    if throughput_is_maxed(state) and has_power_save_margin(state):
        action = build_power_save_action(state)
        if action.get("action") != "do_nothing":
            action["reason_code"] = "objective_guard_throughput_max_reduce_gain"
            return action

    return {"action": "do_nothing", "reason_code": "objective_guard_no_action"}


def build_saturation_relief_action(state):
    """
    疑似饱和/失真时的动作。
    优先降低 rx_gain，因为接收过增益会导致 ADC 饱和/EVM 恶化；
    如果 rx_gain 不高，再降低 tx_gain。
    """
    _, current_fft, current_tx, current_rx = current_params(state)

    if current_rx > MIN_USEFUL_RX_GAIN:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": current_tx,
            "rx_gain": max(MIN_GAIN, current_rx - 2),
            "reason_code": "possible_saturation_reduce_rx_gain"
        }

    if current_tx > MIN_USEFUL_TX_GAIN:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": max(MIN_GAIN, current_tx - 2),
            "rx_gain": current_rx,
            "reason_code": "possible_saturation_reduce_tx_gain"
        }

    return {"action": "do_nothing", "reason_code": "gain_already_low"}


def build_weak_snr_action(state, previous_state=None, last_action=None):
    """
    SNR 偏低但 BER 尚未严重时的兜底策略。

    v5 核心原则：
    - weak_snr 表示 SNR 未达最低目标，此时不能提高 fft_len。
    - 先用小步 rx_gain / tx_gain 修补链路预算；
    - 如果增益已较高或 BER 仍超目标，再降低 mod；
    - 如果 mod 已经最低，再降低 fft_len；
    - 绝不在 weak_snr 下执行 64 -> 128 这种吞吐量升级。
    """
    mod, current_fft, current_tx, current_rx = current_params(state)

    last_action = last_action or {}
    last_action_type = last_action.get("action")

    snr = float(state.get("snr")) if is_finite_number(state.get("snr")) else None
    ber = float(state.get("ber")) if is_finite_number(state.get("ber")) else None
    snr_delta = delta_value(state, previous_state, "snr") if previous_state else None
    ber_delta = delta_value(state, previous_state, "ber") if previous_state else None

    last_was_tx_gain_increase = False
    last_was_rx_gain_increase = False
    last_was_fft_decrease = False

    if last_action_type == "update_ofdm_params" and previous_state:
        if is_finite_number(last_action.get("tx_gain")) and is_finite_number(previous_state.get("tx_gain")):
            last_was_tx_gain_increase = float(last_action.get("tx_gain")) > float(previous_state.get("tx_gain"))

        if is_finite_number(last_action.get("rx_gain")) and is_finite_number(previous_state.get("rx_gain")):
            last_was_rx_gain_increase = float(last_action.get("rx_gain")) > float(previous_state.get("rx_gain"))

        if is_finite_number(last_action.get("fft_len")) and is_finite_number(previous_state.get("fft_len")):
            last_was_fft_decrease = int(last_action.get("fft_len")) < int(previous_state.get("fft_len"))

    # 如果 BER 已经超过最低目标且 mod 仍有下降空间，优先降调制保证可靠性。
    # 这比在弱信道里升 fft_len 更符合“先满足约束，再最大化吞吐量”的目标。
    if ber is not None and ber > BER_REQUIREMENT and mod > min(VALID_MODS):
        return {
            "action": "update_modulation",
            "mod": lower_value(mod, VALID_MODS),
            "reason_code": "weak_snr_ber_above_requirement_reduce_mod"
        }

    # 如果刚调整过增益但 SNR 几乎没有改善，避免继续堆同一种 gain。
    if (last_was_tx_gain_increase or last_was_rx_gain_increase) and snr_delta is not None and snr_delta < 1.0:
        if mod > min(VALID_MODS) and ber is not None and ber > BER_REQUIREMENT * 0.5:
            return {
                "action": "update_modulation",
                "mod": lower_value(mod, VALID_MODS),
                "reason_code": "weak_snr_gain_ineffective_reduce_mod"
            }

        if current_fft > min(VALID_FFTS):
            return {
                "action": "update_ofdm_params",
                "fft_len": lower_value(current_fft, VALID_FFTS),
                "tx_gain": current_tx,
                "rx_gain": current_rx,
                "reason_code": "weak_snr_gain_ineffective_reduce_fft"
            }

    # 优先补接收增益，但只小步增加到软上限。
    if current_rx < SOFT_RX_GAIN_LIMIT:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": current_tx,
            "rx_gain": min(SOFT_RX_GAIN_LIMIT, current_rx + 2),
            "reason_code": "weak_snr_increase_rx_gain"
        }

    # 然后补发射增益，也只小步增加到软上限。
    if current_tx < SOFT_TX_GAIN_LIMIT:
        return {
            "action": "update_ofdm_params",
            "fft_len": current_fft,
            "tx_gain": min(SOFT_TX_GAIN_LIMIT, current_tx + 2),
            "rx_gain": current_rx,
            "reason_code": "weak_snr_increase_tx_gain"
        }

    # 增益已经较高时，优先降调制。
    if mod > min(VALID_MODS):
        return {
            "action": "update_modulation",
            "mod": lower_value(mod, VALID_MODS),
            "reason_code": "weak_snr_gain_high_reduce_mod"
        }

    # 调制已最低，再降 fft_len。
    if current_fft > min(VALID_FFTS):
        return {
            "action": "update_ofdm_params",
            "fft_len": lower_value(current_fft, VALID_FFTS),
            "tx_gain": current_tx,
            "rx_gain": current_rx,
            "reason_code": "weak_snr_mod_min_reduce_fft"
        }

    return {"action": "do_nothing", "reason_code": "weak_snr_no_safe_action"}


# ==========================================
# 5. 安全监督器：校验大模型动作
# ==========================================
def one_step_change_is_valid(current_value, new_value, valid_values):
    """
    限制 mod 或 fft_len 一次只能跳一级。
    例如：
    mod: 64 -> 16 合法，64 -> 4 不合法
    fft_len: 512 -> 256 合法，512 -> 64 不合法
    """
    current_value = parse_int_or_default(current_value, None)
    new_value = parse_int_or_default(new_value, None)

    if current_value not in valid_values or new_value not in valid_values:
        return False

    current_idx = valid_values.index(current_value)
    new_idx = valid_values.index(new_value)

    return abs(new_idx - current_idx) <= 1


def gain_step_is_valid(current_gain, new_gain, max_step=2):
    """限制单次 gain 调整幅度，避免模型一次大幅改动。"""
    if not is_finite_number(current_gain) or not is_finite_number(new_gain):
        return False

    return abs(float(new_gain) - float(current_gain)) <= max_step


def strip_reason_code(decision):
    """发给 MATLAB 前剥离 reason_code，避免 MATLAB 端不认识额外字段。"""
    if not isinstance(decision, dict):
        return decision

    allowed_keys = {"action", "mod", "fft_len", "tx_gain", "rx_gain"}
    return {k: v for k, v in decision.items() if k in allowed_keys}


def validate_decision(decision, state, previous_state=None, last_action=None):
    """
    对大模型输出进行安全校验。
    大模型只提供建议，真正下发 MATLAB 前必须经过这里。

    关键逻辑：
    - 拦截非法参数；
    - 拦截无变化动作；
    - 限制 mod/fft_len 一次只跳一级；
    - 限制 tx_gain/rx_gain 单次调整不超过 2；
    - 在 good_channel / excess_margin / possible_saturation 中自动修正常见重复动作。
    """
    if not isinstance(decision, dict):
        print("⚠️ 大模型输出不是 dict，拦截。")
        return {"action": "do_nothing"}

    action = decision.get("action", "do_nothing")
    current_condition = classify_channel_state(state)

    if "reason_code" in decision:
        print(f"📝 大模型决策原因码: {decision.get('reason_code')}")

    # 1. 维持现状
    # 注意：大模型建议 do_nothing 不一定直接接受。
    # 如果当前已经明显满足升吞吐量条件，或者吞吐量到顶后仍有降功率余量，
    # 由目标函数保护层自动纠正。
    if action == "do_nothing":
        corrected = build_objective_guard_action(state)
        if corrected.get("action") != "do_nothing":
            print(f"🎯 目标函数保护层：大模型建议 do_nothing，但当前存在更优动作，自动纠正为: {corrected}")
            return strip_reason_code(corrected)
        return {"action": "do_nothing"}

    # 2. 修改调制阶数
    if action == "update_modulation":
        new_mod = parse_int_or_default(decision.get("mod"), None)
        current_mod = parse_int_or_default(state.get("mod"), None)

        if new_mod not in VALID_MODS:
            print(f"⚠️ 非法 mod={decision.get('mod')}，拦截。")
            return {"action": "do_nothing"}

        # 拦截或纠正 mod 无变化指令
        if current_mod == new_mod:
            if current_condition == "good_channel":
                corrected = build_good_channel_upgrade_action(state)
                if corrected.get("action") != "do_nothing":
                    print(f"🔁 检测到重复调制指令 mod={new_mod}，信道很好，自动纠正为: {corrected}")
                    return strip_reason_code(corrected)

            if current_condition == "excess_margin":
                corrected = build_excess_margin_action(state)
                if corrected.get("action") != "do_nothing":
                    print(f"🔁 检测到重复调制指令 mod={new_mod}，链路余量过大，自动纠正为: {corrected}")
                    return strip_reason_code(corrected)

            print(f"⚠️ 调制阶数无变化: {current_mod} -> {new_mod}，拦截。")
            return {"action": "do_nothing"}

        if current_mod in VALID_MODS:
            if not one_step_change_is_valid(current_mod, new_mod, VALID_MODS):
                print(f"⚠️ mod 跳变过大: {current_mod} -> {new_mod}，拦截。")
                return {"action": "do_nothing"}

        return {
            "action": "update_modulation",
            "mod": new_mod
        }

    # 3. 修改 OFDM 参数
    if action == "update_ofdm_params":
        new_fft = parse_int_or_default(decision.get("fft_len"), None)
        current_fft = parse_int_or_default(state.get("fft_len"), None)

        if new_fft not in VALID_FFTS:
            print(f"⚠️ 非法 fft_len={decision.get('fft_len')}，拦截。")
            return {"action": "do_nothing"}

        if current_fft in VALID_FFTS:
            if not one_step_change_is_valid(current_fft, new_fft, VALID_FFTS):
                print(f"⚠️ fft_len 跳变过大: {current_fft} -> {new_fft}，拦截。")
                return {"action": "do_nothing"}

        # v5 关键修复：弱信道状态下，SNR 未达标，禁止升 fft_len。
        # 吞吐量升级必须等 SNR/BER 回到 upgrade margin 后再进行。
        if (
            FORBID_FFT_INCREASE_WHEN_WEAK
            and current_condition in ["weak_snr", "bad_ber", "possible_saturation"]
            and current_fft in VALID_FFTS
            and new_fft in VALID_FFTS
            and new_fft > current_fft
        ):
            corrected = build_weak_snr_action(state, previous_state=previous_state, last_action=last_action)
            print(
                f"🚫 当前为 {current_condition}，禁止提高 fft_len: {current_fft} -> {new_fft}。"
                f" 自动改为更保守动作: {corrected}"
            )
            return strip_reason_code(corrected)

        current_tx = state.get("tx_gain", 15)
        current_rx = state.get("rx_gain", 15)

        safe_tx = clamp_gain(decision.get("tx_gain", current_tx), current_tx)
        safe_rx = clamp_gain(decision.get("rx_gain", current_rx), current_rx)
        current_tx_safe = clamp_gain(current_tx, 15)
        current_rx_safe = clamp_gain(current_rx, 15)

        if not gain_step_is_valid(current_tx_safe, safe_tx, max_step=2):
            print(f"⚠️ tx_gain 单次调整过大: {current_tx_safe} -> {safe_tx}，拦截。")
            return {"action": "do_nothing"}

        if not gain_step_is_valid(current_rx_safe, safe_rx, max_step=2):
            print(f"⚠️ rx_gain 单次调整过大: {current_rx_safe} -> {safe_rx}，拦截。")
            return {"action": "do_nothing"}

        # 拦截完全无变化的 OFDM 参数指令
        if new_fft == current_fft and safe_tx == current_tx_safe and safe_rx == current_rx_safe:
            if current_condition == "good_channel":
                corrected = build_good_channel_upgrade_action(state)
                if corrected.get("action") != "do_nothing":
                    print(f"🔁 检测到重复 OFDM 参数指令，信道很好，自动纠正为: {corrected}")
                    return strip_reason_code(corrected)

            if current_condition == "excess_margin":
                corrected = build_excess_margin_action(state)
                if corrected.get("action") != "do_nothing":
                    print(f"🔁 检测到重复 OFDM 参数指令，链路余量过大，自动纠正为: {corrected}")
                    return strip_reason_code(corrected)

            if current_condition == "possible_saturation":
                corrected = build_saturation_relief_action(state)
                if corrected.get("action") != "do_nothing":
                    print(f"🔁 检测到重复 OFDM 参数指令，疑似饱和，自动纠正为: {corrected}")
                    return strip_reason_code(corrected)

            print("⚠️ OFDM 参数无变化，拦截。")
            return {"action": "do_nothing"}

        return {
            "action": "update_ofdm_params",
            "fft_len": new_fft,
            "tx_gain": safe_tx,
            "rx_gain": safe_rx
        }

    # 4. 停止实验
    if action == "stop_monitor":
        return {"action": "stop_monitor"}

    print(f"⚠️ 未知动作 action={action}，拦截。")
    return {"action": "do_nothing"}



def get_fft_direction(decision, state):
    """判断一条 update_ofdm_params 指令是否改变 fft_len，以及方向。"""
    if not isinstance(decision, dict):
        return None

    if decision.get("action") != "update_ofdm_params":
        return None

    current_fft = parse_int_or_default(state.get("fft_len"), None)
    new_fft = parse_int_or_default(decision.get("fft_len"), None)

    if current_fft not in VALID_FFTS or new_fft not in VALID_FFTS or new_fft == current_fft:
        return None

    return "increase" if new_fft > current_fft else "decrease"


def apply_fft_oscillation_guard(decision, state, last_fft_change_time, last_fft_direction,
                                previous_state=None, last_action=None):
    """
    FFT 反复横跳保护层。

    规则：
    - weak_snr / bad_ber / possible_saturation：禁止升 fft_len；
    - 刚发生过 FFT 方向调整后，短时间内禁止无依据反向调整；
    - 如果信道已经恢复到 good_channel / excess_margin，允许从低 fft_len 向上恢复；
    - 如果信道变差，允许向下恢复鲁棒性。
    """
    direction = get_fft_direction(decision, state)
    if direction is None:
        return decision

    condition = classify_channel_state(state)
    current_fft = parse_int_or_default(state.get("fft_len"), None)
    new_fft = parse_int_or_default(decision.get("fft_len"), None)

    # 弱信道、严重误码、疑似饱和时，不允许升吞吐量。
    if direction == "increase" and condition in ["weak_snr", "bad_ber", "possible_saturation"]:
        corrected = build_weak_snr_action(state, previous_state=previous_state, last_action=last_action)
        print(
            f"🚫 FFT 防横跳：当前 {condition}，SNR/BER 约束未满足，"
            f"禁止 fft_len {current_fft}->{new_fft}。改为: {corrected}"
        )
        return strip_reason_code(corrected)

    # 短时间反向调整保护。
    now = time.time()
    if (
        last_fft_direction is not None
        and direction != last_fft_direction
        and now - last_fft_change_time < FFT_REVERSAL_LOCK_SEC
    ):
        allow_reversal = False

        # 信道明显变好，允许从低 FFT 恢复吞吐量。
        if condition in ["good_channel", "excess_margin"] and direction == "increase":
            allow_reversal = True

        # 信道明显变差，允许降低 FFT 恢复鲁棒性。
        if condition in ["bad_ber", "weak_snr", "possible_saturation"] and direction == "decrease":
            allow_reversal = True

        if not allow_reversal:
            remaining = int(FFT_REVERSAL_LOCK_SEC - (now - last_fft_change_time))
            print(
                f"🧷 FFT 反向调整锁定中，剩余约 {remaining} 秒。"
                f" 拦截 fft_len {current_fft}->{new_fft}，避免 64/128 横跳。"
            )
            return {"action": "do_nothing"}

    return decision


# ==========================================
# 6. 规则控制器：大模型超时/异常时兜底
# ==========================================
def rule_based_decision(state, previous_state=None, last_action=None):
    """
    大模型超时或不可用时的快速兜底策略。
    不替代大模型展示，只保证实验不会被慢模型拖死。
    """
    mod, fft_len, tx_gain, rx_gain = current_params(state)

    snr = state.get("snr")
    ber = state.get("ber")

    if not is_finite_number(snr) or not is_finite_number(ber):
        return {"action": "do_nothing"}

    snr = float(snr)
    ber = float(ber)
    condition = classify_channel_state(state)

    if condition == "possible_saturation":
        return build_saturation_relief_action(state)

    objective_guard = build_objective_guard_action(state)
    if objective_guard.get("action") != "do_nothing":
        return objective_guard

    if condition == "excess_margin":
        return build_excess_margin_action(state)

    if ber > 0.01:
        if mod > 4:
            return {
                "action": "update_modulation",
                "mod": lower_value(mod, VALID_MODS),
                "reason_code": "bad_ber_reduce_mod"
            }

        return {
            "action": "update_ofdm_params",
            "fft_len": lower_value(fft_len, VALID_FFTS),
            "tx_gain": tx_gain,
            "rx_gain": rx_gain,
            "reason_code": "bad_ber_mod_min_reduce_fft"
        }

    if condition == "good_channel":
        return build_good_channel_upgrade_action(state)

    if condition == "weak_snr":
        return build_weak_snr_action(state, previous_state=previous_state, last_action=last_action)

    return {"action": "do_nothing", "reason_code": "rule_no_action"}


# ==========================================
# 7. Ollama 原生 API：预热、性能打印、决策
# ==========================================
def build_llm_messages(channel_state, previous_state=None, last_action=None):
    """构造大模型输入。"""
    system_prompt = """
你是 OFDM 自适应通信控制器。你只能输出一个 JSON 对象，不输出解释。

输出格式：
1. {"action":"do_nothing","reason_code":"..."}
2. {"action":"update_modulation","mod":4|16|64,"reason_code":"..."}
3. {"action":"update_ofdm_params","fft_len":64|128|256|512,"tx_gain":0-30,"rx_gain":0-30,"reason_code":"..."}

控制目标按优先级排序：
1. 主目标：在满足 SNR >= 24 且 BER <= 0.001 的约束下，最大化系统吞吐量。
2. 吞吐量优先级：先提高 mod，mod 到 64 后再提高 fft_len。
3. 只有在吞吐量已经到达当前上限 mod=64 且 fft_len=512 后，才优先降低 tx_gain/rx_gain。
4. 避免过驱动和接收饱和：tx_gain/rx_gain 不是越高越好。
5. 避免频繁振荡，每次只调整一个主要参数。

参数含义：
- mod 越高，吞吐量越高，但抗噪声能力越弱。
- fft_len 越大，频域资源/总吞吐能力越高，但链路更容易受同步误差、频偏、相位噪声或多径影响。
- tx_gain 增大可以提高接收信号强度，但过高可能导致发射端非线性、邻道干扰或失真。
- rx_gain 增大可以提高接收链路幅度，但过高可能导致 ADC 饱和或 EVM 恶化。
- EVM 越小越好；如果 SNR 高但 EVM 差，优先怀疑增益过高或失真，而不是继续加功率。

你会收到：
- current：当前状态。
- previous：上一轮状态。
- delta_after_last_action：上一轮动作后 SNR/EVM/BER 的变化。
- last_action：上一轮实际执行的动作。
- condition：Python 预分类状态，仅供参考。

决策规则：
1. 如果 BER > 0.01：
   - 若 mod > 4，优先降低一级调制：64->16，16->4。
   - 若 mod == 4，降低一级 fft_len。
   - 不要在 BER 严重时提高 mod 或 fft_len。

2. 如果 SNR < 24 且 BER < 0.01：
   - 不要默认一直增加 tx_gain。
   - 如果 last_action 已经增加过 tx_gain，但 delta_after_last_action.snr < 1 dB 或 BER 没有明显改善，不要继续增加 tx_gain。
   - 此时应考虑降低 fft_len，或者适度增加 rx_gain。
   - 只有在 tx_gain 不高且最近没有加过 tx_gain 时，才允许 tx_gain 增加 2。
   - tx_gain 不应盲目加到 30。

3. 如果 SNR >= 28 且 BER <= 1e-5：
   - 这表示有足够余量继续提高吞吐量，不是 balanced。
   - 若 mod < 64，必须提高一级 mod。
   - 若 mod == 64 且 fft_len < 512，必须提高一级 fft_len。
   - 例如 current.mod=64、current.fft_len=64、SNR=30、BER=0 时，必须输出 {"action":"update_ofdm_params","fft_len":128,...}，禁止 do_nothing。
   - 若 mod == 64 且 fft_len == 512，吞吐量已经到顶，此时再考虑降低 tx_gain 1~2。

4. 如果 SNR > 28 但 EVM 较差：
   - 不要增加 tx_gain。
   - 优先降低 rx_gain 或 tx_gain。
   - 如果 BER 也升高，则优先降低 mod。

5. 如果 24 <= SNR <= 28 且 BER < 0.001：
   - 这是最低目标附近的保守区间，不是升吞吐量区间。
   - 如果吞吐量还没到顶，通常先观察，不要贸然升档。
   - 如果 SNR 超过 28，则已经离开该区间，不能称为 balanced，应该按规则 3 处理。

6. 对于灰区 other：
   - 如果最近动作没有带来明显改善，do_nothing 或选择更保守动作。
   - 不要为了动作而动作。

硬性限制：
- 如果 SNR < 24，禁止提高 fft_len；吞吐量升级必须等 SNR >= 28 且 BER <= 1e-5 后再做。
- 禁止在 weak_snr 状态下让 fft_len 在 64 和 128 之间反复横跳。
- mod 只能是 4, 16, 64。
- fft_len 只能是 64, 128, 256, 512。
- tx_gain 和 rx_gain 必须在 0 到 30 之间。
- 每次只能调整一个主要参数。
- 禁止一次跨越多个等级。
- 禁止输出与当前状态完全相同的参数。
- 只输出 JSON，不输出解释文本。
""".strip()

    decision_context = build_decision_context(
        current_state=channel_state,
        previous_state=previous_state,
        last_action=last_action
    )

    user_prompt = f"输入: {json.dumps(decision_context, ensure_ascii=False)}\n输出:"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]


def post_ollama_chat(payload, timeout):
    """
    调用 Ollama /api/chat。
    某些旧版 Ollama 可能不支持 think 字段；如果因为 think 字段报错，则自动去掉 think 再试一次。
    """
    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)

    if response.status_code in (400, 422) and "think" in payload:
        text = response.text.lower()
        if "think" in text or "unknown" in text or "invalid" in text:
            retry_payload = dict(payload)
            retry_payload.pop("think", None)
            response = requests.post(OLLAMA_CHAT_URL, json=retry_payload, timeout=timeout)

    response.raise_for_status()
    return response


def print_ollama_metrics(data, elapsed):
    """打印 Ollama 返回的性能指标，便于定位慢在哪里。"""
    print(f"⏱️ 大模型 HTTP 总耗时: {elapsed:.2f} 秒")

    duration_keys = [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration"
    ]

    count_keys = [
        "prompt_eval_count",
        "eval_count"
    ]

    for key in duration_keys:
        if key in data:
            print(f"⏱️ {key}: {data[key] / 1e9:.2f} 秒")

    for key in count_keys:
        if key in data:
            print(f"🔢 {key}: {data[key]}")


def parse_llm_json(reply_str):
    """
    解析大模型返回 JSON。
    format=json 通常会返回纯 JSON；这里额外做兜底，防止模型夹带少量文本。
    """
    if not reply_str or not reply_str.strip():
        raise ValueError("大模型返回为空")

    reply_str = reply_str.strip()

    try:
        return json.loads(reply_str)
    except json.JSONDecodeError:
        start = reply_str.find("{")
        end = reply_str.rfind("}")
        if start >= 0 and end > start:
            return json.loads(reply_str[start:end + 1])
        raise


def warmup_llm():
    """实验开始前预热本地大模型，避免第一个控制周期卡住。"""
    print("🔥 正在预热本地大模型...")

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "你是 OFDM 控制器，只输出 JSON。"},
            {"role": "user", "content": '请输出 {"action":"do_nothing","reason_code":"warmup"}'}
        ],
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_ctx": 512,
            "num_predict": 48
        }
    }

    try:
        t0 = time.time()
        response = post_ollama_chat(payload, timeout=LLM_WARMUP_TIMEOUT_SEC)
        elapsed = time.time() - t0

        data = response.json()
        print_ollama_metrics(data, elapsed)
        print("✅ 本地大模型预热完成。")

    except Exception as e:
        print(f"⚠️ 本地大模型预热失败: {e}")
        print("⚠️ 后续实验仍可继续；如果需要决策，将使用规则控制器兜底。")


def analyze_and_decide(channel_state, previous_state=None, last_action=None):
    """
    把信道状态和上一轮动作效果喂给本地大模型，让它输出一个 JSON 控制动作。
    失败或超时时，使用 rule_based_decision 兜底。
    """
    payload = {
        "model": MODEL_NAME,
        "messages": build_llm_messages(
            channel_state=channel_state,
            previous_state=previous_state,
            last_action=last_action
        ),
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_ctx": 1536,
            "num_predict": 96
        }
    }

    try:
        t0 = time.time()
        response = post_ollama_chat(payload, timeout=LLM_TIMEOUT_SEC)
        elapsed = time.time() - t0

        data = response.json()
        print_ollama_metrics(data, elapsed)

        reply_str = data.get("message", {}).get("content", "")
        decision = parse_llm_json(reply_str)
        return decision

    except Exception as e:
        print(f"❌ 大模型调用异常或超时: {e}")
        print("⚙️ 使用规则控制器兜底。")
        return rule_based_decision(
            state=channel_state,
            previous_state=previous_state,
            last_action=last_action
        )


def profile_llm_once():
    """
    单独测试大模型耗时，不连接 MATLAB/USRP。
    使用方法：
        在 main 里临时调用 profile_llm_once()
        或者启动 Python 后手动调用。
    """
    previous_state = {
        "fft_len": 128,
        "tx_gain": 20,
        "rx_gain": 18,
        "mod": 16,
        "snr": 22.4,
        "evm": 5.5,
        "ber": 0.002
    }

    test_state = {
        "fft_len": 128,
        "tx_gain": 22,
        "rx_gain": 18,
        "mod": 16,
        "snr": 22.7,
        "evm": 5.8,
        "ber": 0.0019
    }

    last_action = {
        "action": "update_ofdm_params",
        "fft_len": 128,
        "tx_gain": 22,
        "rx_gain": 18
    }

    print("\n========== LLM 性能测试 ==========")
    decision = analyze_and_decide(
        channel_state=test_state,
        previous_state=previous_state,
        last_action=last_action
    )
    print("测试决策:", decision)
    print("=================================\n")


# ==========================================
# 8. 实验主循环
# ==========================================
def run_experiment():
    print("\n" + "=" * 50)
    print("🚀 认知无线电大模型控制中枢已启动")
    print("=" * 50)

    cmd = input("👉 请输入 'start' 开始实验（本地大模型将参与控制决策）: ")
    if cmd.lower() != "start":
        print("已取消实验。")
        return

    warmup_llm()

    # ==========================================
    # 阶段一：冷启动智能轮询锁
    # ==========================================
    print("🤖 正在向设备发送 [开启 APP] 指令...")
    send_to_matlab({"action": "start_monitor"})

    print("⏳ 正在等待底层硬件初始化并计算出首批有效信道数据...")
    max_wait_time = 120
    start_time = time.time()
    hardware_ready = False

    while time.time() - start_time < max_wait_time:
        state = send_to_matlab({"action": "get_status"}, quiet=True)

        if (
            state
            and state.get("is_running") is True
            and state.get("snr") is not None
            and state.get("ber") is not None
        ):
            print(f"\n✅ 硬件底座启动完毕，且信道数据已就绪！耗时: {int(time.time() - start_time)} 秒")
            hardware_ready = True
            break

        print(".", end="", flush=True)
        time.sleep(3)

    if not hardware_ready:
        print("\n❌ 严重超时：硬件初始化失败或信道无法建立连接！")
        return

    # ==========================================
    # 阶段二：大模型参与控制循环
    # ==========================================
    last_action_time = 0
    last_llm_time = 0
    last_condition = None
    condition_streak = 0

    previous_state = None
    last_executed_action = {"action": "none"}

    # FFT 方向记忆，用于防止 64/128 反复横跳。
    last_fft_change_time = 0
    last_fft_direction = None

    try:
        step = 1

        while True:
            print(f"\n--- [周期 {step}] 状态获取与分析 ---")

            # 1. 收集状态
            state = send_to_matlab({"action": "get_status"})

            if not state:
                print(f"⚠️ 无法获取设备状态，{MONITOR_INTERVAL_SEC} 秒后重试...")
                time.sleep(MONITOR_INTERVAL_SEC)
                step += 1
                continue

            print(f"📥 当前信道状态: {state}")

            # 2. 熔断急救机制：snr/ber 无效，说明链路可能解调失败
            if not is_finite_number(state.get("snr")) or not is_finite_number(state.get("ber")):
                print("🚨 检测到信道状态崩盘或指标无效！跳过大模型，触发确定性急救机制...")

                current_tx = clamp_gain(state.get("tx_gain", 15), 15)
                current_rx = clamp_gain(state.get("rx_gain", 15), 15)
                current_fft = parse_int_or_default(state.get("fft_len"), 128)

                if current_fft not in VALID_FFTS:
                    current_fft = 128

                safe_fft = lower_value(current_fft, VALID_FFTS)

                recovery_mod_cmd = {
                    "action": "update_modulation",
                    "mod": 4
                }

                print(f"⚙️ 急救指令 1：强制降低调制阶数: {recovery_mod_cmd}")
                matlab_response = send_to_matlab(recovery_mod_cmd)
                print(f"📤 MATLAB 返回: {matlab_response}")

                time.sleep(1)

                recovery_ofdm_cmd = {
                    "action": "update_ofdm_params",
                    "fft_len": safe_fft,
                    "tx_gain": current_tx,
                    "rx_gain": current_rx
                }

                print(f"⚙️ 急救指令 2：降低 OFDM 子载波数: {recovery_ofdm_cmd}")
                matlab_response = send_to_matlab(recovery_ofdm_cmd)
                print(f"📤 MATLAB 返回: {matlab_response}")

                last_action_time = time.time()
                last_executed_action = recovery_ofdm_cmd
                previous_state = state

                time.sleep(MONITOR_INTERVAL_SEC)
                step += 1
                continue

            # 3. 信道状态分类 + 连续状态统计
            current_condition = classify_channel_state(state)

            if current_condition == last_condition:
                condition_streak += 1
            else:
                last_condition = current_condition
                condition_streak = 1

            print(f"📊 状态分类: {current_condition}, 连续次数: {condition_streak}")

            if previous_state:
                print(
                    "📈 相对上一轮变化: "
                    f"ΔSNR={delta_value(state, previous_state, 'snr')}, "
                    f"ΔEVM={delta_value(state, previous_state, 'evm')}, "
                    f"ΔBER={delta_value(state, previous_state, 'ber')}"
                )

            now = time.time()
            in_action_cooldown = now - last_action_time < ACTION_COOLDOWN_SEC
            in_llm_interval = now - last_llm_time < LLM_DECISION_INTERVAL_SEC

            # 4. 判断本轮是否触发大模型
            decision = {"action": "do_nothing"}

            decision_worthy_condition = current_condition in [
                "bad_ber",
                "good_channel",
                "weak_snr",
                "excess_margin",
                "possible_saturation",
                "other"
            ]

            required = REQUIRED_STREAK.get(current_condition, 1)
            condition_confirmed = condition_streak >= required

            if not decision_worthy_condition:
                print("⏸️ 当前状态不需要大模型决策，本轮只观测。")

            elif not condition_confirmed:
                print(
                    f"⏸️ 当前状态 {current_condition} 仅连续出现 {condition_streak}/{required} 次，"
                    f"暂不触发大模型。"
                )

            elif in_action_cooldown:
                remaining = int(ACTION_COOLDOWN_SEC - (now - last_action_time))
                print(f"🧊 处于参数冷却期，剩余约 {remaining} 秒，本轮不触发大模型。")

            elif in_llm_interval:
                remaining = int(LLM_DECISION_INTERVAL_SEC - (now - last_llm_time))
                print(f"🧭 大模型调用限频中，剩余约 {remaining} 秒，本轮只观测。")

            else:
                print("🧠 触发本地大模型决策...")
                raw_decision = analyze_and_decide(
                    channel_state=state,
                    previous_state=previous_state,
                    last_action=last_executed_action
                )
                last_llm_time = time.time()

                print(f"🤖 大模型原始建议: {raw_decision}")

                decision = validate_decision(raw_decision, state, previous_state=previous_state, last_action=last_executed_action)
                print(f"🛡️ 安全监督后指令: {decision}")

                decision = apply_fft_oscillation_guard(
                    decision=decision,
                    state=state,
                    last_fft_change_time=last_fft_change_time,
                    last_fft_direction=last_fft_direction,
                    previous_state=previous_state,
                    last_action=last_executed_action
                )
                print(f"🧷 防横跳保护后指令: {decision}")

            # 5. 执行最终指令
            action_type = decision.get("action", "do_nothing")

            if action_type == "do_nothing":
                print("✅ 本轮不调整参数。")

            elif action_type in ["update_ofdm_params", "update_modulation", "stop_monitor"]:
                final_decision = strip_reason_code(decision)

                print(f"⚙️ 正在下发最终指令: {final_decision}")
                matlab_response = send_to_matlab(final_decision)
                print(f"📤 MATLAB 返回: {matlab_response}")

                last_action_time = time.time()

                fft_dir = get_fft_direction(final_decision, state)
                if fft_dir is not None:
                    last_fft_change_time = time.time()
                    last_fft_direction = fft_dir
                    print(f"🧭 记录 FFT 调整方向: {fft_dir}")

                last_executed_action = final_decision

                if action_type == "stop_monitor":
                    break

            else:
                print(f"❓ 未知动作，忽略: {decision}")

            # 6. 保存本轮状态，供下一轮判断动作效果
            previous_state = state

            print(f"⏳ 等待 {MONITOR_INTERVAL_SEC} 秒后进入下一周期...")
            time.sleep(MONITOR_INTERVAL_SEC)
            step += 1

    except KeyboardInterrupt:
        print("\n🛑 实验被人工强制中断！正在下发关闭命令...")
        send_to_matlab({"action": "stop_monitor"})
        print("实验安全退出。")


if __name__ == "__main__":
    # 如需单独测试大模型速度，可临时取消下一行注释：
    # profile_llm_once()

    run_experiment()
