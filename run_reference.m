%% run_reference.m  --  MATLAB 参考数据生成脚本（MATLAB <-> Python 1:1 对比）
%
% 用途：把 MATLAB 侧（与 RIS_USRP09_english_version_bitrate.mlapp 完全相同的
%       信号链）的黄金参考输出写入 JSON，供 Python 端消费后由 compare.py 比对。
%
% 环境：MATLAB R2025b + Communications Toolbox
% 用法：在 MATLAB 中打开本文件并运行（工作目录不限），输出写入 ../data/matlab/*.json
%       然后在 Python 端执行：
%           python cross_check/python/run_python.py --mode matlab
%           python cross_check/compare.py --mode matlab
%
% 场景：
%   * qam：2/4/16/64-QAM 全星座
%   * frame：多种 FFT×调制组合的帧构造（含中间量）
%   * rx：单帧 RX 流水线（clean/CFO/负CFO/AWGN × 多种 FFT×调制），
%         导出 phi_vec / p_phi / Hest 等中间量
%   * rx_multi：多帧 RX，验证 App 的平滑状态（pwr/evm_window/snr_smooth）

clear; clc;
outdir = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end

%% 1) QAM 星座参考
qam = struct();
for M = [2 4 16 64]
    qam.(sprintf('M%d', M)) = c2j(qammod((0:M-1).', M, 'UnitAveragePower', true));
end
write_json(fullfile(outdir, 'qam_ref.json'), qam);
fprintf('[1/4] QAM reference written\n');

%% 2) OFDM 帧构造参考（含 tx_frame 的 2 个 + 其余 packet 级）
frames = struct();
frames.fft64_qam4   = frame_struct(64, 4, true);
frames.fft128_qam16 = frame_struct(128, 16, true);
frames.fft64_qam2   = frame_struct(64, 2, false);
frames.fft64_qam16  = frame_struct(64, 16, false);
frames.fft64_qam64  = frame_struct(64, 64, false);
frames.fft256_qam4  = frame_struct(256, 4, false);
frames.fft512_qam16 = frame_struct(512, 16, false);
frames.fft1024_qam4 = frame_struct(1024, 4, false);
write_json(fullfile(outdir, 'ofdm_frame_ref.json'), frames);
fprintf('[2/4] OFDM frame reference written\n');

%% 3) 单帧 RX 流水线参考
rx = struct();
rx.clean_fft64_qam2    = rx_struct(64, 2, 0.0, NaN);
rx.clean_fft64_qam4    = rx_struct(64, 4, 0.0, NaN);
rx.cfo_fft64_qam4      = rx_struct(64, 4, 2000.0, NaN);
rx.negcfo_fft64_qam4   = rx_struct(64, 4, -4000.0, NaN);
rx.noisy_fft64_qam4    = rx_struct(64, 4, 0.0, 30.0);
rx.noisy_fft64_qam16   = rx_struct(64, 16, 0.0, 30.0);
rx.noisy_fft64_qam64   = rx_struct(64, 64, 0.0, 36.0);
rx.noisy_fft128_qam16  = rx_struct(128, 16, 1500.0, 30.0);
rx.noisy_fft256_qam4   = rx_struct(256, 4, -2500.0, 30.0);
rx.noisy_fft512_qam16  = rx_struct(512, 16, 0.0, 30.0);
rx.clean_fft1024_qam4  = rx_struct(1024, 4, 0.0, NaN);
write_json(fullfile(outdir, 'ofdm_rx_ref.json'), rx);
fprintf('[3/4] RX reference written\n');

%% 4) 多帧 RX（平滑状态）参考
rxm = struct();
rxm.noisy_fft64_qam4_5f  = rx_multi_struct(64, 4, 30.0, 5, 5000);
rxm.noisy_fft128_qam16_5f = rx_multi_struct(128, 16, 30.0, 5, 6000);
write_json(fullfile(outdir, 'ofdm_rx_multi_ref.json'), rxm);
fprintf('[4/4] RX multi-frame reference written\n');

fprintf('All references written to %s\n', outdir);

%% ===================== 本地函数 =====================

function s = c2j(x)
    s = struct('shape', size(x), 're', reshape(real(x), [], 1), ...
               'im', reshape(imag(x), [], 1));
end

function write_json(filename, data)
    fid = fopen(filename, 'w', 'n', 'UTF-8');
    if fid < 0, error('cannot open %s for writing', filename); end
    fprintf(fid, '%s', jsonencode(data));
    fclose(fid);
end

function refs = make_refs(fft_len, mod_order)
    fs = 1e6; frame_len = 100000; gap_len = 1000;
    cp_len = fft_len / 8;
    gb = floor(fft_len * 0.08);
    L = fft_len / 2;
    nb = log2(mod_order);

    rng(123);
    pre_int = randi([0 mod_order-1], L, 1);
    pre_half = qammod(pre_int, mod_order, 'UnitAveragePower', true);
    preamble = [pre_half; pre_half];
    preamble = preamble / (max(abs(preamble)) + 1e-12) * 0.9;

    ofdmModTr = comm.OFDMModulator('FFTLength', fft_len, ...
        'CyclicPrefixLength', cp_len, 'NumGuardBandCarriers', [gb; gb], ...
        'InsertDCNull', true, 'PilotInputPort', false, 'NumSymbols', 1);
    ofdmModPay = comm.OFDMModulator('FFTLength', fft_len, ...
        'CyclicPrefixLength', cp_len, 'NumGuardBandCarriers', [gb; gb], ...
        'InsertDCNull', true, 'PilotInputPort', false, 'NumSymbols', 10);
    ofdmDemodTr = comm.OFDMDemodulator('FFTLength', fft_len, ...
        'CyclicPrefixLength', cp_len, 'NumGuardBandCarriers', [gb; gb], ...
        'RemoveDCCarrier', true, 'PilotOutputPort', false, 'NumSymbols', 1);
    ofdmDemodPay = comm.OFDMDemodulator('FFTLength', fft_len, ...
        'CyclicPrefixLength', cp_len, 'NumGuardBandCarriers', [gb; gb], ...
        'RemoveDCCarrier', true, 'PilotOutputPort', false, 'NumSymbols', 10);

    trInfo = info(ofdmModTr);
    tr_int = randi([0 mod_order-1], prod(trInfo.DataInputSize), 1);
    txTrGrid = reshape(qammod(tr_int, mod_order, 'UnitAveragePower', true), ...
        trInfo.DataInputSize);
    txTrWave = ofdmModTr(txTrGrid);

    payInfo = info(ofdmModPay);
    pay_int = randi([0 mod_order-1], prod(payInfo.DataInputSize), 1);
    txPayGrid = reshape(qammod(pay_int, mod_order, 'UnitAveragePower', true), ...
        payInfo.DataInputSize);
    txPayWave = ofdmModPay(txPayGrid);

    trLen = numel(txTrWave); payLen = numel(txPayWave);
    raw_packet = [preamble; txTrWave; txPayWave; zeros(gap_len, 1)];
    norm_scale = 0.7 / (max(abs(raw_packet)) + 1e-12);
    packet = raw_packet * norm_scale;
    pkt_len = numel(packet);
    tx_frame = repmat(packet, ceil(frame_len / pkt_len), 1);
    tx_frame = tx_frame(1:frame_len);

    dataIndices = [(gb + 1 : fft_len/2), (fft_len/2 + 2 : fft_len - gb)].';
    n_data_subc = numel(dataIndices);

    evmObj = comm.EVM('Normalization', 'Average reference signal power');

    refs = struct('fft_len', fft_len, 'mod_order', mod_order, 'fs', fs, ...
        'gap_len', gap_len, 'frame_len', frame_len, 'cp_len', cp_len, ...
        'gb', gb, 'L', L, 'nb', nb, 'data_indices', dataIndices, ...
        'n_data_subc', n_data_subc, 'norm_scale', norm_scale, ...
        'pre_int', pre_int, 'tr_int', tr_int, 'pay_int', pay_int, ...
        'preamble', preamble, 'txTrGrid', txTrGrid, 'txPayGrid', txPayGrid, ...
        'txTrWave', txTrWave, 'txPayWave', txPayWave, ...
        'txPayInt_ref', pay_int, 'packet', packet, 'tx_frame', tx_frame, ...
        'tr_len', trLen, 'pay_len', payLen, 'pkt_len', pkt_len, ...
        'ofdmDemodTr', ofdmDemodTr, 'ofdmDemodPay', ofdmDemodPay, 'evmObj', evmObj);
end

function s = frame_struct(fft_len, mod_order, include_tx_frame)
    refs = make_refs(fft_len, mod_order);
    s = struct();
    s.fft_len = refs.fft_len; s.mod_order = refs.mod_order;
    s.fs = refs.fs; s.gap_len = refs.gap_len; s.frame_len = refs.frame_len;
    s.cp_len = refs.cp_len; s.gb = refs.gb; s.L = refs.L; s.nb = refs.nb;
    s.data_indices = refs.data_indices; s.n_data_subc = refs.n_data_subc;
    s.norm_scale = refs.norm_scale;
    s.pre_int = refs.pre_int; s.tr_int = refs.tr_int; s.pay_int = refs.pay_int;
    s.preamble = c2j(refs.preamble);
    s.tr_grid = c2j(refs.txTrGrid);
    s.pay_grid = c2j(refs.txPayGrid);
    s.packet = c2j(refs.packet);
    if include_tx_frame
        s.tx_frame = c2j(refs.tx_frame);
    end
    s.tr_len = refs.tr_len; s.pay_len = refs.pay_len; s.pkt_len = refs.pkt_len;
end

function out = compute_frame(refs, r_valid)
    % 单帧纯计算：与 App 内层循环一致，不含平滑状态
    len = numel(r_valid);
    preamble = refs.preamble;
    P = numel(preamble);
    L = refs.L;
    corr = abs(filter(conj(flipud(preamble)), 1, r_valid));
    [cmax, idx] = max(corr);
    exact_start = idx - P + 1;
    cp_backoff = floor(refs.cp_len / 4);
    start_idx = exact_start - cp_backoff;

    lock = false; cfo_hz = nan; evm_raw = nan; snr_db = nan; ber = nan;
    phase_drift_rate = nan; mag_cfr = nan; mag_cir = nan; rx_sym = nan;
    phi_vec = nan; p_phi = nan; h_est = nan;

    if start_idx >= 1 && (start_idx + refs.pkt_len - refs.gap_len - 1) <= len && cmax > 0.5
        r_pkt = r_valid(start_idx : start_idx + refs.pkt_len - refs.gap_len - 1);

        cfo_hz = angle(sum(conj(r_pkt(1:L)) .* r_pkt(L+1 : 2*L))) * refs.fs / (2*pi*L);
        r_pkt = r_pkt .* exp(-1j * 2 * pi * cfo_hz * (0:numel(r_pkt)-1).' / refs.fs);

        off = P;
        yTr = refs.ofdmDemodTr(r_pkt(off+1 : off + refs.tr_len));
        yPay = refs.ofdmDemodPay(r_pkt(off + refs.tr_len + 1 : off + refs.tr_len + refs.pay_len));
        Hest = yTr ./ (refs.txTrGrid + 1e-12);

        mag_cfr = 20 * log10(abs(Hest) + 1e-12);
        H_full = zeros(refs.fft_len, 1);
        H_full(refs.data_indices) = Hest;
        mag_cir = abs(ifft(H_full));

        yEq = yPay ./ (Hest + 1e-12);
        phiVec = unwrap(angle(mean(conj(refs.txPayGrid) .* yEq, 1)));
        num_pay_sym = 10;
        p_phi = polyfit(1:num_pay_sym, phiVec, 1);
        phiFit = polyval(p_phi, 1:num_pay_sym);
        phase_drift_rate = p_phi(1);
        for k = 1:num_pay_sym
            yEq(:, k) = yEq(:, k) .* exp(-1j * phiFit(k));
        end

        rx_sym = yEq(:); tx_sym = refs.txPayGrid(:);
        evm_raw = refs.evmObj(rx_sym, tx_sym);
        snr_db = 10 * log10(1 / ((evm_raw / 100)^2 + 1e-12));

        rxBits = de2bi(qamdemod(rx_sym, refs.mod_order, 'UnitAveragePower', true), refs.nb, 'left-msb');
        txBits = de2bi(refs.txPayInt_ref, refs.nb, 'left-msb');
        ber = mean(rxBits(:) ~= txBits(:));
        lock = true;

        phi_vec = phiVec(:).';
        h_est = Hest;
    end

    out = struct('lock', lock, 'start_idx', start_idx, 'cmax', cmax, ...
        'cfo_hz', cfo_hz, 'evm_raw', evm_raw, 'snr_db', snr_db, 'ber', ber, ...
        'phase_drift_rate', phase_drift_rate, 'mag_cfr', mag_cfr, ...
        'mag_cir', mag_cir, 'rx_sym', rx_sym, 'phi_vec', phi_vec, ...
        'p_phi', p_phi, 'h_est', h_est);
end

function s = rx_struct(fft_len, mod_order, cfo_hz, snr_db)
    refs = make_refs(fft_len, mod_order);
    delay = 997;
    r = [zeros(delay, 1); refs.tx_frame];
    if cfo_hz ~= 0
        n = (0:numel(r)-1).';
        r = r .* exp(1j * 2 * pi * cfo_hz * n / refs.fs);
    end
    if ~isnan(snr_db)
        pay_pow = mean(abs(refs.txPayWave(:) * refs.norm_scale).^2);
        noise_pow = pay_pow / 10^(snr_db / 10);
        rng(2024);
        noise = sqrt(noise_pow / 2) * (randn(numel(r), 1) + 1j * randn(numel(r), 1));
        r = r + noise;
    end

    out = compute_frame(refs, r);

    s = struct();
    s.cfg = struct('fft_len', fft_len, 'mod_order', mod_order, ...
        'cfo_hz', cfo_hz, 'snr_db', snr_db, 'delay', delay);
    s.pre_int = refs.pre_int; s.tr_int = refs.tr_int; s.pay_int = refs.pay_int;
    s.r_valid = c2j(r);
    s.expected = struct('lock', out.lock, 'start_idx', out.start_idx, ...
        'cmax', out.cmax, 'cfo_hz_est', out.cfo_hz, 'evm_raw', out.evm_raw, ...
        'snr_db', out.snr_db, 'ber', out.ber, ...
        'phase_drift_rate', out.phase_drift_rate, ...
        'mag_cfr', c2j(out.mag_cfr), 'mag_cir', c2j(out.mag_cir), ...
        'rx_sym', c2j(out.rx_sym), 'phi_vec', out.phi_vec, ...
        'p_phi', out.p_phi, 'h_est', c2j(out.h_est));
end

function s = rx_multi_struct(fft_len, mod_order, snr_db, n_frames, seed0)
    % 多帧 RX：复刻 App 的平滑状态（p_smooth/snr_smooth/evm_window），
    % 每帧使用独立噪声（rng(seed0+f)），r_valid 直接导出。
    refs = make_refs(fft_len, mod_order);
    delay = 997;
    alpha_pwr = 0.85; alpha_snr = 0.8; MA_LEN = 50; EVM_MAX = 40;
    p_smooth = nan; snr_smooth = nan; evm_window = [];
    num_pay_sym = 10;
    frames = struct();
    for f = 1:n_frames
        r = [zeros(delay, 1); refs.tx_frame];
        pay_pow = mean(abs(refs.txPayWave(:) * refs.norm_scale).^2);
        noise_pow = pay_pow / 10^(snr_db / 10);
        rng(seed0 + f);
        noise = sqrt(noise_pow / 2) * (randn(numel(r), 1) + 1j * randn(numel(r), 1));
        r = r + noise;

        % --- App 内层循环 + 平滑状态 ---
        lenr = numel(r);
        p_watt = mean(abs(r).^2) + 1e-15;
        p_db_inst = 10 * log10(p_watt);
        if isnan(p_smooth), p_smooth = p_db_inst; else, p_smooth = alpha_pwr*p_smooth + (1-alpha_pwr)*p_db_inst; end

        out = compute_frame(refs, r);
        if out.lock
            evm_raw = out.evm_raw;
            if isfinite(evm_raw) && evm_raw < EVM_MAX
                evm_window(end+1) = evm_raw;
                if numel(evm_window) > MA_LEN, evm_window(1) = []; end
            end
            if ~isempty(evm_window), evm_rms = mean(evm_window); else, evm_rms = nan; end
            snr_db = 10 * log10(1 / ((evm_rms / 100)^2 + 1e-12));
            if isnan(snr_smooth), snr_smooth = snr_db; else, snr_smooth = alpha_snr*snr_smooth + (1-alpha_snr)*snr_db; end
            current_snr = snr_smooth;
            current_evm = evm_rms;
            current_ber = out.ber;
            current_goodput = refs.n_data_subc * num_pay_sym * refs.nb * refs.fs / refs.pkt_len / 1e6 * max(0, 1 - out.ber);
        else
            evm_rms = nan; snr_db = nan; current_snr = snr_smooth; current_evm = nan;
            current_ber = nan; current_goodput = nan;
        end
        frames.(sprintf('f%d', f)) = struct('r_valid', c2j(r), ...
            'pwr_smooth', p_smooth, 'evm_rms', evm_rms, 'snr_db', snr_db, ...
            'current_snr', current_snr, 'current_evm', current_evm, ...
            'current_ber', current_ber, 'current_goodput', current_goodput, ...
            'lock', out.lock, 'evm_window_len', numel(evm_window));
    end
    s = struct();
    s.cfg = struct('fft_len', fft_len, 'mod_order', mod_order, ...
        'snr_db', snr_db, 'n_frames', n_frames, 'delay', delay, 'seed0', seed0);
    s.pre_int = refs.pre_int; s.tr_int = refs.tr_int; s.pay_int = refs.pay_int;
    s.frames = frames;
end
