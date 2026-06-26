function generate_lte_dataset(outDir, numTarget, verbose)
% GENERATE_LTE_DATASET  生成 4G LTE 下行波形数据集（RF-GPT 复现，受控版）。
% 目标环境：MATLAB R2022b + LTE Toolbox（注意：是 LTE Toolbox，不是 5G Toolbox）。
%
% ★ 受控设计（与 NR 受控版平行）★
%   只让「三个标签」变化，其余全部固定。三个变量里 UE 数是你指定的，另两个我挑了 LTE 谱图上
%   最“肉眼可分、利于 VLM 识别”的两个特征：
%       (1) 信道带宽 channel bandwidth : {5, 10, 20} MHz  <-> NDLRB {25, 50, 100}
%             —— 频谱占用宽度，谱图里一眼可分（窄/中/满带）。
%       (2) 双工方式 duplex mode        : {FDD, TDD}
%             —— 时域占用结构：FDD 十个子帧连续都有 DL；TDD 有周期性的上行子帧→谱图里出现
%                规律的“空白时间列”（gap）。这是时间轴上极强的视觉特征。
%       (3) UE 个数                     : {1, 2, 3}
%   固定不变：SCS 15 kHz（LTE 本就固定）、CP=Normal、CRS=1 端口、调制=QPSK、控制区 CFI=2、
%             时长 10 ms、各 UE 等功率。
%   （为什么不用“调制阶数”当变量：QPSK/16/64QAM 改的是星座、几乎不改功率谱形状，谱图上看不出，
%     对 VLM 不是有效视觉特征；故固定为 QPSK。带宽+双工才是 LTE 谱图最显著的两个视觉维度。）
%
% ★ TDD 是怎么落到谱图上的 ★
%   采用 UL-DL 配置 1（子帧序列 D S U U D D S U U D，TS 36.211 Table 4.2-2）：
%   子帧 2,3,7,8 为上行→DL 波形里这几段为空（gap）；子帧 1,6 为特殊子帧（DwPTS 有 DL，放 CRS+控制区）；
%   子帧 0,4,5,9 为下行（CRS+同步+控制区+PDSCH）。FDD 则十个子帧全是下行（连续）。
%   PSS/SSS 的位置由工具箱按 DuplexMode 自动放置（FDD: 子帧0/5；TDD: SSS 在 0/5、PSS 在特殊子帧 1/6），
%   本脚本对每个 D/S 子帧都调用 ltePSS/ltePSSIndices 并“非空才写”，因此 FDD/TDD 都正确。
%
% ★ benchmark 友好 ★
%   每样本写完整 meta（仿真器完美 GT），含 WTR（协议=LTE）/ 带宽 / 双工 / UE 数 / WBOD(时频重叠)。
%   overlap_global_label 已按 WBOD-Easy 规则（slot 窗 + PRB 区间）预先算好写入 meta。
%
% ★ 多 UE 重叠多样性（与 NR 平行）★
%   num_ues>=2 时每条场景随机选 freq/time 复用（都保证无 RE 冲突），使数据覆盖
%   {neither, time-only, frequency-only}。
%
% ⚠ 我无法在本机实跑 MATLAB。必备信道 API 很稳；风险点：TDD 的特殊子帧 + lteOFDMModulate。
%   请先小批跑并开 verbose 确认 FDD/TDD 两种都能产出：
%       generate_lte_dataset('dataset_lte', 50, true)
%   若 TDD 大量被拒，把报错贴回来。
%
% 输出（目录约定与 NR 版一致，spectrogram_lte.py 直接可用）：
%   outDir/iq/   lte_000000.bin   交错 float32: [I0,Q0,I1,Q1,...]
%   outDir/meta/ lte_000000.json  每样本完整元数据

    if nargin < 1 || isempty(outDir),    outDir    = 'dataset_lte'; end
    if nargin < 2 || isempty(numTarget), numTarget = 750;           end
    if nargin < 3 || isempty(verbose),   verbose   = false;         end

    % ===== 0. 前置检查 + 输出目录 =====
    assert(~isempty(which('lteOFDMModulate')), ...
        '未找到 LTE Toolbox 函数（如 lteOFDMModulate）：请确认已安装并加载 LTE Toolbox。');
    iqDir   = fullfile(outDir, 'iq');
    metaDir = fullfile(outDir, 'meta');
    if ~exist(iqDir,   'dir'), mkdir(iqDir);   end
    if ~exist(metaDir, 'dir'), mkdir(metaDir); end

    % ===== 1. 受控参数空间 =====
    OPT.ndlrb_choices  = [25 50 100];   % (1) 带宽：5/10/20 MHz —— 变化（视觉特征：频谱宽度）
    OPT.duplex_choices = {'FDD','TDD'}; % (2) 双工 —— 变化（视觉特征：时域 gap）
    OPT.numUE_choices  = [1 2 3];       % (3) UE 数 —— 变化
    OPT.modulation     = 'QPSK';        % 调制 —— 固定
    OPT.crsPorts       = 1;             % CRS 端口 —— 固定（单端口 SISO）
    OPT.cfi            = 2;             % 控制区符号数 —— 固定
    OPT.numSubframes   = 10;            % 10 子帧 = 10 ms —— 固定
    OPT.tddConfig      = 1;             % TDD UL-DL 配置（D S U U D D S U U D）—— 固定
    OPT.ssc            = 7;             % TDD 特殊子帧配置（Normal CP: DwPTS 较长）—— 固定
    OPT.maxAttempts    = numTarget * 30;

    BWMAP = containers.Map([25 50 100], [5 10 20]);   % NDLRB -> 带宽 MHz

    rng(0);

    collected = 0; attempts = 0;
    fprintf('开始生成（受控 LTE DL；仅 带宽 / 双工 / UE 数 变化）：目标 %d -> %s\n', ...
            numTarget, outDir);

    while collected < numTarget && attempts < OPT.maxAttempts
        attempts = attempts + 1;
        try
            % ---------- 1.1 抽样三个变化标签 ----------
            nrb    = randpick(OPT.ndlrb_choices);     % (1) 带宽
            bw     = BWMAP(nrb);
            duplex = randpick(OPT.duplex_choices);    % (2) 双工
            numUE  = randpick(OPT.numUE_choices);     % (3) UE 数
            if numUE > floor(nrb/4)
                error('skip:ue', 'numUE 太多，每 UE 不足 4 RB');
            end

            % ---------- 1.2 eNB（小区）配置 ----------
            enb = struct();
            enb.NDLRB         = nrb;
            enb.CellRefP      = OPT.crsPorts;      % 1
            enb.NCellID       = randi([0 503]);
            enb.CyclicPrefix  = 'Normal';
            enb.DuplexMode    = duplex;
            enb.NFrame        = 0;
            enb.CFI           = OPT.cfi;           % 固定 2
            enb.Ng            = 'Sixth';
            enb.PHICHDuration = 'Normal';
            if strcmp(duplex, 'TDD')
                enb.TDDConfig = OPT.tddConfig;
                enb.SSC       = OPT.ssc;
            end

            % 每子帧方向（D/S/U）：FDD 全 D；TDD 按配置表。
            subTypes = subframeTypes(duplex, OPT.tddConfig);   % 1x10 cellstr

            % ---------- 1.3 时间栅格（与 NR 平行；LTE SCS 固定 15kHz -> 每子帧 1 个 14 符号 slot）----------
            slotsPerSubframe = 15 / 15;                             % = 1
            numSlots         = OPT.numSubframes * slotsPerSubframe; % = 10
            slotDurMs        = 1 / slotsPerSubframe;                % = 1 ms

            % ---------- 1.4 多 UE 分配（无 RE 冲突；制造多样的时/频重叠；仅在“下行子帧”内出现）----------
            if numUE == 1
                muxMode = 'single';
            else
                muxMode = randpick({'freq','time'});
            end
            [prbStart, prbEnd, slotStart, slotEnd] = allocateUEs(numUE, nrb, numSlots, muxMode);

            pdschList   = cell(1, numUE);
            signalsMeta = repmat(emptySignal(), 1, numUE);
            for u = 1:numUE
                pdsch = struct();
                pdsch.Modulation = OPT.modulation;   % 固定 QPSK
                pdsch.RNTI       = u;
                pdsch.NLayers    = 1;
                pdsch.TxScheme   = 'Port0';
                pdsch.PRBSet     = (prbStart(u):prbEnd(u))';   % 0-based 列向量
                pdschList{u}     = pdsch;
                span = prbEnd(u) - prbStart(u) + 1;
                signalsMeta(u) = makeSignal(u, u, OPT.modulation, ...
                    prbStart(u), prbEnd(u), span, 0, 14, 1, 0.0, ...
                    slotStart(u), slotEnd(u), slotDurMs);
            end

            % ---------- 1.5 逐子帧构建资源网格 ----------
            pssOK = false; pbchOK = false; pdcchOK = false;
            fullGrid = [];
            for sf = 0:(OPT.numSubframes - 1)
                enb.NSubframe = sf;
                sfGrid = lteDLResourceGrid(enb);          % 空网格（单子帧；K×14×CellRefP）
                st     = subTypes{sf+1};                  % 'D' / 'S' / 'U'

                if strcmp(st, 'U')
                    % 上行子帧：DL 波形里留空 -> 谱图 gap（TDD 的关键视觉特征）
                    fullGrid = cat(2, fullGrid, sfGrid);
                    continue;
                end

                % (a) CRS：下行/特殊子帧始终有
                sfGrid(lteCellRSIndices(enb)) = lteCellRS(enb);

                % (b) PSS/SSS：按 DuplexMode 自动定位（非空才写，FDD/TDD 通用）
                pssInd = ltePSSIndices(enb);
                if ~isempty(pssInd), sfGrid(pssInd) = ltePSS(enb); pssOK = true; end
                sssInd = lteSSSIndices(enb);
                if ~isempty(sssInd), sfGrid(sssInd) = lteSSS(enb); end

                % (c) PBCH：仅子帧 0（best-effort）
                if sf == 0
                    try
                        mib      = lteMIB(enb);
                        bchcoded = lteBCH(enb, mib);
                        pbchSym  = ltePBCH(enb, bchcoded);
                        pbchInd  = ltePBCHIndices(enb);
                        n        = size(pbchInd, 1);
                        sfGrid(pbchInd) = pbchSym(1:n);
                        pbchOK = true;
                    catch, end
                end

                % (d) 控制区 PCFICH + PDCCH：填满前 CFI 个符号（best-effort，下行/特殊子帧都填）
                try
                    sfGrid(ltePCFICHIndices(enb)) = ltePCFICH(enb, lteCFI(enb));
                catch, end
                try
                    pdcchInfo = ltePDCCHInfo(enb);
                    pdcchBits = randi([0 1], pdcchInfo.MTot, 1);
                    sfGrid(ltePDCCHIndices(enb)) = ltePDCCH(enb, pdcchBits);
                    pdcchOK = true;
                catch, end

                % (e) PDSCH：仅在“下行子帧”且落在该 UE 的 slot 窗内时填（特殊子帧不放 PDSCH，避开 DwPTS 复杂度）
                if strcmp(st, 'D')
                    for u = 1:numUE
                        if sf < slotStart(u) || sf > slotEnd(u)
                            continue;   % 本子帧在该 UE 时间窗之外
                        end
                        pdsch = pdschList{u};
                        ind   = ltePDSCHIndices(enb, pdsch, pdsch.PRBSet);  % 自动避开 CRS/控制区/同步
                        G     = numel(ind) * bitsPerSym(pdsch.Modulation);
                        cw    = randi([0 1], G, 1);
                        sfGrid(ind) = ltePDSCH(enb, pdsch, cw);
                    end
                end

                fullGrid = cat(2, fullGrid, sfGrid);
            end

            % ---------- 1.6 OFDM 调制整帧 ----------
            enb.NSubframe = 0;
            [waveform, modInfo] = lteOFDMModulate(enb, fullGrid);
            if isempty(waveform)
                error('skip:empty', '空波形');
            end
            waveform = waveform(:, 1);
            fs = waveformSampleRate(modInfo, waveform, OPT.numSubframes);

            % ---------- 1.7 重叠 ground truth（WBOD-Easy 全局标签）----------
            overlapLabel = overlapGlobalLabel(signalsMeta);

            % ---------- 1.8 写 IQ ----------
            wid = sprintf('lte_%06d', collected);
            writeIQ(fullfile(iqDir, [wid '.bin']), waveform);

            % ---------- 1.9 组装并写 metadata（与 NR schema 平行 + LTE 专有字段）----------
            meta = struct();
            meta.waveform_id           = wid;
            meta.technology            = 'LTE';
            meta.link_direction        = 'DL';
            meta.frequency_range       = 'N/A';            % LTE 不用 FR1/FR2，占位保持 schema 一致
            meta.channel_bandwidth_mhz = bw;               % 任务: 带宽
            meta.subcarrier_spacing_khz= 15;               % LTE 固定 15 kHz
            meta.n_size_grid           = nrb;              % = NDLRB
            meta.sample_rate_hz        = fs;
            meta.num_subframes         = OPT.numSubframes;
            meta.duration_ms           = OPT.numSubframes;
            meta.slots_per_subframe    = slotsPerSubframe; % = 1
            meta.num_slots             = numSlots;         % = 10
            meta.slot_duration_ms      = slotDurMs;        % = 1 ms
            meta.cyclic_prefix         = 'Normal';
            meta.duplex_mode           = duplex;           % 任务: 双工 FDD/TDD
            if strcmp(duplex, 'TDD')
                meta.tdd_config = OPT.tddConfig;
                meta.tdd_ssc    = OPT.ssc;
            end
            % 保留 NR 字段（置 absent），让 spectrogram_lte.py / captioner 不报错：
            meta.ssb   = struct('present', false, 'pattern', 'N/A', 'period', 0);
            meta.csirs = struct('present', false, 'count', 0);
            % LTE 专有特征字段：
            meta.crs          = struct('present', true, 'ports', OPT.crsPorts);
            meta.pss_sss      = struct('present', logical(pssOK));
            meta.pbch_present  = logical(pbchOK);
            meta.pdcch_present = logical(pdcchOK);
            meta.cfi          = OPT.cfi;
            meta.num_ues      = numUE;                     % 任务: UE 数
            meta.mux_mode     = muxMode;
            meta.modulation_fixed = OPT.modulation;
            meta.overlap_global_label = overlapLabel;      % 任务: 时频重叠(WBOD-Easy GT)
            meta.iq_path          = ['iq/'   wid '.bin'];
            meta.spectrogram_path = ['spec/' wid '.png'];
            meta.signals          = signalsMeta;

            writeJSON(fullfile(metaDir, [wid '.json']), meta);

            collected = collected + 1;
            if mod(collected, 50) == 0
                fprintf('  已收集 %d / %d（尝试 %d 次）\n', collected, numTarget, attempts);
            end

        catch ME
            if verbose
                fprintf('  [拒绝] %s | %s\n', ME.identifier, ME.message);
            end
            continue;
        end
    end

    fprintf('完成：收集 %d 个有效样本，共尝试 %d 次。\n', collected, attempts);
    if collected < numTarget
        warning(['未达目标数量。用 verbose=true 看拒绝原因。若拒绝集中在 TDD，多半是特殊子帧/' ...
                 'lteOFDMModulate 的版本差异，把报错发我。']);
    end
end

% ========================= 辅助函数 =========================

function t = subframeTypes(duplex, tddConfig)
% 返回 1x10 cellstr：每个子帧的方向 'D'(下行)/'S'(特殊)/'U'(上行)。
% FDD：全 D。TDD：TS 36.211 Table 4.2-2 的 UL-DL 配置 0..6。
    if strcmp(duplex, 'FDD')
        t = repmat({'D'}, 1, 10);
        return;
    end
    table = {
        {'D','S','U','U','U','D','S','U','U','U'};  % config 0
        {'D','S','U','U','D','D','S','U','U','D'};  % config 1
        {'D','S','U','D','D','D','S','U','D','D'};  % config 2
        {'D','S','U','U','U','D','D','D','D','D'};  % config 3
        {'D','S','U','U','D','D','D','D','D','D'};  % config 4
        {'D','S','U','D','D','D','D','D','D','D'};  % config 5
        {'D','S','U','U','U','D','S','U','U','D'};  % config 6
    };
    t = table{tddConfig + 1};
end

function v = randpick(choices)
    if iscell(choices)
        v = choices{randi(numel(choices))};
    else
        v = choices(randi(numel(choices)));
    end
end

function b = bitsPerSym(m)
    switch m
        case 'QPSK',   b = 2;
        case '16QAM',  b = 4;
        case '64QAM',  b = 6;
        case '256QAM', b = 8;
        otherwise,     b = 2;
    end
end

function [prbS, prbE, slotS, slotE] = allocateUEs(numUE, nrb, numSlots, muxMode)
% 每个 UE 的 0-based 闭区间：PRB [prbS,prbE]、slot [slotS,slotE]。保证无 RE 冲突。
%   single：随机频段 + 随机时窗。
%   freq  ：频域分块不重叠(of=0) + 随机时窗 -> neither / time-only
%   time  ：时域分块不重叠(ot=0) + 随机频段 -> neither / frequency-only
    prbS  = zeros(1, numUE); prbE  = zeros(1, numUE);
    slotS = zeros(1, numUE); slotE = zeros(1, numUE);
    switch muxMode
        case 'single'
            [prbS(1),  prbE(1)]  = randSpan(0, nrb-1,      max(2, floor(nrb/4)),      nrb);
            [slotS(1), slotE(1)] = randSpan(0, numSlots-1, max(1, round(numSlots/5)), numSlots);
        case 'freq'
            chunk = floor(nrb / numUE);
            for u = 1:numUE
                lo = (u-1)*chunk; hi = min(u*chunk-1, nrb-1); if hi<lo, hi=lo; end
                [prbS(u),  prbE(u)]  = randSpan(lo, hi, max(1, floor((hi-lo+1)/2)), hi-lo+1);
                [slotS(u), slotE(u)] = randSpan(0, numSlots-1, max(1, round(numSlots/5)), numSlots);
            end
        otherwise   % 'time'
            blk = floor(numSlots / numUE);
            for u = 1:numUE
                lo = (u-1)*blk; hi = min(u*blk-1, numSlots-1); if hi<lo, hi=lo; end
                [slotS(u), slotE(u)] = randSpan(lo, hi, max(1, floor((hi-lo+1)/2)), hi-lo+1);
                [prbS(u),  prbE(u)]  = randSpan(0, nrb-1, max(2, floor(nrb/4)), nrb);
            end
    end
end

function [s, e] = randSpan(lo, hi, minLen, maxLen)
    avail  = hi - lo + 1;
    minLen = max(1, min(minLen, avail));
    maxLen = max(minLen, min(maxLen, avail));
    L = randi([minLen, maxLen]);
    s = lo + randi([0, avail - L]);
    e = s + L - 1;
end

function lab = overlapGlobalLabel(sig)
% 论文 WBOD-Easy 全局重叠标签。时间用 slot 闭区间、频率用 PRB 闭区间。
    n = numel(sig);
    if n < 2, lab = 'neither'; return; end
    hasT = false; hasF = false; hasBoth = false;
    for i = 1:n
        for j = i+1:n
            tOv = max(sig(i).slot_start, sig(j).slot_start) < ...
                  min(sig(i).slot_end + 1, sig(j).slot_end + 1);
            fOv = max(sig(i).prb_start,  sig(j).prb_start)  < ...
                  min(sig(i).prb_end  + 1, sig(j).prb_end  + 1);
            if tOv && fOv, hasBoth = true;
            elseif tOv,    hasT = true;
            elseif fOv,    hasF = true;
            end
        end
    end
    if hasBoth || (hasT && hasF)
        lab = 'both';
    elseif hasT
        lab = 'time-only';
    elseif hasF
        lab = 'frequency-only';
    else
        lab = 'neither';
    end
end

function fs = waveformSampleRate(info, waveform, numSubframes)
    fs = [];
    try, fs = double(info.SamplingRate); catch, fs = []; end
    if isempty(fs) || ~isfinite(fs) || fs <= 0
        fs = numel(waveform) / (numSubframes * 1e-3);
    end
end

function writeIQ(path, w)
    w = w(:);
    inter = zeros(2*numel(w), 1, 'single');
    inter(1:2:end) = single(real(w));
    inter(2:2:end) = single(imag(w));
    fid = fopen(path, 'w');
    if fid < 0, error('skip:io', '无法写 %s', path); end
    fwrite(fid, inter, 'float32');
    fclose(fid);
end

function writeJSON(path, s)
    try, txt = jsonencode(s, 'PrettyPrint', true); catch, txt = jsonencode(s); end
    fid = fopen(path, 'w');
    if fid < 0, error('skip:io', '无法写 %s', path); end
    fwrite(fid, txt, 'char');
    fclose(fid);
end

function s = emptySignal()
    s = struct('ue_index',0,'rnti',0,'modulation','', ...
               'prb_start',0,'prb_end',0,'prb_span',0, ...
               'sym_start',0,'sym_len',0,'num_layers',0,'relative_power_db',0.0, ...
               'slot_start',0,'slot_end',0,'slot_span',0, ...
               'time_start_ms',0.0,'time_end_ms',0.0,'time_span_ms',0.0);
end

function s = makeSignal(idx, rnti, modu, p0, p1, pspan, s0, slen, layers, pdb, ...
                        slotStart, slotEnd, slotDurMs)
    slotSpan = slotEnd - slotStart + 1;
    tStart   = slotStart     * slotDurMs;
    tEnd     = (slotEnd + 1)  * slotDurMs;
    tSpan    = slotSpan      * slotDurMs;
    s = struct('ue_index',idx,'rnti',rnti,'modulation',modu, ...
               'prb_start',p0,'prb_end',p1,'prb_span',pspan, ...
               'sym_start',s0,'sym_len',slen,'num_layers',layers,'relative_power_db',pdb, ...
               'slot_start',slotStart,'slot_end',slotEnd,'slot_span',slotSpan, ...
               'time_start_ms',tStart,'time_end_ms',tEnd,'time_span_ms',tSpan);
end