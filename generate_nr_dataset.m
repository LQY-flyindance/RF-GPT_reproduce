function generate_nr_dataset(outDir, numTarget, verbose)
% GENERATE_NR_DATASET  生成 5G NR 下行波形数据集（RF-GPT 复现，受控版）。
% 目标环境：MATLAB R2022b + 5G Toolbox 2.5（已按此版本核对 API）。
%
% ★ 受控设计（本版本与原始 MVP 的唯一区别）★
%   这个数据集刻意只让「三个标签」变化，其余全部固定，以便一个很小的模型能学清楚：
%       (1) 子载波间隔 SCS        : {15, 30} kHz
%       (2) SSB pattern           : {Case A, Case B, Case C}
%       (3) UE 个数               : {1, 2, 3}
%   固定不变：信道带宽(20 MHz)、调制(QPSK)、信噪比(无噪声/无信道)、CSI-RS(关)、
%             PDCCH(关)、SSB 出现(恒出现)、时长(10 ms)、功率(各 UE 等功率)。
%
% ★★ 为什么 SSB pattern 只取 A/B/C，而不是 A–E ★★
%   在 NR 里 SSB pattern 与「频段(FR) + SSB 的子载波间隔」是物理绑定的：
%       Case A = 15 kHz SSB (FR1)
%       Case B = 30 kHz SSB (FR1)
%       Case C = 30 kHz SSB (FR1)
%       Case D = 120 kHz SSB (FR2, 毫米波)
%       Case E = 240 kHz SSB (FR2, 毫米波)
%   D/E 属于 FR2，而且 Case E 的 SSB 占 20RB×240kHz = 57.6 MHz，连 50 MHz 信道都放不下，
%   必须用 ≥100 MHz 信道。也就是说「A–E 全覆盖」和「带宽固定」在物理上不可兼得：覆盖 D/E
%   就必然让带宽和频段一起变，反而给小模型引入额外混杂因素。因此本受控数据集只取 FR1 的
%   A/B/C（也是 sub-6GHz 真实部署里最主流的三种），把带宽真正固定下来。
%
% ★★ SCS 与 SSB pattern 的物理耦合（务必知道）★★
%   本版本采用「单一 numerology」（SSB 的 SCS = 载波数据 SCS），这样谱图里只有一种栅格密度、
%   SCS 这个任务不会因为图里出现两种密度而产生歧义，且波形生成最稳。代价是：
%       scs = 15  <=>  Case A
%       scs = 30  <=>  Case B 或 Case C
%   即 SCS 与「是不是 Case A」是绑定的（NR 标准本身就如此）。但 Case B 与 Case C 同为 30 kHz，
%   所以 SCS 并不能完全确定 pattern——区分 B/C 仍然只能靠 SSB 的时域结构。采样时先均匀抽 SCS，
%   保证 SCS 的两类样本平衡；pattern 则在 30 kHz 下再均匀抽 B/C。
%
% ★ benchmark 友好 ★
%   每个样本写出完整 meta（= 仿真器的完美 ground truth），包含 WTR / NRIE(SCS,SSB,UE数) /
%   WBOD(时频重叠) 全部所需标注，便于后续直接构建 benchmark。其中 overlap_global_label 已按
%   论文 WBOD-Easy 的聚合规则（基于「时隙窗 + PRB 区间」）预先算好并写入 meta。
%
% 用法：
%   generate_nr_dataset                          % 默认: dataset_nr/，500 个样本
%   generate_nr_dataset('dataset_nr', 30)        % 先小批验证（建议先跑 30 看 3×3×... 各格是否齐）
%   generate_nr_dataset('dataset_nr', 2000, true)% 放量；verbose=true 打印被拒原因
%
% 输出（与 spectrogram.py / gen_SFT.py 约定一致）：
%   outDir/iq/   nr_000000.bin   交错 float32: [I0,Q0,I1,Q1,...]
%   outDir/meta/ nr_000000.json  每样本完整元数据
%   （谱图 spec/ 由 Python 端 spectrogram.py 生成，本脚本不画图）

    if nargin < 1 || isempty(outDir),    outDir    = 'dataset_nr'; end
    if nargin < 2 || isempty(numTarget), numTarget = 750;          end
    if nargin < 3 || isempty(verbose),   verbose   = false;        end

    % ===== 0. 前置检查 + 输出目录 =====
    assert(~isempty(which('nrWaveformGenerator')), ...
        '未找到 nrWaveformGenerator：请确认已安装并加载 5G Toolbox。');
    iqDir   = fullfile(outDir, 'iq');
    metaDir = fullfile(outDir, 'meta');
    if ~exist(iqDir,   'dir'), mkdir(iqDir);   end
    if ~exist(metaDir, 'dir'), mkdir(metaDir); end

    % ===== 1. 受控参数空间 =====
    OPT.scs_choices   = [15 30];     % (1) 数据/载波 SCS（kHz）—— 变化
    OPT.numUE_choices = [1 2 3];     % (3) UE 数 —— 变化
    % (2) SSB pattern 随 SCS 派生（单一 numerology）：15->A，30->{B,C}
    OPT.bw_mhz        = 20;          % 信道带宽（MHz）—— 固定
    OPT.modulation    = 'QPSK';      % PDSCH 调制 —— 固定
    OPT.numSubframes  = 10;          % 10 子帧 = 10 ms —— 固定
    OPT.ssb_period_ms = 20;          % SSB 周期（ms）—— 固定（10 ms 帧内 SSB 必可见）
    OPT.maxAttempts   = numTarget * 20;

    % 复现性：固定随机种子（想每次不同就改 rng('shuffle')）
    rng(0);

    % N_RB（传输带宽配置）FR1 @ 20 MHz（TS 38.101-1 Table 5.3.2-1）
    NRB = containers.Map('KeyType','double','ValueType','double');
    NRB(15) = 106;
    NRB(30) = 51;

    collected = 0; attempts = 0;
    fprintf('开始生成（受控：仅 SCS / SSB pattern / UE 数 变化）：目标 %d -> %s\n', ...
            numTarget, outDir);

    while collected < numTarget && attempts < OPT.maxAttempts
        attempts = attempts + 1;
        try
            % ---------- 1.1 抽样三个变化标签 ----------
            scs = randpick(OPT.scs_choices);                 % (1) SCS
            if scs == 15
                ssbPattern = 'Case A';
            else
                ssbPattern = randpick({'Case B','Case C'});  % (2) SSB pattern
            end
            nrb   = NRB(scs);
            numUE = randpick(OPT.numUE_choices);             % (3) UE 数
            if numUE > floor(nrb/4)
                error('skip:ue', 'numUE 太多，每 UE 不足 4 RB');
            end
            bw = OPT.bw_mhz;

            % ---------- 1.2 构建 DL 载波配置（单一 numerology）----------
            cfg = nrDLCarrierConfig;
            cfg.FrequencyRange   = 'FR1';
            cfg.ChannelBandwidth = bw;
            cfg.NumSubframes     = OPT.numSubframes;
            cfg.NCellID          = randi([0 1007]);

            cfg.SCSCarriers{1}.SubcarrierSpacing = scs;
            cfg.SCSCarriers{1}.NSizeGrid         = nrb;
            cfg.SCSCarriers{1}.NStartGrid        = 0;

            cfg.BandwidthParts{1}.SubcarrierSpacing = scs;
            cfg.BandwidthParts{1}.NSizeBWP          = nrb;
            cfg.BandwidthParts{1}.NStartBWP         = 0;
            cfg.BandwidthParts{1}.BandwidthPartID   = 1;

            % ---------- 1.3 清空控制信道，避免与改小的 BWP 冲突 ----------
            try
                cfg.PDCCH        = {};
                cfg.SearchSpaces = {};
                cfg.CORESET      = {};
            catch
                for ii = 1:numel(cfg.PDCCH)
                    try, cfg.PDCCH{ii}.Enable = false; catch, end
                end
            end
            pdcchPresent = false;

            % ---------- 1.4 SSB（恒出现，单一 numerology：SSB SCS = 数据 SCS）----------
            cfg.SSBurst.Enable       = true;
            cfg.SSBurst.BlockPattern = ssbPattern;
            try, cfg.SSBurst.Period                  = OPT.ssb_period_ms; catch, end
            try, cfg.SSBurst.SubcarrierSpacingCommon = scs;               catch, end
            ssbSCS = scs;   % 单一 numerology

            % ---------- 1.5 CSI-RS 关闭（固定）----------
            csirsCount = 0;
            for ii = 1:numel(cfg.CSIRS)
                try, cfg.CSIRS{ii}.Enable = false; catch, end
            end

            % ---------- 1.6 时间栅格 ----------
            slotsPerSubframe = scs / 15;                      % FR1: 15->1, 30->2
            numSlots         = OPT.numSubframes * slotsPerSubframe;
            slotDurMs        = 1 / slotsPerSubframe;          % 每 slot 时长(ms)

            % ---------- 1.7 多 UE 分配（无 RE 冲突；制造多样的时/频重叠）----------
            % num_ues=1：单 UE，随机频段 + 随机时窗。
            % num_ues>=2：每个场景随机选一种复用方式（保证不会“时频同时重叠”=不冲突）：
            %   'freq'：频域分块互不重叠(of=0)，时窗随机可重叠 -> 标签为 neither / time-only
            %   'time'：时域分块互不重叠(ot=0)，频段随机可重叠 -> 标签为 neither / frequency-only
            % 因此整套数据覆盖 {neither, time-only, frequency-only}；'both'(物理冲突)不会出现。
            if numUE == 1
                muxMode = 'single';
            else
                muxMode = randpick({'freq','time'});
            end
            [prbStart, prbEnd, slotStart, slotEnd] = allocateUEs(numUE, nrb, numSlots, muxMode);

            pdschList   = cell(1, numUE);
            signalsMeta = repmat(emptySignal(), 1, numUE);
            for u = 1:numUE
                p = nrWavegenPDSCHConfig;
                p.Enable          = true;
                p.BandwidthPartID = 1;
                p.RNTI            = u;
                p.Modulation      = OPT.modulation;          % 固定 QPSK
                p.NumLayers       = 1;

                % 频域：0-based PRB（BWP 内）
                p.PRBSet = prbStart(u):prbEnd(u);

                % 时域(slot)：Period=整段(故不重复)，SlotAllocation=该 UE 的绝对 slot 窗
                p.Period         = numSlots;
                p.SlotAllocation = slotStart(u):slotEnd(u);

                % 时域(符号)：mapping type A，整 slot（S=0,L=14）；DM-RS(typeA) 落在分配内
                p.MappingType      = 'A';
                p.SymbolAllocation = [0 14];

                pdschList{u} = p;
                span = prbEnd(u) - prbStart(u) + 1;
                signalsMeta(u) = makeSignal(u, u, OPT.modulation, ...
                    prbStart(u), prbEnd(u), span, 0, 14, 1, 0.0, ...
                    slotStart(u), slotEnd(u), slotDurMs, scs);
            end
            cfg.PDSCH = pdschList;

            % ---------- 1.8 生成波形 ----------
            [waveform, waveInfo] = nrWaveformGenerator(cfg);
            if isempty(waveform)
                error('skip:empty', '空波形');
            end
            waveform = waveform(:, 1);                        % 取第 1 端口，单通道
            fs = waveformSampleRate(waveInfo, waveform, OPT.numSubframes);

            % ---------- 1.9 重叠 ground truth（WBOD-Easy 全局标签）----------
            overlapLabel = overlapGlobalLabel(signalsMeta);

            % ---------- 1.10 写 IQ ----------
            wid    = sprintf('nr_%06d', collected);
            writeIQ(fullfile(iqDir, [wid '.bin']), waveform);

            % ---------- 1.11 组装并写 metadata（带齐全部标注）----------
            meta = struct();
            meta.waveform_id            = wid;
            meta.technology             = 'NR';
            meta.link_direction         = 'DL';
            meta.frequency_range        = 'FR1';
            meta.channel_bandwidth_mhz  = bw;                % 固定
            meta.subcarrier_spacing_khz = scs;               % 任务: SCS
            meta.n_size_grid            = nrb;
            meta.sample_rate_hz         = fs;
            meta.num_subframes          = OPT.numSubframes;
            meta.duration_ms            = OPT.numSubframes;  % 1 subframe = 1 ms
            meta.slots_per_subframe     = slotsPerSubframe;
            meta.num_slots              = numSlots;
            meta.slot_duration_ms       = slotDurMs;
            meta.ssb     = struct('present', true, 'pattern', ssbPattern, ...
                                  'scs_khz', ssbSCS, 'period_ms', OPT.ssb_period_ms);
            meta.pdcch_present = logical(pdcchPresent);
            meta.csirs   = struct('present', false, 'count', csirsCount);
            meta.num_ues = numUE;                            % 任务: UE 数
            meta.mux_mode = muxMode;                         % 'single'/'freq'/'time'
            meta.modulation_fixed = OPT.modulation;          % 固定值（记录便于核对）
            meta.overlap_global_label = overlapLabel;        % 任务: 时频重叠(WBOD-Easy GT)
            meta.iq_path = ['iq/'   wid '.bin'];
            meta.spectrogram_path = ['spec/' wid '.png'];
            meta.signals = signalsMeta;

            writeJSON(fullfile(metaDir, [wid '.json']), meta);

            collected = collected + 1;
            if mod(collected, 50) == 0
                fprintf('  已收集 %d / %d（尝试 %d 次）\n', collected, numTarget, attempts);
            end

        catch ME
            if verbose
                fprintf('  [拒绝] %s | %s\n', ME.identifier, ME.message);
            end
            continue;   % 拒绝采样：跳过非法/失败配置
        end
    end

    fprintf('完成：收集 %d 个有效样本，共尝试 %d 次。\n', collected, attempts);
    if collected < numTarget
        warning('未达目标数量。用 verbose=true 看拒绝原因（本受控配置成功率应接近 100%%）。');
    end
end

% ========================= 辅助函数 =========================

function v = randpick(choices)
    if iscell(choices)
        v = choices{randi(numel(choices))};
    else
        v = choices(randi(numel(choices)));
    end
end

function [prbS, prbE, slotS, slotE] = allocateUEs(numUE, nrb, numSlots, muxMode)
% 返回每个 UE 的 0-based 闭区间：PRB [prbS,prbE]，slot [slotS,slotE]。
% 三种模式保证「绝不在时频上同时重叠」（即无 RE 冲突）。
    prbS  = zeros(1, numUE); prbE  = zeros(1, numUE);
    slotS = zeros(1, numUE); slotE = zeros(1, numUE);

    switch muxMode
        case 'single'
            [prbS(1),  prbE(1)]  = randSpan(0, nrb-1,      max(2, floor(nrb/4)),      nrb);
            [slotS(1), slotE(1)] = randSpan(0, numSlots-1, max(1, round(numSlots/5)), numSlots);

        case 'freq'   % 频分：频域互不重叠(of=0)，时窗随机(ot 变化)
            chunk = floor(nrb / numUE);
            for u = 1:numUE
                lo = (u-1)*chunk;
                hi = min(u*chunk - 1, nrb - 1);
                if hi < lo, hi = lo; end
                [prbS(u),  prbE(u)]  = randSpan(lo, hi, max(1, floor((hi-lo+1)/2)), hi-lo+1);
                [slotS(u), slotE(u)] = randSpan(0, numSlots-1, max(1, round(numSlots/5)), numSlots);
            end

        otherwise     % 'time' 时分：时域互不重叠(ot=0)，频段随机(of 变化)
            blk = floor(numSlots / numUE);
            for u = 1:numUE
                lo = (u-1)*blk;
                hi = min(u*blk - 1, numSlots - 1);
                if hi < lo, hi = lo; end
                [slotS(u), slotE(u)] = randSpan(lo, hi, max(1, floor((hi-lo+1)/2)), hi-lo+1);
                [prbS(u),  prbE(u)]  = randSpan(0, nrb-1, max(2, floor(nrb/4)), nrb);
            end
    end
end

function [s, e] = randSpan(lo, hi, minLen, maxLen)
% 在 [lo,hi]（闭区间）内随机取一个长度 ∈ [minLen,maxLen] 的子区间 [s,e]（闭区间）。
    avail  = hi - lo + 1;
    minLen = max(1, min(minLen, avail));
    maxLen = max(minLen, min(maxLen, avail));
    L = randi([minLen, maxLen]);
    s = lo + randi([0, avail - L]);
    e = s + L - 1;
end

function lab = overlapGlobalLabel(sig)
% 论文 WBOD-Easy 的全局重叠标签（Eq.33-34 聚合）。
% 时间支撑用 slot 闭区间 [slot_start, slot_end]，频率支撑用 PRB 闭区间 [prb_start, prb_end]。
% （本场景内所有 UE 同 SCS，故用 slot/PRB 整数区间判重叠即精确。）
    n = numel(sig);
    if n < 2, lab = 'neither'; return; end
    hasT = false; hasF = false; hasBoth = false;
    for i = 1:n
        for j = i+1:n
            % 半开区间相交判定：max(start) < min(end_exclusive)
            tOv = max(sig(i).slot_start, sig(j).slot_start) < ...
                  min(sig(i).slot_end + 1, sig(j).slot_end + 1);
            fOv = max(sig(i).prb_start,  sig(j).prb_start)  < ...
                  min(sig(i).prb_end  + 1, sig(j).prb_end  + 1);
            if tOv && fOv
                hasBoth = true;
            elseif tOv
                hasT = true;
            elseif fOv
                hasF = true;
            end
        end
    end
    if hasBoth
        lab = 'both';
    elseif hasT && hasF
        lab = 'both';
    elseif hasT
        lab = 'time-only';
    elseif hasF
        lab = 'frequency-only';
    else
        lab = 'neither';
    end
end

function fs = waveformSampleRate(waveInfo, waveform, numSubframes)
% 直接从 nrWaveformGenerator 的第二个返回值读取真实输出采样率，失败则由样本数反推。
    fs = [];
    try
        grids = waveInfo.ResourceGrids;
        rates = [];
        for k = 1:numel(grids)
            rates = [rates, double([grids(k).Info.SampleRate])]; %#ok<AGROW>
        end
        if ~isempty(rates)
            fs = max(rates);
        end
    catch
        fs = [];
    end
    if isempty(fs) || ~isfinite(fs) || fs <= 0
        fs = size(waveform, 1) / (numSubframes * 1e-3);
    end
end

function writeIQ(path, w)
% 交错 float32 写盘：[I0,Q0,I1,Q1,...]，Python 端 np.fromfile(...,float32) 直接读。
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
    try
        txt = jsonencode(s, 'PrettyPrint', true);   % R2022b 支持
    catch
        txt = jsonencode(s);
    end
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
               'time_start_ms',0.0,'time_end_ms',0.0,'time_span_ms',0.0, ...
               'freq_start_hz',0.0,'freq_end_hz',0.0);
end

function s = makeSignal(idx, rnti, modu, p0, p1, pspan, s0, slen, layers, pdb, ...
                        slotStart, slotEnd, slotDurMs, scs)
    slotSpan = slotEnd - slotStart + 1;
    tStart   = slotStart    * slotDurMs;
    tEnd     = (slotEnd + 1) * slotDurMs;        % 占用的最后一个 slot 的结束时刻
    tSpan    = slotSpan     * slotDurMs;
    scHz     = scs * 1e3;                         % 子载波间隔(Hz)
    fStart   = p0       * 12 * scHz;             % 栅格相对基带频率（subcarrier 0 = 0 Hz）
    fEnd     = (p1 + 1) * 12 * scHz;
    s = struct('ue_index',idx,'rnti',rnti,'modulation',modu, ...
               'prb_start',p0,'prb_end',p1,'prb_span',pspan, ...
               'sym_start',s0,'sym_len',slen,'num_layers',layers,'relative_power_db',pdb, ...
               'slot_start',slotStart,'slot_end',slotEnd,'slot_span',slotSpan, ...
               'time_start_ms',tStart,'time_end_ms',tEnd,'time_span_ms',tSpan, ...
               'freq_start_hz',fStart,'freq_end_hz',fEnd);
end