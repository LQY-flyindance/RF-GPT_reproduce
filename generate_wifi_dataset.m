function generate_wifi_dataset(outDir, numTarget, verbose)
% GENERATE_WIFI_DATASET  生成 WLAN(802.11ax / HE / 下行) 波形数据集（RF-GPT 复现，受控版）。
% 目标环境：MATLAB R2022b + WLAN Toolbox（已按常见 API 写法核对；不同版本字段可能略有差异，
%          脚本对关键 API 都做了 try/catch 与启动期自检，发现不符会清楚报错而不是写错标签）。
%
% ★ 受控设计（与 NR 受控版一一对应）★
%   只让「三个标签」变化，其余全部固定，便于一个很小的 VLM 学清楚：
%       (1) num_users        : {1, 2, 4}        -> OFDMA 的 RU 数 -> 频率方向的“横条数”  [WNUC]
%       (2) num_packets      : {1, 2, 3}        -> 固定时窗内 PPDU 数 -> 时间方向的“突发数”
%       (3) packet_duration  : {short, long}    -> 每个包数据段时长 -> 时间方向的“突发宽度”
%   固定不变：信道带宽(CBW20)、采样率、调制(MCS 4=16QAM)、信道编码(LDPC)、GI(3.2us)、
%             发射天线(1)、每用户空时流(1)、无信道、无噪声、固定时窗长度(window_ms)。
%
% ★★ 为什么 num_users 只取 {1,2,4}（等分布局）★★
%   20 MHz OFDMA 里 RU 之间的“空子载波间隔”很窄；要让横条数对小模型最清楚，只用「等分」布局：
%       1 user -> 单个 242-tone（整带，HE-SU，一整块）
%       2 user -> 2×106-tone（中间一条明显的零能量缝）
%       4 user -> 4×52-tone（四条等宽）
%   等分布局的缝隙最规整、最易数。3 用户只能用 106+52+52 这种不等分，缝隙杂乱，故不取（可在
%   OPT.numUsers_choices 里自行加回）。注意：用户数=1 用 wlanHESUConfig（整带单用户），用户数>=2
%   用 wlanHEMUConfig 的 OFDMA（每个 RU 一个用户）。
%
% ★★ packet_duration 怎么做到“干净的短/长两类”★★
%   HE 包数据段的 OFDM 符号数由 APEPLength、MCS、RU 大小共同决定（RU 越小->同样字节数->符号越多->
%   越长）。所以同一个 APEPLength 在不同 num_users 下时长不同。做法：启动期对每个 num_users 用二分
%   搜索标定出“短(~0.30ms)”“长(~1.20ms)”各自的 APEPLength；主循环按目标取该值（带 ±10% 抖动增加多样
%   性），随后**实测**单包时长并按阈值判类（<0.6ms=short，>0.9ms=long，落在中间则拒绝重采样）。
%   即标签永远=实测真值，保证图里“看到的宽度”与标签一致。
%
% ★ 固定时窗 ★
%   每条样本是长度恒为 window_ms 的“捕获窗”：把 num_packets 个 PPDU（含包间 idle）放进去，其余补零。
%   时间轴尺度恒定 -> resize 到 512×512 后，“包数(突发数)”与“包时长(突发宽度)”都是稳定可学的视觉量。
%
% ★ 第 5 个 SFT 任务（特定任务）★
%   ofdma_multiuser = (num_users >= 2)。即“是否多用户 OFDMA”。视觉上=数据段是否被切成多条频率横条。
%   meta 里直接写 ofdma_multiuser 布尔，SFT 端据此出“是/否”问答。
%
% 用法：
%   generate_wifi_dataset                            % 默认 dataset_wifi/，500 个样本
%   generate_wifi_dataset('dataset_wifi', 30)        % 先小批验证（看 1/2/4 × 1/2/3 × short/long 是否齐）
%   generate_wifi_dataset('dataset_wifi', 2000, true)% 放量；verbose=true 打印被拒原因
%
% 输出（与 spectrogram.py / gen_SFT.py 约定一致）：
%   outDir/iq/   wifi_000000.bin   交错 float32: [I0,Q0,I1,Q1,...]
%   outDir/meta/ wifi_000000.json  每样本完整元数据
%   （谱图 spec/ 由 Python 端 spectrogram.py 生成，本脚本不画图）

    if nargin < 1 || isempty(outDir),    outDir    = 'dataset_wifi'; end
    if nargin < 2 || isempty(numTarget), numTarget = 750;            end
    if nargin < 3 || isempty(verbose),   verbose   = false;          end

    % ===== 0. 前置检查 + 输出目录 =====
    assert(~isempty(which('wlanHESUConfig')), ...
        '未找到 wlanHESUConfig：请确认已安装并加载 WLAN Toolbox。');
    assert(~isempty(which('wlanHEMUConfig')), ...
        '未找到 wlanHEMUConfig：请确认已安装并加载 WLAN Toolbox。');
    iqDir   = fullfile(outDir, 'iq');
    metaDir = fullfile(outDir, 'meta');
    if ~exist(iqDir,   'dir'), mkdir(iqDir);   end
    if ~exist(metaDir, 'dir'), mkdir(metaDir); end

    % ===== 1. 受控参数空间（只有这三个变化）=====
    OPT.numUsers_choices = [1 2 4];   % (1) 用户数 —— 变化（等分布局）
    OPT.numPkts_choices  = [1 2 3];   % (2) 包数   —— 变化
    OPT.dur_choices      = {'short','long'};   % (3) 包时长 —— 变化
    % —— 以下全部固定 ——
    OPT.cbw              = 'CBW20';   % 信道带宽 —— 固定 20 MHz
    OPT.mcs              = 4;         % 调制编码 —— 固定（16QAM, r=3/4）
    OPT.coding           = 'LDPC';    % 信道编码 —— 固定
    OPT.gi_us            = 3.2;       % 保护间隔(us) —— 固定
    OPT.nsts             = 1;         % 每用户空时流 —— 固定
    OPT.ntx              = 1;         % 发射天线 —— 固定
    OPT.window_ms        = 5.0;       % 捕获窗时长(ms) —— 固定（够放 3 个长包）
    OPT.idle_ms          = 0.1;       % 包间空闲(ms) —— 固定
    % 时长判类阈值（实测单包时长落入哪一类）；中间区拒绝重采样以保证两类清晰可分
    OPT.dur_short_max_ms = 0.6;       % <=0.6ms 记为 short
    OPT.dur_long_min_ms  = 0.9;       % >=0.9ms 记为 long
    OPT.dur_short_target = 0.30;      % 标定短包目标时长(ms)
    OPT.dur_long_target  = 1.20;      % 标定长包目标时长(ms)
    OPT.apep_search_hi   = 20000;     % APEPLength 二分上界(bytes)
    OPT.maxAttempts      = numTarget * 30;

    % 复现性：固定随机种子（想每次不同就改 rng('shuffle')）
    rng(0);

    % 采样率：CBW20 标称 20 MHz（不做过采样）。用 API 取，失败则回退常量。
    fsConst = getSampleRate(OPT.cbw);
    Nwin    = round(OPT.window_ms * 1e-3 * fsConst);
    fprintf('采样率 fs = %.3f MHz，捕获窗 = %.2f ms (%d 采样点)。\n', ...
            fsConst/1e6, OPT.window_ms, Nwin);

    % ===== 1.1 发现 OFDMA 等分布局的 AllocationIndex（按版本自动扫描，避免硬编码索引）=====
    %   对 num_users>=2，需要“RU 数==用户数、且每 RU 一个用户、RU 尺寸尽量等分”的 20MHz 分配索引。
    allocMap = buildAllocationMap(OPT.cbw, verbose);   % key=RU数(2/4...) -> AllocationIndex
    avail = [1];   % 1 用户走 HE-SU，恒可用
    for k = OPT.numUsers_choices
        if k == 1, continue; end
        if isKey(allocMap, k)
            avail(end+1) = k; %#ok<AGROW>
        else
            warning('未找到 %d 用户的等分 OFDMA 分配索引，本数据集将跳过 %d 用户。', k, k);
        end
    end
    OPT.numUsers_choices = sort(unique(avail));
    fprintf('可用 num_users 取值: [%s]\n', num2str(OPT.numUsers_choices));
    assert(any(OPT.numUsers_choices >= 2), ...
        '没有任何可用的多用户 OFDMA 布局；无法构建“是否多用户”任务，请检查 WLAN Toolbox 版本。');

    % ===== 1.2 标定每个 num_users 的 短/长 APEPLength =====
    apepShort = containers.Map('KeyType','double','ValueType','double');
    apepLong  = containers.Map('KeyType','double','ValueType','double');
    for k = OPT.numUsers_choices
        apepShort(k) = calibrateApep(k, OPT.dur_short_target, fsConst, allocMap, OPT);
        apepLong(k)  = calibrateApep(k, OPT.dur_long_target,  fsConst, allocMap, OPT);
        fprintf('  num_users=%d: APEP_short=%d B, APEP_long=%d B\n', ...
                k, apepShort(k), apepLong(k));
    end

    % ===== 2. 主循环：拒绝采样 =====
    collected = 0; attempts = 0;
    fprintf('开始生成（受控：仅 num_users / num_packets / packet_duration 变化）：目标 %d -> %s\n', ...
            numTarget, outDir);

    while collected < numTarget && attempts < OPT.maxAttempts
        attempts = attempts + 1;
        try
            % ---------- 2.1 抽样三个变化标签 ----------
            numUsers = randpick(OPT.numUsers_choices);
            numPkts  = randpick(OPT.numPkts_choices);
            durTgt   = randpick(OPT.dur_choices);              % 'short'/'long'

            % ---------- 2.2 选 APEPLength（带 ±10% 抖动）----------
            if strcmp(durTgt, 'short')
                apepBase = apepShort(numUsers);
            else
                apepBase = apepLong(numUsers);
            end
            apep = max(1, round(apepBase * (0.9 + 0.2*rand)));

            % ---------- 2.3 构建 cfg + 数据比特 ----------
            [cfg, ruSizes, allocIdx] = buildConfig(numUsers, apep, allocMap, OPT);
            bits = genBits(cfg, numUsers);

            % ---------- 2.4 实测单包时长 -> 判类；与目标不符则拒绝 ----------
            wf1     = wlanWaveformGenerator(bits, cfg, 'NumPackets', 1, 'IdleTime', 0);
            pktMs   = numel(wf1) / fsConst * 1e3;
            durClass = classifyDuration(pktMs, OPT);
            if isempty(durClass) || ~strcmp(durClass, durTgt)
                error('skip:dur', '单包 %.3fms 未落入目标类 %s（实测=%s）', pktMs, durTgt, ...
                      tern(isempty(durClass),'ambiguous',durClass));
            end

            % ---------- 2.5 生成整段捕获（num_packets 个包 + 包间 idle）----------
            wf = wlanWaveformGenerator(bits, cfg, ...
                    'NumPackets', numPkts, 'IdleTime', OPT.idle_ms*1e-3);
            if numel(wf) > Nwin
                error('skip:toolong', '捕获 %d > 窗 %d 采样点（%d 包 × %s）', ...
                      numel(wf), Nwin, numPkts, durTgt);
            end

            % ---------- 2.6 放入固定时窗（随机前导空闲），其余补零 ----------
            cap     = complex(zeros(Nwin, 1));
            maxLead = Nwin - numel(wf);
            lead    = randi([0, maxLead]);
            cap(lead+1 : lead+numel(wf)) = wf;

            % ---------- 2.7 写 IQ ----------
            wid = sprintf('wifi_%06d', collected);
            writeIQ(fullfile(iqDir, [wid '.bin']), cap);

            % ---------- 2.8 组装并写 metadata（带齐全部标注）----------
            meta = struct();
            meta.waveform_id           = wid;
            meta.technology            = 'WLAN';
            meta.standard              = '802.11ax';
            meta.link_direction        = 'DL';
            meta.phy_format            = tern(numUsers==1, 'HE-SU', 'HE-MU-OFDMA');
            meta.channel_bandwidth_mhz = 20;                 % 固定
            meta.sample_rate_hz        = fsConst;
            meta.mcs                   = OPT.mcs;             % 固定
            meta.modulation_fixed      = '16QAM';            % MCS4 对应（记录便于核对）
            meta.channel_coding        = OPT.coding;         % 固定
            meta.guard_interval_us     = OPT.gi_us;          % 固定
            meta.num_tx_antennas       = OPT.ntx;            % 固定
            % —— 三个变化标签 ——
            meta.num_users             = numUsers;           % 任务: 用户数 (WNUC)
            meta.num_packets           = numPkts;            % 任务: 包数
            meta.packet_duration_class = durClass;           % 任务: 包时长 (short/long)
            % —— 派生：第 5 个任务 ——
            meta.ofdma_multiuser       = (numUsers >= 2);    % 任务: 是否多用户 OFDMA (是/否)
            % —— 辅助/核对字段 ——
            meta.packet_duration_ms    = pktMs;              % 实测单包时长
            meta.idle_ms               = OPT.idle_ms;
            meta.window_ms             = OPT.window_ms;
            meta.lead_offset_ms        = lead / fsConst * 1e3;
            meta.allocation_index      = allocIdx;           % HE-SU 时为 -1
            meta.ru_sizes              = ruSizes;            % 每个 RU 的子载波数
            meta.iq_path               = ['iq/'   wid '.bin'];
            meta.spectrogram_path      = ['spec/' wid '.png'];
            meta.users                 = buildUsersMeta(numUsers, ruSizes, OPT);

            writeJSON(fullfile(metaDir, [wid '.json']), meta);

            collected = collected + 1;
            if mod(collected, 50) == 0
                fprintf('  已收集 %d / %d（尝试 %d 次）\n', collected, numTarget, attempts);
            end

        catch ME
            if verbose
                fprintf('  [拒绝] %s | %s\n', ME.identifier, ME.message);
            end
            continue;   % 拒绝采样：跳过非法/失败/未命中目标类的配置
        end
    end

    fprintf('完成：收集 %d 个有效样本，共尝试 %d 次。\n', collected, attempts);
    if collected < numTarget
        warning('未达目标数量。用 verbose=true 看拒绝原因。');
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

function s = tern(c, a, b)
    if c, s = a; else, s = b; end
end

function fs = getSampleRate(cbw)
% 取 CBW20 标称采样率；优先用 API，失败回退常量映射。
    fs = [];
    try
        c  = wlanHESUConfig; c.ChannelBandwidth = cbw;
        fs = wlanSampleRate(c);
    catch
        fs = [];
    end
    if isempty(fs) || ~isfinite(fs) || fs <= 0
        map = containers.Map({'CBW20','CBW40','CBW80','CBW160'}, ...
                             {20e6, 40e6, 80e6, 160e6});
        fs  = map(cbw);
    end
    fs = double(fs);
end

function MAP = buildAllocationMap(cbw, verbose)
% 扫描 20 MHz 的 AllocationIndex(0..223)，为每个“RU 数”挑一个“每 RU 一个用户、尺寸最等分”的索引。
% 返回 containers.Map: key=RU数 -> AllocationIndex。不硬编码索引，跨版本稳健。
    MAP      = containers.Map('KeyType','double','ValueType','double');
    bestVar  = containers.Map('KeyType','double','ValueType','double');
        for idx = 0:223
        try
            c = wlanHEMUConfig(idx);
        catch
            continue;   % 该索引在本版本/本带宽下非法
        end
        % 兼容性修复：部分版本 ChannelBandwidth 由 AllocationIndex 推导、为只读，
        % 直接赋值会报错。标量分配索引默认即 CBW20，设置失败时忽略即可，
        % 否则会因此跳过每一个索引、导致 OFDMA 布局一个都扫不到。
        try
            c.ChannelBandwidth = cbw;
        catch
        end
        [nru, nus, sizes] = ruCounts(c);
        if isnan(nru), continue; end
        if nru ~= nus, continue; end          % 要求“每个 RU 恰一个用户”（纯 OFDMA，非 MU-MIMO）
        if nru < 2 || nru > 8, continue; end   % 只关心多用户布局
        v = var(double(sizes));                % 尺寸越等分越好
        if ~isKey(bestVar, nru) || v < bestVar(nru)
            bestVar(nru) = v;
            MAP(nru)     = idx;
        end
    end
    if verbose
        ks = cell2mat(keys(MAP));
        for i = 1:numel(ks)
            fprintf('  [alloc] RU数=%d -> AllocationIndex=%d\n', ks(i), MAP(ks(i)));
        end
    end
end

function [nru, nus, sizes] = ruCounts(c)
% 从 HE-MU 配置取 RU 数 / 用户数 / 各 RU 子载波数；优先 cfg.RU/cfg.User，回退 ruInfo。
    nru = NaN; nus = NaN; sizes = [];
    try
        nru   = numel(c.RU);
        nus   = numel(c.User);
        sizes = cellfun(@(r) double(r.Size), c.RU);
        return;
    catch
    end
    try
        info  = ruInfo(c);
        nru   = double(info.NumRUs);
        if isfield(info, 'NumUsers'),  nus = double(info.NumUsers); else, nus = nru; end
        sizes = double(info.RUSizes);
    catch
        nru = NaN; nus = NaN; sizes = [];
    end
end

function [cfg, ruSizes, allocIdx] = buildConfig(numUsers, apep, allocMap, OPT)
% 按 num_users 构建固定参数的 HE 配置；返回 cfg、各 RU 尺寸、AllocationIndex(-1 表示 HE-SU)。
    if numUsers == 1
        cfg = wlanHESUConfig;
        cfg.ChannelBandwidth    = OPT.cbw;
        cfg.NumTransmitAntennas = OPT.ntx;
        cfg.GuardInterval       = OPT.gi_us;
        cfg.MCS                 = OPT.mcs;
        cfg.NumSpaceTimeStreams = OPT.nsts;
        cfg.ChannelCoding       = OPT.coding;
        cfg.APEPLength          = apep;
        allocIdx = -1;
        try
            [~,~,ruSizes] = ruInfoSU(cfg);
        catch
            ruSizes = 242;   % CBW20 整带
        end
    else
        assert(isKey(allocMap, numUsers), '缺少 %d 用户的 OFDMA 分配索引', numUsers);
        allocIdx = allocMap(numUsers);
        cfg = wlanHEMUConfig(allocIdx);
        % 同上：ChannelBandwidth 可能只读，赋值失败则忽略（默认即 CBW20）。
        try
            cfg.ChannelBandwidth = OPT.cbw;
        catch
        end
        cfg.NumTransmitAntennas = OPT.ntx;
        cfg.GuardInterval       = OPT.gi_us;
        for u = 1:numel(cfg.User)
            cfg.User{u}.MCS                 = OPT.mcs;
            cfg.User{u}.NumSpaceTimeStreams = OPT.nsts;
            cfg.User{u}.ChannelCoding       = OPT.coding;
            cfg.User{u}.APEPLength          = apep;
        end
        [~, ~, ruSizes] = ruCounts(cfg);
    end
end

function [nru, nus, sizes] = ruInfoSU(cfg) %#ok<INUSD>
% HE-SU 占整带：CBW20 -> 1 个 242-tone RU。
    nru = 1; nus = 1; sizes = 242;
end

function bits = genBits(cfg, numUsers)
% 按 PSDU 长度生成随机比特；HE-SU 返回列向量，HE-MU 返回 cell（每用户一组）。
    psdu = getPSDULength(cfg);   % SU: 标量(bytes)；MU: 向量(每用户 bytes)
    if numUsers == 1
        bits = randi([0 1], double(psdu(1))*8, 1, 'int8');
        bits = double(bits);
    else
        bits = cell(1, numel(psdu));
        for u = 1:numel(psdu)
            bits{u} = double(randi([0 1], double(psdu(u))*8, 1, 'int8'));
        end
    end
end

function ms = measurePktMs(numUsers, apep, fsConst, allocMap, OPT)
% 构建配置并生成 1 个包，返回单包时长(ms)。用于 APEP 标定。
    cfg  = buildConfig(numUsers, apep, allocMap, OPT);
    bits = genBits(cfg, numUsers);
    wf1  = wlanWaveformGenerator(bits, cfg, 'NumPackets', 1, 'IdleTime', 0);
    ms   = numel(wf1) / fsConst * 1e3;
end

function apep = calibrateApep(numUsers, targetMs, fsConst, allocMap, OPT)
% 二分搜索 APEPLength，使单包时长≈targetMs（时长随 APEP 单调增）。
    lo = 1; hi = OPT.apep_search_hi; apep = hi;
    for it = 1:16 %#ok<NASGU>
        mid = max(1, floor((lo+hi)/2));
        try
            d = measurePktMs(numUsers, mid, fsConst, allocMap, OPT);
        catch
            d = inf;   % 该 APEP 下生成失败，视为过长，向下收
        end
        if d < targetMs
            lo = mid;
        else
            hi = mid;
        end
        apep = mid;
        if hi - lo <= 1, break; end
    end
    apep = max(1, apep);
end

function cls = classifyDuration(pktMs, OPT)
% 实测单包时长 -> 'short'/'long'/''（中间区返回空串，主循环据此拒绝）。
    if pktMs <= OPT.dur_short_max_ms
        cls = 'short';
    elseif pktMs >= OPT.dur_long_min_ms
        cls = 'long';
    else
        cls = '';
    end
end

function users = buildUsersMeta(numUsers, ruSizes, OPT)
% 每用户的简要 meta（RU 子载波数 / MCS / 空时流），便于核对与后续 benchmark。
    users = repmat(struct('user_index',0,'ru_size',0,'mcs',0,'num_space_time_streams',0), 1, numUsers);
    for u = 1:numUsers
        if numel(ruSizes) >= u, sz = ruSizes(u); elseif ~isempty(ruSizes), sz = ruSizes(1); else, sz = 0; end
        users(u) = struct('user_index', u, 'ru_size', double(sz), ...
                          'mcs', OPT.mcs, 'num_space_time_streams', OPT.nsts);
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