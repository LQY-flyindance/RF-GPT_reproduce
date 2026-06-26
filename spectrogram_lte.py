"""
spectrogram_lte.py
=================
把 LTE 的 IQ 波形转成时频谱图（spectrogram）。STFT 设置严格对齐 RF-GPT 论文，
并与 spectrogram.py（NR 版）逐行一致 —— STFT 是「与制式无关」的前端，LTE / NR 共用同一套：
    Blackman 窗 / FFT=512 / 窗长=512 / hop=512（帧间零重叠）/ 频率轴 fftshift /
    幅度转 dB / 裁固定动态范围 / resize 到 512x512。

★★★ 本版本相对原版的唯一功能改动（解决“不同带宽在谱图里占比一样”的问题）★★★
  根因：LTE 每种带宽用各自的奈奎斯特采样率（NDLRB 25/50/100 -> fs=7.68/15.36/30.72 MHz），
        而占用带宽=NDLRB*180kHz=4.5/9/18 MHz，两者等比例缩放，于是占用比例恒为 ~58.6%，
        谱图里看不出带宽差异。
  解决：画谱图“之前”，把每条 IQ 统一【重采样到同一个参考采样率】（默认取数据集里最大的 fs，
        即 20MHz 的 30.72 MHz）。这样频率轴恒为 ±ref_fs/2，5/10/20 MHz 分别只占
        14.6% / 29.3% / 58.6%，高度立刻拉开；时间轴尺度也一并统一。
  改动点全部集中在：① 新增 _resample_to_len()  ② process_folder() 里加一次“预扫最大 fs + 逐条重采样”。
  其余（IQ 读取、手写 STFT、出图、viz）与原版完全相同；MATLAB 端无需改动、数据无需重生成。

它做三件事：
    1) compute_spectrogram_db : 手写 STFT -> 功率谱 dB
    2) db_to_image            : dB -> 裁剪/归一化/resize -> 模型输入图（灰度或 viridis 伪彩）
    3) visualize_for_check    : 带坐标轴(ms / MHz)的人工核对图，下方打印 LTE summary

用法（在 __main__ 的 CONFIG 区改参数，然后点 VSCode 的 ▶ Run）：
    python spectrogram_lte.py

目录约定（与 generate_lte_dataset.m 一致）：
    dataset_lte/
        iq/   lte_000000.bin ...   <- MATLAB 写出的交错 float32 (I,Q,I,Q,...)
        meta/ lte_000000.json ...  <- 每个样本的元数据
        spec/ lte_000000.png ...   <- 本脚本写出的“模型输入”谱图（干净，无坐标轴）
        viz/  lte_000000.png ...   <- 本脚本写出的“人工核对”图（带坐标轴+caption），可选
"""

import os
import json
import numpy as np
from PIL import Image


# --------------------------------------------------------------------------- #
# 1. IQ 读取                                                                   #
# --------------------------------------------------------------------------- #
def load_iq_bin(path, dtype=np.float32):
    """读取 MATLAB 写出的交错 float32 二进制：[I0, Q0, I1, Q1, ...] -> complex 向量。"""
    raw = np.fromfile(path, dtype=dtype)
    if raw.size % 2 != 0:
        raise ValueError(f"{path}: IQ 长度为奇数，期望交错的 I/Q。")
    iq = raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)
    return iq


# --------------------------------------------------------------------------- #
# 1.5 ★新增★ 重采样到统一采样率（这是本次唯一的功能改动）                      #
# --------------------------------------------------------------------------- #
def _resample_to_len(x, num_out):
    """把复基带信号重采样到 num_out 个点（FFT 频域零填充/截断法，numpy 实现，无需 scipy）。

    做法：对“以 DC 为中心”的频谱做对称的零填充(上采样)或截断(下采样)，保持信号占用的物理带宽
    （单位 Hz）不变，只改变“每点代表多少 Hz”。因此一个占用 X MHz 的 LTE 信号在更高参考采样率下
    会占据更小的频率比例 —— 正是我们想要的“带宽可分”。

    注：本管线里参考采样率取数据集最大 fs，故恒为“上采样(num_out>=n)”；下采样分支仅作通用兜底。
    """
    x = np.asarray(x, dtype=complex).ravel()
    n = x.size
    if n == 0 or num_out == n:
        return x
    X = np.fft.fftshift(np.fft.fft(x))     # 居中：中心=DC，两端=±fs/2
    if num_out > n:                        # 上采样：两端补零（高频处加零，不引入混叠）
        total = num_out - n
        l = total // 2
        r = total - l
        Y = np.concatenate([np.zeros(l, dtype=complex), X, np.zeros(r, dtype=complex)])
    else:                                  # 下采样：两端截断，保留中心（通用兜底）
        total = n - num_out
        l = total // 2
        Y = X[l:l + num_out]
    y = np.fft.ifft(np.fft.ifftshift(Y)) * (num_out / n)   # 幅度归一（显示前还会按峰值归一）
    return y


def _detect_ref_fs(meta_dir, metas, override=None):
    """参考采样率：override 优先；否则取数据集中所有样本 sample_rate_hz 的最大值。"""
    if override is not None and override > 0:
        return float(override)
    ref = 0.0
    for fname in metas:
        try:
            with open(os.path.join(meta_dir, fname), "r", encoding="utf-8") as fh:
                fs = float(json.load(fh).get("sample_rate_hz", -1))
            if np.isfinite(fs) and fs > ref:
                ref = fs
        except Exception:  # noqa
            pass
    return ref if ref > 0 else None


# --------------------------------------------------------------------------- #
# 2. 核心：手写 STFT -> 功率谱 dB（与 NR 版完全相同）                          #
# --------------------------------------------------------------------------- #
def compute_spectrogram_db(
    iq,
    fft_size=512,
    win_len=512,
    hop=512,
    window="blackman",
    eps=1e-12,
    freq_up=True,
):
    """
    手写 STFT（非重叠帧），返回 dB 功率谱，形状 [freq, time]。

    为什么手写而不用 scipy.signal.stft：
      论文要求 hop=win_len（零重叠）且“no centering”。scipy 默认有重叠且会做边界
      padding，语义不同。手写能保证逐帧与论文一致，复现时也更好解释。

    freq_up=True 时把正频率放到图像顶部（仅影响人眼观感，对模型无所谓，但要全程一致）。
    """
    iq = np.asarray(iq).ravel()
    if len(iq) < win_len:
        raise ValueError(f"信号长度 {len(iq)} < 窗长 {win_len}。")

    if window == "blackman":
        w = np.blackman(win_len)
    elif window == "hann":
        w = np.hanning(win_len)
    elif window == "hamming":
        w = np.hamming(win_len)
    elif window in (None, "rect", "boxcar"):
        w = np.ones(win_len)
    else:
        raise ValueError(f"未知窗类型: {window}")

    n_frames = (len(iq) - win_len) // hop + 1
    S = np.empty((fft_size, n_frames), dtype=np.complex128)
    for i in range(n_frames):
        seg = iq[i * hop: i * hop + win_len]
        spec = np.fft.fft(seg * w, fft_size)
        S[:, i] = np.fft.fftshift(spec)  # DC 居中：bin0=-fs/2 ... binN-1=+fs/2

    power = np.abs(S) ** 2
    A_db = 10.0 * np.log10(power + eps)
    if freq_up:
        A_db = np.flipud(A_db)  # 让 +fs/2 落在第 0 行（顶部）
    return A_db


# --------------------------------------------------------------------------- #
# 3. dB -> 图像（与 NR 版完全相同）                                           #
# --------------------------------------------------------------------------- #
def db_to_image(A_db, clip_db_range=80.0, out_size=512, colormap="viridis"):
    """
    dB 谱 -> 裁固定动态范围 -> 归一化 [0,1] -> resize -> uint8 图。
    colormap=None 返回 HxW 灰度；否则返回 HxWx3 伪彩（如 'viridis'）。
    先 resize 归一化后的浮点图，再上色，避免在颜色空间里插值产生伪影。
    """
    vmax = float(np.max(A_db))
    vmin = vmax - float(clip_db_range)
    A = np.clip(A_db, vmin, vmax)
    norm = (A - vmin) / (vmax - vmin + 1e-12)

    pil = Image.fromarray(norm.astype(np.float32), mode="F")
    pil = pil.resize((out_size, out_size), resample=Image.BILINEAR)
    norm_r = np.asarray(pil, dtype=np.float32)
    norm_r = np.clip(norm_r, 0.0, 1.0)

    if colormap is None:
        return (norm_r * 255.0 + 0.5).astype(np.uint8)
    import matplotlib
    cmap = matplotlib.colormaps[colormap]
    rgb = cmap(norm_r)[:, :, :3]
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def iq_to_spectrogram_image(
    iq,
    fft_size=512,
    win_len=512,
    hop=512,
    window="blackman",
    freq_up=True,
    clip_db_range=80.0,
    out_size=512,
    colormap="viridis",
):
    """一步到位：IQ -> 模型输入图（uint8）。"""
    A_db = compute_spectrogram_db(
        iq, fft_size=fft_size, win_len=win_len, hop=hop,
        window=window, freq_up=freq_up,
    )
    return db_to_image(A_db, clip_db_range=clip_db_range, out_size=out_size, colormap=colormap)


def save_image(arr, path):
    """保存 uint8 数组为 PNG（灰度或 RGB 都行）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(arr).save(path)


# --------------------------------------------------------------------------- #
# 4. 人工核对图（带坐标轴 + caption）—— 仅 summary 行换成 LTE 字段             #
# --------------------------------------------------------------------------- #
def visualize_for_check(
    iq,
    fs,
    meta=None,
    caption=None,
    save_path=None,
    fft_size=512,
    win_len=512,
    hop=512,
    window="blackman",
    clip_db_range=80.0,
):
    """
    给“人看”的核对图：x=时间(ms)、y=频率(MHz)，下方写一句 summary，
    用来肉眼确认“图里看到的”和“元数据写的”对得上。这不是模型输入。
    注意：这里传入的 fs 应是“重采样后的参考采样率”，使纵轴范围对所有带宽一致。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A_db = compute_spectrogram_db(
        iq, fft_size=fft_size, win_len=win_len, hop=hop, window=window, freq_up=True
    )
    vmax = float(np.max(A_db))
    vmin = vmax - float(clip_db_range)

    n_frames = A_db.shape[1]
    if fs is None or fs <= 0:
        # 取不到采样率时退化为“帧/bin”坐标
        extent = [0, n_frames, -0.5, 0.5]
        xlabel, ylabel = "Time (frame)", "Norm. freq"
    else:
        t_max_ms = n_frames * hop / fs * 1e3
        f_half_mhz = (fs / 2) / 1e6
        extent = [0, t_max_ms, -f_half_mhz, f_half_mhz]
        xlabel, ylabel = "Time (ms)", "Frequency (MHz)"

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(A_db, aspect="auto", origin="upper", extent=extent, cmap="viridis",
                   vmin=vmin, vmax=vmax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    title = meta.get("waveform_id", "spectrogram") if isinstance(meta, dict) else "spectrogram"
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Power (dB)")

    if caption:
        fig.text(0.5, -0.02, caption, ha="center", va="top", wrap=True, fontsize=8)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


# --------------------------------------------------------------------------- #
# 5. 批处理整个数据集目录                                                      #
# --------------------------------------------------------------------------- #
def process_folder(
    data_dir,
    colormap="viridis",
    out_size=512,
    clip_db_range=80.0,
    make_viz=False,
    limit=None,
    ref_sample_rate_hz=None,   # ★新增★ 统一参考采样率；None=自动取数据集最大 fs
):
    iq_dir = os.path.join(data_dir, "iq")
    meta_dir = os.path.join(data_dir, "meta")
    spec_dir = os.path.join(data_dir, "spec")
    viz_dir = os.path.join(data_dir, "viz")
    os.makedirs(spec_dir, exist_ok=True)
    if make_viz:
        os.makedirs(viz_dir, exist_ok=True)

    metas = sorted(f for f in os.listdir(meta_dir) if f.endswith(".json"))
    if limit:
        metas = metas[:limit]

    # ★新增★ 先确定统一参考采样率（默认=数据集里最大的 fs，使所有带宽共享同一频率轴）
    ref_fs = _detect_ref_fs(meta_dir, metas, override=ref_sample_rate_hz)
    if ref_fs:
        print(f"[ref_fs] 统一重采样目标 = {ref_fs/1e6:.4f} MHz（频率轴恒为 ±{ref_fs/2e6:.4f} MHz）")
    else:
        print("[ref_fs] 警告：未能确定参考采样率，将按各自原始 fs 出图（带宽可能仍不可分）。")

    n_ok, n_fail = 0, 0
    for fname in metas:
        wid = os.path.splitext(fname)[0]
        try:
            with open(os.path.join(meta_dir, fname), "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            iq_path = os.path.join(data_dir, meta.get("iq_path", f"iq/{wid}.bin"))
            iq = load_iq_bin(iq_path)
            fs = float(meta.get("sample_rate_hz", -1))

            # ★新增★ 统一重采样到 ref_fs（带宽因此在谱图里按真实比例呈现）
            fs_used = fs
            if ref_fs and np.isfinite(fs) and fs > 0 and abs(fs - ref_fs) > 1.0:
                num_out = int(round(len(iq) * ref_fs / fs))
                iq = _resample_to_len(iq, num_out)
                fs_used = ref_fs

            img = iq_to_spectrogram_image(
                iq, out_size=out_size, clip_db_range=clip_db_range, colormap=colormap
            )
            save_image(img, os.path.join(spec_dir, f"{wid}.png"))

            if make_viz:
                # 简易 summary（不依赖 captioner，便于独立核对）—— 这里打印 LTE 关键字段
                crs = meta.get("crs", {}) if isinstance(meta.get("crs"), dict) else {}
                cap = (f"{meta.get('technology')}-{meta.get('link_direction')}-"
                       f"{meta.get('duplex_mode', '?')}  "
                       f"UEs={meta.get('num_ues')}  "
                       f"SCS={meta.get('subcarrier_spacing_khz')}kHz  "
                       f"BW={meta.get('channel_bandwidth_mhz')}MHz  "
                       f"CP={meta.get('cyclic_prefix', '?')}  "
                       f"CRSports={crs.get('num_ports', '?')}")
                # ★改动★ viz 用 fs_used（重采样后的参考采样率），纵轴范围对所有带宽一致
                visualize_for_check(
                    iq, fs_used, meta=meta, caption=cap,
                    save_path=os.path.join(viz_dir, f"{wid}.png"),
                    clip_db_range=clip_db_range,
                )
            n_ok += 1
            if n_ok % 50 == 0:
                print(f"  ...{n_ok} done")
        except Exception as e:  # noqa
            n_fail += 1
            print(f"[FAIL] {wid}: {e}")
    print(f"Done. ok={n_ok}, fail={n_fail}, out={spec_dir}")


if __name__ == "__main__":
    # ============ 配置：在这里改路径/参数，然后直接点 VSCode 的 ▶ Run ============
    DATA_DIR = "dataset_lte"  # 数据集根目录（含 iq/ 和 meta/）；点 Run 时按当前工作目录解析，
                              # 若 cwd 不是仓库根，改成绝对路径，如 r"D:\proj\dataset_lte"
    COLORMAP = "viridis"      # "viridis" 伪彩；设 None 输出灰度
    OUT_SIZE = 512            # 输出谱图边长（模型输入图）
    CLIP_DB  = 80.0           # 固定动态范围(dB)，从峰值往下裁
    MAKE_VIZ = True           # True 同时生成带坐标轴的人工核对图（viz/）
    LIMIT    = None           # 只处理前 N 个（调试用）；None=全部
    # ★新增★ 统一参考采样率：None=自动取数据集最大 fs（推荐）；也可手动锁定，例如 30.72e6（LTE 20MHz）
    REF_SAMPLE_RATE_HZ = None
    # ======================================================================

    cmap = None if (COLORMAP is None or str(COLORMAP).lower() == "none") else COLORMAP
    process_folder(
        DATA_DIR, colormap=cmap, out_size=OUT_SIZE,
        clip_db_range=CLIP_DB, make_viz=MAKE_VIZ, limit=LIMIT,
        ref_sample_rate_hz=REF_SAMPLE_RATE_HZ,
    )