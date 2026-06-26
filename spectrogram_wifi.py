"""
spectrogram.py  (WiFi / WLAN 版)
=================
把 IQ 波形转成时频谱图（spectrogram），严格对齐 RF-GPT 论文的 STFT 设置：
    Blackman 窗 / FFT=512 / 窗长=512 / hop=512（帧间零重叠）/ 频率轴 fftshift /
    幅度转 dB / 裁固定动态范围 / resize 到 512x512。

与 NR 版完全相同的 STFT/出图逻辑（论文对所有技术用同一套谱图管线），只改了：
    - 默认数据目录 DATA_DIR = "dataset_wifi"
    - 人工核对图(viz)的 caption 字段换成 WLAN 元数据（用户数 / 包数 / 包时长 / 是否OFDMA）

它做三件事：
    1) compute_spectrogram_db : 手写 STFT -> 功率谱 dB
    2) db_to_image            : dB -> 裁剪/归一化/resize -> 模型输入图（灰度或 viridis 伪彩）
    3) visualize_for_check    : 带坐标轴(ms / MHz)的人工核对图，下方打印 summary caption

命令行/IDE 用法（处理整个数据集目录）：
    python spectrogram.py        # 处理 DATA_DIR 下全部样本，输出 spec/（和可选 viz/）

目录约定（与 generate_wifi_dataset.m 一致）：
    dataset_wifi/
        iq/   wifi_000000.bin ...   <- MATLAB 写出的交错 float32 (I,Q,I,Q,...)
        meta/ wifi_000000.json ...  <- 每个样本的元数据
        spec/ wifi_000000.png ...   <- 本脚本写出的“模型输入”谱图（干净，无坐标轴）
        viz/  wifi_000000.png ...   <- 本脚本写出的“人工核对”图（带坐标轴+caption），可选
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
# 2. 核心：手写 STFT -> 功率谱 dB                                              #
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
      padding，语义不同。手写能保证逐帧与论文一致。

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
# 3. dB -> 图像                                                                #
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
# 4. 人工核对图（带坐标轴 + caption）                                          #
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


def _wifi_caption(meta):
    """从 WLAN 元数据拼一句简易 summary（独立核对用，不依赖 captioner）。"""
    ofdma = "OFDMA(multi-user)" if meta.get("ofdma_multiuser") else "single-user"
    return (f"{meta.get('technology')}-{meta.get('standard')}-{meta.get('link_direction')}  "
            f"users={meta.get('num_users')}  packets={meta.get('num_packets')}  "
            f"dur={meta.get('packet_duration_class')}  {ofdma}  "
            f"BW={meta.get('channel_bandwidth_mhz')}MHz  MCS={meta.get('mcs')}")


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

    n_ok, n_fail = 0, 0
    for fname in metas:
        wid = os.path.splitext(fname)[0]
        try:
            with open(os.path.join(meta_dir, fname), "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            iq_path = os.path.join(data_dir, meta.get("iq_path", f"iq/{wid}.bin"))
            iq = load_iq_bin(iq_path)
            fs = float(meta.get("sample_rate_hz", -1))

            img = iq_to_spectrogram_image(
                iq, out_size=out_size, clip_db_range=clip_db_range, colormap=colormap
            )
            save_image(img, os.path.join(spec_dir, f"{wid}.png"))

            if make_viz:
                visualize_for_check(
                    iq, fs, meta=meta, caption=_wifi_caption(meta),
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
    # ============ 配置：在这里改路径/参数，然后直接点 IDE 的 ▶ Run ============
    DATA_DIR = "dataset_wifi"  # 数据集根目录（含 iq/ 和 meta/）；按当前工作目录解析，
                               # 若 cwd 不是仓库根，改成绝对路径，如 r"D:\proj\dataset_wifi"
    COLORMAP = "viridis"       # "viridis" 伪彩；设 None 输出灰度
    OUT_SIZE = 512             # 输出谱图边长（模型输入图）
    CLIP_DB  = 80.0            # 固定动态范围(dB)，从峰值往下裁
    MAKE_VIZ = True            # True 同时生成带坐标轴的人工核对图（viz/）
    LIMIT    = None            # 只处理前 N 个（调试用）；None=全部
    # ======================================================================

    cmap = None if (COLORMAP is None or str(COLORMAP).lower() == "none") else COLORMAP
    process_folder(
        DATA_DIR, colormap=cmap, out_size=OUT_SIZE,
        clip_db_range=CLIP_DB, make_viz=MAKE_VIZ, limit=LIMIT,
    )
