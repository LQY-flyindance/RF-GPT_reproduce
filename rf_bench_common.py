"""
rf_bench_common.py
=================
RF-GPT benchmark 的「共享逻辑」，被 build_benchmark.py（造题）和 eval_benchmark.py（评分）共用。
集中放三类东西，确保两边口径一致：
  (A) meta(JSON) -> ground-truth 标签：确定性推导，与 gen_SFT_*.py 完全对齐（论文式 exact GT）。
  (B) 标签规范形 + 候选集 + benchmark 提示词（论文风格：声明这是 RF 谱图、横轴时间纵轴频率、
      要求可机器解析的简短答案，并给候选列表）。
  (C) 模型输出文本 -> 预测标签：鲁棒解析器（解析不出来记为 None，按论文计入错误）。

五个 benchmark 任务（与你 SFT 的任务一一对应）：
  WTR     技术识别            : NR/LTE/WiFi 各一题       -> {5G NR, 4G LTE, WLAN}
  NRIE    5G NR 信息抽取      : num_ues / scs / ssb      -> {1,2,3}/{15,30}/Case A,B,C
  LTEIE   LTE 信息抽取        : num_ues / bandwidth / duplex -> {1,2,3}/{5,10,20}/FDD,TDD
  WIFIIE  WiFi 信息抽取       : num_users / num_packets / packet_duration / ofdma
                              -> {1,2,4}/{1,2,3}/short,long/multi,single
  WBOD    时频重叠(WBOD-Easy) : 全局重叠标签(仅 NR+LTE 且 num_ues>=2)
                              -> {neither, time-only, frequency-only}（本数据集不出现 both）
"""

import os
import re
import json


# =========================================================================== #
#  通用：技术 / 链路                                                            #
# =========================================================================== #
TECH_CANON = {"NR": "5G NR", "LTE": "4G LTE", "WLAN": "WLAN"}      # meta.technology -> 规范名
TECH_CANDIDATES = ["5G NR", "4G LTE", "WLAN"]                       # WTR 三分类候选


def load_meta(dataset_root, wid):
    """读 <dataset_root>/meta/<wid>.json，并把单元素 struct(dict) 的 signals/users 规整成 list。"""
    path = os.path.join(dataset_root, "meta", f"{wid}.json")
    with open(path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    for key in ("signals", "users"):
        v = m.get(key)
        if isinstance(v, dict):
            m[key] = [v]
        elif v is None:
            m[key] = []
    return m


def tech_of(meta):
    return TECH_CANON.get(meta.get("technology"), meta.get("technology", "?"))


# =========================================================================== #
#  (A) meta -> ground-truth 标签（与 gen_SFT_*.py 对齐）                        #
# =========================================================================== #
def _overlap_from_signals(signals):
    """WBOD-Easy 全局重叠标签（论文 Eq.33-34 聚合）；meta 无 overlap_global_label 时的回退。
    时间支撑用 slot 闭区间、频率支撑用 PRB 闭区间（与 MATLAB overlapGlobalLabel 一致）。"""
    n = len(signals)
    if n < 2:
        return "neither"
    has_t = has_f = has_both = False
    for i in range(n):
        for j in range(i + 1, n):
            a, b = signals[i], signals[j]
            t_ov = max(a["slot_start"], b["slot_start"]) < min(a["slot_end"] + 1, b["slot_end"] + 1)
            f_ov = max(a["prb_start"],  b["prb_start"])  < min(a["prb_end"]  + 1, b["prb_end"]  + 1)
            if t_ov and f_ov:
                has_both = True
            elif t_ov:
                has_t = True
            elif f_ov:
                has_f = True
    if has_both or (has_t and has_f):
        return "both"
    if has_t:
        return "time-only"
    if has_f:
        return "frequency-only"
    return "neither"


def overlap_label(meta):
    lab = meta.get("overlap_global_label")
    if lab is None:
        lab = _overlap_from_signals(meta.get("signals", []))
    return lab


def _to_int(x):
    try:
        return int(round(float(x)))
    except (TypeError, ValueError):
        return x


# 每个技术下，benchmark 要评的属性（attribute -> 标签值），都从 meta 确定性取。
def gt_labels(meta):
    """返回该场景所有可评属性的 GT：{(bench_task, attribute): gt_value}。
    gt_value 已规范化：int 用 int；类别用规范字符串。"""
    tech = meta.get("technology")
    out = {}

    # WTR：所有技术都评（链路恒 DL，故只评技术）
    out[("WTR", "technology")] = tech_of(meta)

    if tech == "NR":
        out[("NRIE", "num_ues")] = _to_int(meta.get("num_ues"))
        out[("NRIE", "scs")] = _to_int(meta.get("subcarrier_spacing_khz"))
        ssb = meta.get("ssb", {}) or {}
        out[("NRIE", "ssb_pattern")] = (ssb.get("pattern") if ssb.get("present") else "N/A")
        if _to_int(meta.get("num_ues")) >= 2:
            out[("WBOD", "overlap_global")] = overlap_label(meta)

    elif tech == "LTE":
        out[("LTEIE", "num_ues")] = _to_int(meta.get("num_ues"))
        out[("LTEIE", "bandwidth")] = _to_int(meta.get("channel_bandwidth_mhz"))
        out[("LTEIE", "duplex")] = str(meta.get("duplex_mode", "?")).upper()
        if _to_int(meta.get("num_ues")) >= 2:
            out[("WBOD", "overlap_global")] = overlap_label(meta)

    elif tech == "WLAN":
        nu = _to_int(meta.get("num_users", 1))
        out[("WIFIIE", "num_users")] = nu
        out[("WIFIIE", "num_packets")] = _to_int(meta.get("num_packets", 1))
        out[("WIFIIE", "packet_duration")] = str(meta.get("packet_duration_class", "short")).lower()
        # ofdma：多用户(>=2) => multi；否则 single（与 gen_SFT_wifi 的 ofdma_mode 一致，仅 >=2 出题）
        if nu >= 2:
            is_multi = bool(meta.get("ofdma_multiuser", nu >= 2))
            out[("WIFIIE", "ofdma")] = "multi-user" if is_multi else "single-user"

    return out


# =========================================================================== #
#  (B) benchmark 提示词 + 候选集（论文风格，强约束便于机器解析）                #
# =========================================================================== #
# 候选集（也用于解析时把数字限定到合法取值）
CANDIDATES = {
    ("WTR", "technology"):       ["5G NR", "4G LTE", "WLAN"],
    ("NRIE", "scs"):             [15, 30],
    ("NRIE", "ssb_pattern"):     ["Case A", "Case B", "Case C"],
    ("LTEIE", "bandwidth"):      [5, 10, 20],
    ("LTEIE", "duplex"):         ["FDD", "TDD"],
    ("WIFIIE", "packet_duration"): ["short", "long"],
    ("WIFIIE", "ofdma"):         ["multi-user", "single-user"],
    ("WBOD", "overlap_global"):  ["neither", "time-only", "frequency-only", "both"],
    # 计数类不给候选（开放整数），解析时取首个整数；但仍提供合理范围提示见下方问题文案
}

# 每个 (bench_task, attribute) 的问题文案。{tech} 会被替换为该场景的具体技术名（如 5G NR）。
QUESTIONS = {
    ("WTR", "technology"):
        "Which wireless communication technology produced this signal? "
        "Answer with exactly one of: 5G NR, 4G LTE, WLAN.",
    ("NRIE", "num_ues"):
        "This is a 5G NR spectrogram. How many distinct UE (user) transmissions are present? "
        "Answer with a single integer.",
    ("NRIE", "scs"):
        "This is a 5G NR spectrogram. What is the carrier subcarrier spacing (SCS) in kHz? "
        "Answer with exactly one of: 15, 30.",
    ("NRIE", "ssb_pattern"):
        "This is a 5G NR downlink spectrogram. What is the SSB transmission pattern? "
        "Answer with exactly one of: Case A, Case B, Case C.",
    ("LTEIE", "num_ues"):
        "This is a 4G LTE spectrogram. How many distinct UE (user) transmissions are present? "
        "Answer with a single integer.",
    ("LTEIE", "bandwidth"):
        "This is a 4G LTE spectrogram. What is the channel bandwidth in MHz? "
        "Answer with exactly one of: 5, 10, 20.",
    ("LTEIE", "duplex"):
        "This is a 4G LTE spectrogram. What is the duplex mode? "
        "Answer with exactly one of: FDD, TDD.",
    ("WIFIIE", "num_users"):
        "This is a WLAN (Wi-Fi 802.11ax) spectrogram. How many distinct users (STAs) are present? "
        "Answer with a single integer.",
    ("WIFIIE", "num_packets"):
        "This is a WLAN (Wi-Fi 802.11ax) spectrogram. How many separate packets (PPDU bursts) "
        "appear along the time axis? Answer with a single integer.",
    ("WIFIIE", "packet_duration"):
        "This is a WLAN (Wi-Fi 802.11ax) spectrogram. Is the time duration of each packet short or long? "
        "Answer with exactly one of: short, long.",
    ("WIFIIE", "ofdma"):
        "This is a WLAN (Wi-Fi 802.11ax) spectrogram. Is this a multi-user OFDMA transmission "
        "(the channel split into per-user resource units) or a single-user transmission? "
        "Answer with exactly one of: multi-user OFDMA, single-user.",
    ("WBOD", "overlap_global"):
        "Consider how the signals occupy the time-frequency plane. Do any signals overlap in time "
        "and/or frequency? Answer with exactly one of: neither, time-only, frequency-only, both.",
}


def question_for(bench_task, attribute):
    return QUESTIONS[(bench_task, attribute)]


def candidates_for(bench_task, attribute):
    return CANDIDATES.get((bench_task, attribute))


# =========================================================================== #
#  (C) 模型输出 -> 预测标签（鲁棒解析；解析失败返回 None）                       #
# =========================================================================== #
def _ints_in(text):
    return [int(x) for x in re.findall(r"-?\d+", text)]


def parse_technology(text):
    a = (text or "").lower()
    # 顺序：先 LTE/WLAN（特征词独特），NR 用词边界避免误命中
    if "lte" in a:
        return "4G LTE"
    if ("wlan" in a) or ("wi-fi" in a) or ("wifi" in a) or ("802.11" in a):
        return "WLAN"
    if re.search(r"\b5\s*g\b", a) or re.search(r"\bnr\b", a) or "new radio" in a:
        return "5G NR"
    return None


def parse_int(text, candidates=None):
    """取整数预测。给了 candidates 就只认候选集中出现的数（更鲁棒，如 SCS/带宽）；
    否则取文本中第一个整数（计数类）。"""
    ints = _ints_in(text or "")
    if not ints:
        return None
    if candidates:
        for v in ints:                 # 命中候选即返回（按出现顺序）
            if v in candidates:
                return v
        return None                    # 出现了数字但都不在候选 -> 视为解析失败
    return ints[0]


def parse_ssb_pattern(text):
    a = (text or "").lower()
    m = re.search(r"case\s*([abc])", a)
    if m:
        return "Case " + m.group(1).upper()
    if "n/a" in a or "no ssb" in a or "not present" in a:
        return "N/A"
    return None


def parse_duplex(text):
    a = (text or "").lower()
    has_fdd, has_tdd = ("fdd" in a), ("tdd" in a)
    if has_fdd and not has_tdd:
        return "FDD"
    if has_tdd and not has_fdd:
        return "TDD"
    return None                        # 两者都出现/都没有 -> 歧义，解析失败


def parse_duration(text):
    a = (text or "").lower()
    has_short, has_long = ("short" in a), ("long" in a)
    if has_short and not has_long:
        return "short"
    if has_long and not has_short:
        return "long"
    return None


def parse_ofdma(text):
    """复用 gen_SFT_wifi 的判定思路，输出规范标签 multi-user / single-user。"""
    a = (text or "").lower()
    says_single = "single" in a
    says_ofdma = ("ofdma" in a) or ("multi-user" in a) or ("multiuser" in a) or ("multi user" in a)
    negated = any(p in a for p in [
        "no ofdma", "not ofdma", "not use ofdma", "does not use ofdma", "doesn't use ofdma",
        "without ofdma", "not a multi", "not multi", "isn't ofdma", "is not ofdma",
    ])
    if says_single or negated:
        return "single-user"
    if says_ofdma:
        return "multi-user"
    return None


def parse_overlap(text):
    """输出规范标签 neither/time-only/frequency-only/both。先认强约束的连字符标签，再退化到关键词。"""
    a = (text or "").lower()
    # 1) 直接命中候选标签
    if "frequency-only" in a:
        return "frequency-only"
    if "time-only" in a:
        return "time-only"
    if re.search(r"\bneither\b", a):
        return "neither"
    if re.search(r"\bboth\b", a):
        return "both"
    # 2) 关键词逻辑
    no_overlap = ("do not overlap" in a) or ("don't overlap" in a) or ("no overlap" in a) \
        or ("not overlap" in a) or ("non-overlap" in a)
    if no_overlap:
        return "neither"
    t_over = ("overlap in time" in a) or ("time overlap" in a) or ("overlap in the time" in a)
    f_over = ("overlap in frequency" in a) or ("frequency overlap" in a) or ("overlap in the frequency" in a)
    if t_over and f_over:
        return "both"
    if t_over:
        return "time-only"
    if f_over:
        return "frequency-only"
    return None


# attribute -> 解析器分发
def parse_prediction(bench_task, attribute, text):
    key = (bench_task, attribute)
    if attribute == "technology":
        return parse_technology(text)
    if attribute == "ssb_pattern":
        return parse_ssb_pattern(text)
    if attribute == "duplex":
        return parse_duplex(text)
    if attribute == "packet_duration":
        return parse_duration(text)
    if attribute == "ofdma":
        return parse_ofdma(text)
    if attribute == "overlap_global":
        return parse_overlap(text)
    # 计数 / SCS / 带宽 等整数类
    cands = CANDIDATES.get(key)
    cand_ints = [c for c in cands if isinstance(c, int)] if cands else None
    return parse_int(text, candidates=cand_ints)


# =========================================================================== #
#  评分：预测 vs GT 是否 exact-match                                            #
# =========================================================================== #
def is_correct(pred, gt):
    """exact-match：None(解析失败) 一律算错；int 与 int 比，字符串忽略大小写比。"""
    if pred is None:
        return False
    if isinstance(gt, int):
        try:
            return int(pred) == int(gt)
        except (TypeError, ValueError):
            return False
    return str(pred).strip().lower() == str(gt).strip().lower()
