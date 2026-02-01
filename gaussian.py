"""
Banner PNG 이미지에서
- 투명/흰 배경 제거
- 색 양자화
- CIELAB 변환 (L*, a*, b*)
- PCCS 톤: (L*, C*) 좌표에서 prototype(중심+퍼짐) 기반 distance scoring
- low/high-C gate로 grayish 계열 침범 방지
- 이미지 단위 tone aggregation (raw / maxnorm / softmax)

Requirements:
  pip install pillow numpy scikit-image
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from skimage import color as skcolor

# ============================================================
# 1) Tone prototypes (center + spread) + optional gates
# ============================================================


@dataclass(frozen=True)
class ToneProto:
    name: str
    muL: float
    muC: float
    sigmaL: float
    sigmaC: float
    gate: Optional[str] = None  # "lowC" | "highC" | None
    gate_C0: float = 0.0
    gate_k: float = 1.0


# Seed prototypes (starting point; tune later)
PCCS_TONES: List[ToneProto] = [
    # High L, low-mid C
    ToneProto("pale", 88, 18, 6, 10, gate=None),
    ToneProto("light", 78, 32, 6, 12, gate=None),
    # Very low C family: use lowC gate so they don't intrude when C is moderate/high
    ToneProto("light_grayish", 78, 6, 7, 6, gate="lowC", gate_C0=12, gate_k=2.5),
    # Mid-high L
    ToneProto("soft", 62, 22, 8, 12, gate=None),
    ToneProto("soft_grayish", 62, 6, 8, 6, gate="lowC", gate_C0=12, gate_k=2.5),
    # High C family: optionally add highC gate (helps if grayish keeps bleeding upward)
    ToneProto("bright", 78, 58, 6, 12, gate="highC", gate_C0=35, gate_k=3.0),
    ToneProto("vivid", 58, 78, 8, 14, gate="highC", gate_C0=45, gate_k=3.0),
    ToneProto("strong", 52, 58, 7, 12, gate="highC", gate_C0=35, gate_k=3.0),
    # Lower L
    ToneProto("deep", 36, 55, 8, 12, gate=None),
    ToneProto("dull", 52, 28, 7, 14, gate=None),
    # Low C general / dark low C
    ToneProto("grayish", 48, 6, 10, 6, gate="lowC", gate_C0=12, gate_k=2.5),
    ToneProto("dark_grayish", 28, 6, 8, 6, gate="lowC", gate_C0=12, gate_k=2.5),
    ToneProto("dark", 26, 25, 8, 14, gate=None),
]


# ============================================================
# 2) Color space utils
# ============================================================


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    rgb: (N,3) uint8
    return: (N,3) Lab (L*:0~100)
    """
    rgb = rgb.astype(np.float32) / 255.0
    lab = skcolor.rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)
    return lab


def lab_to_LC(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]
    C = np.sqrt(a * a + b * b)
    return L, C


# ============================================================
# 3) Tone scoring (prototype distance + gates)
# ============================================================


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def tone_score(L: float, C: float, t: ToneProto) -> float:
    """
    Elliptical distance in (L, C) with (sigmaL, sigmaC)
    Base score: exp(-0.5 * d^2)
    Optional gate multiplies the base score:
      - lowC gate: prefers smaller C
      - highC gate: prefers larger C
    """
    # Avoid divide-by-zero (defensive)
    sL = max(t.sigmaL, 1e-6)
    sC = max(t.sigmaC, 1e-6)

    d2 = ((L - t.muL) / sL) ** 2 + ((C - t.muC) / sC) ** 2
    base = math.exp(-0.5 * d2)

    if t.gate == "lowC":
        # ~1 when C << C0, ~0 when C >> C0
        g = sigmoid((t.gate_C0 - C) / max(t.gate_k, 1e-6))
        return base * g

    if t.gate == "highC":
        # ~0 when C << C0, ~1 when C >> C0
        g = sigmoid((C - t.gate_C0) / max(t.gate_k, 1e-6))
        return base * g

    return base


def evaluate_tones(
    L: float, C: float, tones: List[ToneProto] = PCCS_TONES, min_score: float = 1e-3
) -> Dict[str, float]:
    """
    One color may contribute to multiple tones.
    Returns tone -> score (unnormalized), filtered by min_score.
    """
    out: Dict[str, float] = {}
    for t in tones:
        s = tone_score(L, C, t)
        if s >= min_score:
            out[t.name] = s
    return out


# ============================================================
# 4) Background removal
# ============================================================


def alpha_mask(img: Image.Image) -> np.ndarray:
    arr = np.array(img)
    # keep pixels with alpha > 0
    return arr[:, :, 3] > 0


def remove_white_lab(
    img: Image.Image, mask: np.ndarray, L_th: float = 92, C_th: float = 10
) -> np.ndarray:
    """
    Remove near-white background based on Lab thresholds.
    - L_th: brightness threshold
    - C_th: chroma threshold (white tends to low chroma)
    """
    arr = np.array(img)[:, :, :3]
    lab = skcolor.rgb2lab(arr / 255.0)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    C = np.sqrt(a * a + b * b)

    white = (L > L_th) & (C < C_th)
    return mask & (~white)


# ============================================================
# 5) Color quantization + representative colors
# ============================================================


def quantize_colors(
    img: Image.Image, mask: np.ndarray, n_colors: int = 24, min_ratio: float = 0.02
):
    """
    1) Convert to RGB
    2) Quantize to <= n_colors using PIL's palette quantization (Median Cut here)
    3) For masked pixels, count which palette index appears how often
    4) Convert palette index -> actual RGB
    5) Filter colors below min_ratio

    Returns: list of dicts [{rgb:(r,g,b), ratio:float}, ...]
    """
    rgb = img.convert("RGB")

    # Create a palettized image (each pixel becomes an index into a palette)
    q = rgb.quantize(colors=n_colors, method=Image.MEDIANCUT)
    q_arr = np.array(q)  # each pixel is palette index [0..n_colors-1]

    # Extract palette (flat list -> (n_colors, 3))
    palette = np.array(q.getpalette()[: n_colors * 3]).reshape(-1, 3)

    # Count only valid (non-background) pixels
    valid_idx = q_arr[mask]
    counts = Counter(valid_idx)

    total = sum(counts.values())
    if total == 0:
        return []

    result = []
    for idx, cnt in counts.items():
        ratio = cnt / total
        if ratio >= min_ratio:
            color = palette[idx]
            result.append(
                {"rgb": tuple(int(x) for x in color.tolist()), "ratio": float(ratio)}
            )

    # sort by ratio desc
    result.sort(key=lambda d: d["ratio"], reverse=True)
    return result


# ============================================================
# 6) Image-level tone aggregation
# ============================================================


def softmax_scores(
    scores: Dict[str, float], temperature: float = 0.15
) -> Dict[str, float]:
    """
    Turn arbitrary positive scores into a probability-like distribution.
    temperature 낮을수록 1등 쏠림, 높을수록 고르게.
    """
    if not scores:
        return {}

    temp = max(temperature, 1e-6)
    items = list(scores.items())
    vals = np.array([v / temp for _, v in items], dtype=np.float64)

    m = float(vals.max())
    exps = np.exp(vals - m)
    s = float(exps.sum())
    probs = exps / max(s, 1e-12)

    return {k: float(p) for (k, _), p in zip(items, probs)}


def aggregate_image_confidence(
    colors: List[dict], mode: str = "maxnorm", softmax_temp: float = 0.15
) -> Dict[str, float]:
    """
    colors: [{rgb, ratio, L, C, tones{tone:score}}]

    mode:
      - "raw":      tone_scores[tone] = Σ (ratio * score)
      - "maxnorm":  raw scores then divide by max (0~1 scale, top tone becomes 1)
      - "softmax":  raw scores then softmax into probabilities

    Returns: sorted tone->value desc
    """
    tone_scores: Dict[str, float] = {}

    for c in colors:
        r = float(c["ratio"])
        tones = c.get("tones", {})
        for tone, s in tones.items():
            tone_scores[tone] = tone_scores.get(tone, 0.0) + r * float(s)

    if not tone_scores:
        return {}

    if mode == "raw":
        out = tone_scores
    elif mode == "softmax":
        out = softmax_scores(tone_scores, temperature=softmax_temp)
    else:
        # default: maxnorm
        max_v = max(tone_scores.values())
        out = {k: (v / max_v if max_v > 0 else 0.0) for k, v in tone_scores.items()}

    return dict(sorted(out.items(), key=lambda x: x[1], reverse=True))


# ============================================================
# 7) Full pipeline
# ============================================================


def extract_pccs_tone(
    image_path: str,
    *,
    n_colors: int = 24,
    min_ratio: float = 0.02,
    agg_mode: str = "maxnorm",
    softmax_temp: float = 0.15,
):
    img = Image.open(image_path).convert("RGBA")

    mask = alpha_mask(img)
    mask = remove_white_lab(img, mask)

    colors = quantize_colors(img, mask, n_colors=n_colors, min_ratio=min_ratio)

    if not colors:
        return {"colors": [], "image_tone_confidence": {}}

    # Lab conversion for representative colors
    rgbs = np.array([c["rgb"] for c in colors], dtype=np.uint8)
    lab = rgb_to_lab(rgbs)
    Ls, Cs = lab_to_LC(lab)

    for i, c in enumerate(colors):
        c["L"] = float(Ls[i])
        c["C"] = float(Cs[i])
        c["tones"] = evaluate_tones(c["L"], c["C"])

    image_tone_confidence = aggregate_image_confidence(
        colors, mode=agg_mode, softmax_temp=softmax_temp
    )

    return {"colors": colors, "image_tone_confidence": image_tone_confidence}


# ============================================================
# 8) CLI run
# ============================================================

if __name__ == "__main__":
    images_dir = Path("./images/banner")

    # aggregation mode: "maxnorm" | "raw" | "softmax"
    AGG_MODE = "maxnorm"
    SOFTMAX_TEMP = 0.15

    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue

        result = extract_pccs_tone(
            str(image_path),
            n_colors=24,
            min_ratio=0.02,
            agg_mode=AGG_MODE,
            softmax_temp=SOFTMAX_TEMP,
        )

        print(f"\n=== {image_path.name} ===")
        print("\n이미지 톤 confidence:")
        for tone, conf in result["image_tone_confidence"].items():
            print(f"{tone:12s}: {conf:.3f}")
