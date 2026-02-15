"""
Banner PNG 이미지에서
- 투명/흰 배경 제거
- 색 양자화
- CIELAB 변환
- PCCS 톤(영역 기반, 겹침 허용)
- tone confidence 계산
- 이미지 단위 tone confidence aggregation

Requirements:
  pip install pillow numpy scikit-image
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from skimage import color as skcolor

# ============================================================
# 1. PCCS tone regions
# ============================================================


@dataclass(frozen=True)
class ToneRegion:
    name: str
    L_range: Tuple[float, float]
    C_range: Tuple[float, float]


PCCS_TONE_REGIONS_10: List[ToneRegion] = [
    ToneRegion("pale", (80, 95), (0, 20)),
    ToneRegion("light", (70, 85), (20, 40)),
    ToneRegion("soft", (55, 70), (10, 30)),
    ToneRegion("bright", (70, 85), (45, 70)),
    ToneRegion("vivid", (50, 65), (65, 90)),
    ToneRegion("strong", (45, 60), (50, 70)),
    ToneRegion("deep", (30, 45), (45, 65)),
    ToneRegion("dull", (45, 60), (20, 40)),
    ToneRegion("grayish", (55, 70), (0, 15)),
    ToneRegion("dark", (15, 35), (0, 30)),
]

PCCS_TONE_REGIONS_13: List[ToneRegion] = [
    ToneRegion("pale", (85, 100), (12, 30)),
    ToneRegion("light", (75, 90), (25, 45)),
    ToneRegion("light_grayish", (75, 90), (0, 12)),
    ToneRegion("soft", (55, 75), (15, 35)),
    ToneRegion("soft_grayish", (55, 75), (0, 15)),
    ToneRegion("bright", (70, 85), (45, 70)),
    ToneRegion("vivid", (50, 70), (70, 100)),
    ToneRegion("strong", (45, 60), (45, 70)),
    ToneRegion("deep", (20, 45), (45, 70)),
    ToneRegion("dull", (45, 60), (15, 45)),
    ToneRegion("grayish", (55, 75), (0, 12)),
    ToneRegion("dark_grayish", (20, 45), (0, 12)),
    ToneRegion("dark", (20, 40), (15, 45)),
]

PCCS_TONE_REGIONS_12: List[ToneRegion] = [
    # High L, low C
    ToneRegion("pale", (80, 95), (0, 20)),
    # High L, mid C
    ToneRegion("light", (70, 85), (20, 40)),
    # High L, very low C  (missing in your 10-tone set)
    ToneRegion("light_grayish", (70, 85), (0, 15)),
    # Mid-high L, low-mid C
    ToneRegion("soft", (55, 70), (10, 30)),
    # Mid-high L, very low C (missing in your 10-tone set)
    ToneRegion("soft_grayish", (55, 70), (0, 15)),
    # High L, high C
    ToneRegion("bright", (70, 85), (45, 70)),
    # Mid L, very high C
    ToneRegion("vivid", (50, 65), (65, 90)),
    # Mid L, high C
    ToneRegion("strong", (45, 60), (50, 70)),
    # Low-mid L, high-ish C
    ToneRegion("deep", (30, 45), (45, 65)),
    # Mid L, mid C
    ToneRegion("dull", (45, 60), (20, 40)),
    # Mid L, very low C  (moved down to avoid stealing soft/light grayish)
    ToneRegion("grayish", (40, 55), (0, 15)),
    # Low L, low C
    ToneRegion("dark", (15, 35), (0, 30)),
]

PCCS_TONE_REGIONS = PCCS_TONE_REGIONS_12


# ============================================================
# 2. Color space utils
# ============================================================


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    rgb: (N,3) uint8
    return: (N,3) Lab (L*:0~100)
    """
    rgb = rgb.astype(np.float32) / 255.0
    lab = skcolor.rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)
    return lab


def lab_to_LC(lab: np.ndarray):
    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]
    C = np.sqrt(a * a + b * b)
    return L, C


# ============================================================
# 3. Tone confidence (영역 기반)
# ============================================================


def tone_confidence_for_region(L: float, C: float, region: ToneRegion) -> float:
    Lmin, Lmax = region.L_range
    Cmin, Cmax = region.C_range

    Lc = (Lmin + Lmax) / 2
    Cc = (Cmin + Cmax) / 2

    rL = (Lmax - Lmin) / 2
    rC = (Cmax - Cmin) / 2

    # normalized ellipse distance (box 근사)
    d = ((L - Lc) / rL) ** 2 + ((C - Cc) / rC) ** 2

    if d <= 1.0:
        return max(0.0, 1.0 - d)
    return 0.0


def evaluate_tones(L: float, C: float):
    """
    하나의 색이 여러 tone에 기여 가능
    """
    results = {}
    for region in PCCS_TONE_REGIONS:
        conf = tone_confidence_for_region(L, C, region)
        if conf > 0:
            results[region.name] = conf
    return results


# ============================================================
# 4. 배경 제거
# ============================================================


def alpha_mask(img: Image.Image):
    arr = np.array(img)
    return arr[:, :, 3] > 0


def remove_white_lab(img: Image.Image, mask, L_th=92, C_th=10):
    arr = np.array(
        img[:, :, :3] if isinstance(img, np.ndarray) else np.array(img)[:, :, :3]
    )
    lab = skcolor.rgb2lab(arr / 255.0)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    C = np.sqrt(a * a + b * b)
    white = (L > L_th) & (C < C_th)
    return mask & (~white)


# ============================================================
# 5. 색 양자화 + 대표색 추출
# ============================================================


def quantize_colors(img: Image.Image, mask, n_colors=24, min_ratio=0.02):
    rgb = img.convert("RGB")
    q = rgb.quantize(colors=n_colors, method=Image.MEDIANCUT)
    q_arr = np.array(q)

    palette = np.array(q.getpalette()[: n_colors * 3]).reshape(-1, 3)

    valid_idx = q_arr[mask]
    counts = Counter(valid_idx)

    total = sum(counts.values())
    result = []

    for idx, cnt in counts.items():
        ratio = cnt / total
        if ratio >= min_ratio:
            color = palette[idx]
            result.append({"rgb": tuple(color.tolist()), "ratio": ratio})

    return result


# ============================================================
# 6. 이미지 단위 tone confidence aggregation
# ============================================================


def aggregate_image_confidence(colors):
    """
    colors: [{rgb, ratio, L, C}]
    """
    tone_scores = {}

    for c in colors:
        for tone, conf in evaluate_tones(c["L"], c["C"]).items():
            tone_scores[tone] = tone_scores.get(tone, 0.0) + c["ratio"] * conf

    if not tone_scores:
        return {}

    max_v = max(tone_scores.values())
    for k in tone_scores:
        tone_scores[k] /= max_v

    return dict(sorted(tone_scores.items(), key=lambda x: x[1], reverse=True))


# ============================================================
# 7. 전체 파이프라인
# ============================================================


def extract_pccs_tone(image_path: str):
    img = Image.open(image_path).convert("RGBA")

    mask = alpha_mask(img)
    mask = remove_white_lab(img, mask)

    colors = quantize_colors(img, mask)

    # Lab 변환
    rgbs = np.array([c["rgb"] for c in colors], dtype=np.uint8)
    lab = rgb_to_lab(rgbs)
    Ls, Cs = lab_to_LC(lab)

    for i, c in enumerate(colors):
        c["L"] = float(Ls[i])
        c["C"] = float(Cs[i])
        c["tones"] = evaluate_tones(c["L"], c["C"])

    image_tone_confidence = aggregate_image_confidence(colors)

    return {"colors": colors, "image_tone_confidence": image_tone_confidence}


# ============================================================
# 8. 실행
# ============================================================

if __name__ == "__main__":
    images_dir = Path("./result/segment")
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue

        result = extract_pccs_tone(str(image_path))

        print(f"\n=== {image_path.name} ===")
        # print("\n대표색:")
        # for c in result["colors"]:
        #     print(
        #         f"{c['rgb']}  ratio={c['ratio']:.3f} "
        #         f"L*={c['L']:.1f} C*={c['C']:.1f} "
        #         f"tones={c['tones']}"
        #     )

        print("\n이미지 톤 confidence:")
        for tone, conf in result["image_tone_confidence"].items():
            print(f"{tone:8s}: {conf:.3f}")
