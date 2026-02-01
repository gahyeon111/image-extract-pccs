"""
Banner/PNG 이미지에서
1) 배경(투명) 제거
2) 대표 색상 추출(양자화 + 비율 필터)
3) RGB -> CIELAB 변환
4) (임의) PCCS tone 테이블에 (L*, C*)로 매칭
까지 한 번에 수행하는 예시 코드.

필요 패키지:
  pip install pillow numpy scikit-image

사용:
  python extract_pccs_tone.py path/to/image.png
"""

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from skimage import color as skcolor


# ----------------------------
# (임의) PCCS tone 테이블 (L*, C* 중심값)
# - 실제 PCCS 표준 테이블/경계와 1:1은 아님 (요청대로 임의 생성)
# - hue(색상)는 무시하고 "톤"만 (명도 L*, 채도 C*)로 매칭
# ----------------------------
@dataclass(frozen=True)
class Tone:
    name: str
    L: float  # target lightness
    C: float  # target chroma


PCCS_TONES: List[Tone] = [
    Tone("pale", 85, 15),
    Tone("light", 75, 25),
    Tone("soft", 65, 20),
    Tone("bright", 75, 55),
    Tone("vivid", 55, 75),
    Tone("strong", 50, 60),
    Tone("deep", 35, 55),
    Tone("dull", 50, 25),
    Tone("grayish", 60, 10),
    Tone("dark", 25, 20),
]


# ----------------------------
# 유틸
# ----------------------------
def srgb_to_lab(rgb_255: np.ndarray) -> np.ndarray:
    """
    rgb_255: (N,3) uint8 or float in 0..255
    return: (N,3) Lab with L* 0..100, a*, b* roughly -128..127 (D65)
    """
    rgb = np.asarray(rgb_255, dtype=np.float32) / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    lab = skcolor.rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)
    return lab


def lab_to_LC(lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    L = lab[:, 0]
    a = lab[:, 1]
    b = lab[:, 2]
    C = np.sqrt(a * a + b * b)
    return L, C


def match_tone(L: float, C: float, tones: List[Tone] = PCCS_TONES) -> Tuple[str, float]:
    """
    (L*, C*)를 tone 테이블 중심에 가장 가까운 것으로 매칭.
    return: (tone_name, distance)
    """
    best = None
    for t in tones:
        d = np.sqrt((L - t.L) ** 2 + (C - t.C) ** 2)
        if best is None or d < best[1]:
            best = (t.name, float(d))
    return best


def crop_border(img: Image.Image, border_ratio: float = 0.00) -> Image.Image:
    """
    배너처럼 가장자리(테두리/여백)가 색 추출을 오염시키면 살짝 크롭.
    border_ratio=0.05면 사방 5%씩 제거.
    """
    if border_ratio <= 0:
        return img
    w, h = img.size
    dx = int(w * border_ratio)
    dy = int(h * border_ratio)
    if dx * 2 >= w or dy * 2 >= h:
        return img
    return img.crop((dx, dy, w - dx, h - dy))


def get_rgba_mask(img_rgba: Image.Image, alpha_threshold: int = 0) -> np.ndarray:
    """
    alpha>threshold 인 픽셀만 True
    """
    arr = np.array(img_rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    return alpha > alpha_threshold


def remove_white_pixels_lab(
    img_rgba: Image.Image,
    mask: np.ndarray,
    L_thresh: float = 92.0,
    C_thresh: float = 10.0,
) -> np.ndarray:
    """
    Lab 기준으로 '화이트 계열' 픽셀 제거
    return: 업데이트된 mask
    """
    arr = np.array(img_rgba, dtype=np.uint8)
    rgb = arr[:, :, :3]

    # Lab 변환
    lab = skcolor.rgb2lab(rgb / 255.0)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    C = np.sqrt(a * a + b * b)

    # 화이트 계열
    white = (L > L_thresh) & (C < C_thresh)

    # 기존 mask에서 화이트 제거
    new_mask = mask & (~white)
    return new_mask


def quantize_palette_with_counts(
    img_rgba: Image.Image,
    mask: np.ndarray,
    n_colors: int = 16,
) -> List[Tuple[Tuple[int, int, int], int]]:
    """
    투명 픽셀 제외하고 양자화 후, 팔레트 색상별 픽셀 수를 반환.
    return: [((r,g,b), count), ...] count 내림차순
    """
    # 마스크 적용: 투명은 완전 투명으로 유지하고 양자화(실제 계산은 RGB에서)
    arr = np.array(img_rgba, dtype=np.uint8)
    # mask False인 곳은 아무 값이어도 되지만, 이후 제외되므로 0으로
    arr[~mask] = [0, 0, 0, 0]
    tmp = Image.fromarray(arr, mode="RGBA")

    # Pillow quantize는 RGB/LA 등에서 동작이 단순하므로 일단 RGB로 변환
    # (투명 픽셀은 mask로 제외)
    rgb = tmp.convert("RGB")

    # 양자화
    q = rgb.quantize(colors=n_colors, method=Image.MEDIANCUT)
    q_arr = np.array(q, dtype=np.uint8)

    # 팔레트 얻기: palette는 [r0,g0,b0, r1,g1,b1, ...]
    pal = q.getpalette()[: n_colors * 3]
    palette = np.array(pal, dtype=np.uint8).reshape(-1, 3)

    # 마스크 영역만 카운트
    idx = q_arr[mask]
    if idx.size == 0:
        return []

    counts = np.bincount(idx, minlength=palette.shape[0])
    # 0 count 제거 + 정렬
    items = []
    for i, c in enumerate(counts):
        if c > 0:
            r, g, b = palette[i].tolist()
            items.append(((r, g, b), int(c)))
    items.sort(key=lambda x: x[1], reverse=True)
    return items


def extract_dominant_tones(
    image_path: str,
    n_colors: int = 16,
    min_ratio: float = 0.02,
    alpha_threshold: int = 0,
    border_ratio: float = 0.00,
) -> Dict:
    """
    대표색 및 톤 추출.
    - n_colors: 양자화 팔레트 개수
    - min_ratio: 색상 비율 필터(예: 0.02 = 2% 미만 제거)
    - alpha_threshold: 0이면 alpha>0 전부 사용, 10이면 10보다 큰 픽셀만 사용
    - border_ratio: 가장자리 크롭 (배너 가장자리 여백/테두리 문제가 있으면
      0.03~0.08 추천)
    """
    img = Image.open(image_path).convert("RGBA")
    img = crop_border(img, border_ratio=border_ratio)

    mask = get_rgba_mask(img, alpha_threshold=alpha_threshold)

    # 🔽 흰 배경 제거 추가
    mask = remove_white_pixels_lab(
        img,
        mask,
        L_thresh=94.0,
        C_thresh=5.0,
    )

    total = int(mask.sum())
    if total == 0:
        raise ValueError(
            "유효 픽셀이 없습니다. (alpha_threshold가 너무 높거나 이미지가 전부 투명)"
        )

    pal_counts = quantize_palette_with_counts(img, mask, n_colors=n_colors)
    if not pal_counts:
        raise ValueError("팔레트 추출 실패")

    # 비율 필터
    filtered = []
    for rgb, cnt in pal_counts:
        ratio = cnt / total
        if ratio >= min_ratio:
            filtered.append((rgb, cnt, ratio))

    if not filtered:
        # 너무 빡셌으면 상위 1개라도 남김
        rgb, cnt = pal_counts[0]
        filtered = [(rgb, cnt, cnt / total)]

    # Lab 변환 및 톤 매칭
    rgbs = np.array([x[0] for x in filtered], dtype=np.uint8)
    labs = srgb_to_lab(rgbs)
    Ls, Cs = lab_to_LC(labs)

    dominant = []
    for (rgb, cnt, ratio), lab, L, C in zip(filtered, labs, Ls, Cs):
        tone_name, dist = match_tone(float(L), float(C))
        dominant.append(
            {
                "rgb": tuple(int(v) for v in rgb),
                "hex": "#{:02X}{:02X}{:02X}".format(*rgb),
                "ratio": float(ratio),
                "count": int(cnt),
                "lab": (float(lab[0]), float(lab[1]), float(lab[2])),
                "L": float(L),
                "C": float(C),
                "tone": tone_name,
                "tone_dist": float(dist),
            }
        )

    # 전체 대표 톤: (L, C) 면적 가중 평균 후 매칭
    weights = np.array([d["ratio"] for d in dominant], dtype=np.float32)
    L_mean = float(np.sum(Ls * weights) / np.sum(weights))
    C_mean = float(np.sum(Cs * weights) / np.sum(weights))
    overall_tone, overall_dist = match_tone(L_mean, C_mean)

    # 톤 분포(가중치 합)
    tone_hist = {}
    for d in dominant:
        tone_hist[d["tone"]] = tone_hist.get(d["tone"], 0.0) + d["ratio"]
    tone_hist = dict(sorted(tone_hist.items(), key=lambda x: x[1], reverse=True))

    return {
        "image_path": image_path,
        "size": img.size,
        "n_colors": n_colors,
        "min_ratio": min_ratio,
        "alpha_threshold": alpha_threshold,
        "border_ratio": border_ratio,
        "total_valid_pixels": total,
        "dominant_colors": dominant,  # 대표색 목록
        "overall_L": L_mean,
        "overall_C": C_mean,
        "overall_tone": overall_tone,
        "overall_tone_dist": float(overall_dist),
        "tone_histogram": tone_hist,
    }


def print_report(result: Dict, top_k: int = 8) -> None:
    print("\n== RESULT ==")
    print(f"file: {result['image_path']}")
    print(f"size: {result['size']}, valid_pixels: {result['total_valid_pixels']}")
    print(
        f"params: n_colors={result['n_colors']}, min_ratio={result['min_ratio']}, "
        f"alpha_th={result['alpha_threshold']}, border_ratio={result['border_ratio']}"
    )
    print(
        f"\noverall: L*={result['overall_L']:.1f}, C*={result['overall_C']:.1f} "
        f"=> tone='{result['overall_tone']}' (dist={result['overall_tone_dist']:.2f})"
    )

    print("\n톤 분포(대표색 기준 가중합):")
    for k, v in list(result["tone_histogram"].items())[:10]:
        print(f"  {k:8s}: {v * 100:5.1f}%")

    print(f"\n대표색 top {top_k}:")
    for d in result["dominant_colors"][:top_k]:
        print(
            f"  {d['hex']}  {d['ratio'] * 100:5.1f}%  "
            f"L*={d['L']:.1f} C*={d['C']:.1f}  "
            f"tone={d['tone']}  (dist={d['tone_dist']:.2f})"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_pccs_tone.py path/to/image.png")
        sys.exit(1)

    path = sys.argv[1]

    # 배너 이미지면 가장자리 오염이 종종 있어서 0.03~0.06 정도 추천(필요시 조정)
    result = extract_dominant_tones(
        path,
        n_colors=24,
        min_ratio=0.02,
        alpha_threshold=0,  # 투명 배경이면 0으로 충분
        border_ratio=0.00,  # 테두리 문제 있으면 0.04 같은 값으로
    )
    print_report(result, top_k=10)
