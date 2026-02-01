import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

# --- Optional: colour-science for Munsell conversion ---
# pip install colour-science
try:
    import colour
    from colour.utilities import ColourUsageWarning

    warnings.filterwarnings("ignore", category=ColourUsageWarning)

    HAS_COLOUR = True
except Exception:
    HAS_COLOUR = False


# -----------------------------
# 1) q(H) from EP2866008B1 Table 2 (partial hues)
# -----------------------------
# From patent "Table 2 q() OF VARIOUS HUES" :contentReference[oaicite:9]{index=9}
Q_TABLE: Dict[str, float] = {
    "5Y": 0.218,
    "10YR": 0.135,
    "5YR": 0.037,
    "10R": -0.035,
    "5R": -0.086,
    "5RP": -0.140,
    "5P": -0.157,
    "5PB": -0.126,
    "5B": -0.084,
    "10BG": -0.042,
    "5BG": -0.018,
    "10G": -0.008,
    "5G": 0.002,
    "10GY": 0.061,
    "5GY": 0.145,
    "10Y": 0.200,
}


# A simple nearest-key fallback for Munsell hue strings.
# For better accuracy you'd want proper interpolation across hue steps.
def q_of_hue(munsell_hue: str) -> float:
    if munsell_hue in Q_TABLE:
        return Q_TABLE[munsell_hue]
    # naive fallback: use the closest "family" match
    # ex: "2.5R" -> try "5R" or "10R"
    for key in [
        "10R",
        "5R",
        "10Y",
        "5Y",
        "10G",
        "5G",
        "10BG",
        "5BG",
        "5B",
        "5PB",
        "5P",
        "5RP",
        "10YR",
        "5YR",
        "10GY",
        "5GY",
    ]:
        if key.endswith(munsell_hue.strip("0123456789. ")):  # very rough
            return Q_TABLE[key]
    # ultimate fallback
    return -0.035  # close to 10R


# -----------------------------
# 2) NT system equations (from EP2866008B1)
# -----------------------------
# k2=0.15, Vg=5.5 from patent claims :contentReference[oaicite:10]{index=10}
K2 = 0.15
VG = 5.5


def wb_equivalent(V: float, C: float, q: float) -> float:
    # [W-Bk] = V - Vg - q(H)*C  (Eq. for target/vivid)
    # :contentReference[oaicite:11]{index=11}
    return V - VG - q * C


def dv_prime(C: float, wb: float) -> float:
    # DV'_target = C_target (1 + k2 [W-Bk])
    # :contentReference[oaicite:12]{index=12}
    return C * (1.0 + K2 * wb)


def veq(V: float, C: float, q: float, wb: float) -> float:
    # Veq_target = [W-Bk] + 0.1340 q(H) C + Vg + 0.0872 C
    # :contentReference[oaicite:13]{index=13}
    return wb + 0.1340 * q * C + VG + 0.0872 * C


def normalize_dv_star(dv_p_target: float, dv_p_vivid: float) -> float:
    # DV* = DV'_target / (DV'_vivid * 10)
    # :contentReference[oaicite:14]{index=14}
    return dv_p_target / (dv_p_vivid * 10.0 + 1e-9)


def normalize_veq_star(
    veq_target: float, veq_vivid: float, veq_w: float = 9.5, veq_bk: float = 1.5
) -> float:
    # Piecewise normalization in the patent (same form repeated)
    # :contentReference[oaicite:15]{index=15}
    # If Veq_target >= Veq_vivid:
    #   Veq* = ((5.5 - Veq_W)/(Veq_vivid - Veq_W))*(Veq_target - Veq_W) + Veq_W
    # Else:
    #   Veq* = ((5.5 - Veq_Bk)/(Veq_vivid - Veq_Bk))*(Veq_target - Veq_Bk) + Veq_Bk
    if veq_target >= veq_vivid:
        return ((5.5 - veq_w) / (veq_vivid - veq_w + 1e-9)) * (
            veq_target - veq_w
        ) + veq_w
    else:
        return ((5.5 - veq_bk) / (veq_vivid - veq_bk + 1e-9)) * (
            veq_target - veq_bk
        ) + veq_bk


# -----------------------------
# 3) sRGB pixel -> Munsell HVC
# -----------------------------
def srgb_to_munsell_hvc(rgb_255: np.ndarray) -> Optional[Tuple[str, float, float]]:
    """
    Returns (H, V, C) as Munsell if possible.
    Requires colour-science. If not available, returns None.
    """
    if not HAS_COLOUR:
        return None

    rgb = (rgb_255.astype(np.float64) / 255.0).clip(0, 1)

    # sRGB -> XYZ (D65)
    XYZ = colour.sRGB_to_XYZ(rgb)

    # XYZ -> xyY then -> Munsell notation (approx)
    xyY = colour.XYZ_to_xyY(XYZ)
    try:
        munsell = colour.xyY_to_munsell_colour(xyY)  # e.g. '5R 4/10'
        # Parse "H V/C"
        parts = str(munsell).split()
        if len(parts) != 2:
            return None
        H = parts[0]  # hue string
        V_str, C_str = parts[1].split("/")
        V = float(V_str)
        C = float(C_str)
        return H, V, C
    except Exception:
        return None


# -----------------------------
# 4) Image -> dominant colors (KMeans)
# -----------------------------
def extract_dominant_colors_bgr(
    image_bgr: np.ndarray, k: int = 5, sample: int = 20000
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    pixels = image_bgr.reshape(-1, 3)
    if len(pixels) > sample:
        idx = np.random.choice(len(pixels), sample, replace=False)
        pixels = pixels[idx]
    # BGR -> RGB for convenience
    pixels_rgb = pixels[:, ::-1].astype(np.float32)
    kmeans = KMeans(n_clusters=k, n_init="auto", random_state=0)
    kmeans.fit(pixels_rgb)
    centers = kmeans.cluster_centers_.astype(np.uint8)  # RGB 0-255
    return centers


# -----------------------------
# 5) Vivid reference (V_vivid, C_vivid)
# -----------------------------
def estimate_vivid_reference_for_hue(munsell_hue: str) -> Tuple[float, float]:
    """
    IMPORTANT:
    The patent assumes an 'actually used color material' vivid reference.
    :contentReference[oaicite:16]{index=16}
    Without HCC201 (or your material) data, we must approximate.

    Default fallback: V_vivid = 5.5, C_vivid = 14.0
    (matches the worked example in the patent narrative area)
    :contentReference[oaicite:17]{index=17}
    """
    return 5.5, 14.0


# -----------------------------
# 6) Map (Veq*, DV*) -> PCCS 12 tones
# -----------------------------
# NOTE: The patent says tone areas are "defined in advance" on NT space.
# :contentReference[oaicite:18]{index=18}
# Exact polygon boundaries are not fully enumerated as simple numbers in the text.
# So below is a TEMPLATE classifier using user-provided regions.
@dataclass(frozen=True)
class ToneRegion:
    name: str
    veq_range: Tuple[float, float]
    dv_range: Tuple[float, float]


# Example placeholder regions (you MUST calibrate these using your PCCS chip data)
PCCS_12_REGIONS_TEMPLATE: List[ToneRegion] = [
    ToneRegion("p", (7.5, 9.5), (0.0, 2.5)),
    ToneRegion("ltg", (6.5, 8.5), (0.0, 2.5)),
    ToneRegion("g", (4.5, 6.5), (0.0, 3.0)),
    ToneRegion("dkg", (2.5, 4.5), (0.0, 2.5)),
    ToneRegion("lt", (7.0, 9.0), (2.5, 5.0)),
    ToneRegion("sf", (5.5, 7.5), (2.0, 5.0)),
    ToneRegion("d", (4.0, 6.0), (3.5, 6.5)),
    ToneRegion("dk", (2.0, 4.5), (2.0, 6.0)),
    ToneRegion("b", (7.0, 8.8), (5.0, 8.5)),
    ToneRegion("s", (4.5, 6.5), (5.5, 8.5)),
    ToneRegion("dp", (2.5, 4.8), (5.0, 8.0)),
    ToneRegion("v", (5.0, 7.5), (8.0, 10.0)),
]


def classify_pccs_tone(
    veq_star: float, dv_star: float, regions: List[ToneRegion]
) -> str:
    for r in regions:
        if (
            r.veq_range[0] <= veq_star < r.veq_range[1]
            and r.dv_range[0] <= dv_star < r.dv_range[1]
        ):
            return r.name
    return "unknown"


def analyze_image_to_pccs_tones(image_path: str, k_colors: int = 5):
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(image_path)

    centers_rgb = extract_dominant_colors_bgr(img_bgr, k=k_colors)

    results = []
    for rgb in centers_rgb:
        m = srgb_to_munsell_hvc(rgb)
        if m is None:
            results.append(
                {
                    "rgb": rgb.tolist(),
                    "munsell": None,
                    "Veq*": None,
                    "DV*": None,
                    "tone": "unknown (no munsell conversion)",
                }
            )
            continue

        H, V, C = m
        q = q_of_hue(H)

        # target
        wb_t = wb_equivalent(V, C, q)
        dvp_t = dv_prime(C, wb_t)
        veq_t = veq(V, C, q, wb_t)

        # vivid ref (approx)
        V_viv, C_viv = estimate_vivid_reference_for_hue(H)
        wb_v = wb_equivalent(V_viv, C_viv, q)
        dvp_v = dv_prime(C_viv, wb_v)
        veq_v = veq(V_viv, C_viv, q, wb_v)

        dv_star = normalize_dv_star(dvp_t, dvp_v)
        veq_star = normalize_veq_star(veq_t, veq_v)

        tone = classify_pccs_tone(veq_star, dv_star, PCCS_12_REGIONS_TEMPLATE)

        results.append(
            {
                "rgb": rgb.tolist(),
                "munsell": f"{H} {V:.2f}/{C:.2f}",
                "Veq*": float(veq_star),
                "DV*": float(dv_star),
                "tone": tone,
            }
        )

    return results


if __name__ == "__main__":
    out = analyze_image_to_pccs_tones("./images/icon/4.png", k_colors=6)
    for r in out:
        print(r)
