from typing import List

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from box_conf import PCCS_TONE_REGIONS, ToneRegion


def plot_tone_regions(
    regions: List[ToneRegion], title: str = "PCCS Tone Regions (L–C map)"
):
    fig, ax = plt.subplots(figsize=(9, 7))

    # Regions as rectangles
    for r in regions:
        L0, L1 = r.L_range
        C0, C1 = r.C_range
        rect = Rectangle(
            (L0, C0),  # (x, y) = (L, C)
            L1 - L0,  # width in L
            C1 - C0,  # height in C
            fill=False,
            linewidth=2,
        )
        ax.add_patch(rect)

        # label at center
        cx = (L0 + L1) / 2
        cy = (C0 + C1) / 2
        ax.text(cx, cy, r.name, ha="center", va="center", fontsize=10)

    ax.set_title(title)
    ax.set_xlabel("L (Lightness)")
    ax.set_ylabel("C (Chroma)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    plt.show()


if __name__ == "__main__":
    plot_tone_regions(PCCS_TONE_REGIONS)
