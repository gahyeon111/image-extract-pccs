import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from gaussian import PCCS_TONES, ToneProto


# ------------------------------------------------------------
# Scoring functions (톤 활성도)
# ------------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def tone_score_grid(L, C, t: ToneProto):
    """
    L, C: meshgrid arrays
    return: score grid
    """
    d2 = ((L - t.muL) / t.sigmaL) ** 2 + ((C - t.muC) / t.sigmaC) ** 2
    base = np.exp(-0.5 * d2)

    if t.gate == "lowC":
        gate = sigmoid((t.gate_C0 - C) / t.gate_k)
        return base * gate

    if t.gate == "highC":
        gate = sigmoid((C - t.gate_C0) / t.gate_k)
        return base * gate

    return base


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
def plot_tone_with_heatmap(
    tone: ToneProto,
    *,
    L_range=(0, 100),
    C_range=(0, 100),
    grid_step=1.0,
    show_sigma=2.0,
    heatmap_alpha=0.75,
):
    """
    tone 하나를 (L,C) 평면에서 시각화
    - heatmap: tone activation
    - ellipse: sigma 영역
    - gate: lowC / highC 기준선
    """

    # grid
    L_vals = np.arange(L_range[0], L_range[1] + grid_step, grid_step)
    C_vals = np.arange(C_range[0], C_range[1] + grid_step, grid_step)
    Cg, Lg = np.meshgrid(C_vals, L_vals)

    # score grid
    score = tone_score_grid(Lg, Cg, tone)
    score = score / (score.max() + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 6))

    # heatmap (x=C, y=L)
    im = ax.imshow(
        score,
        origin="lower",
        extent=[C_range[0], C_range[1], L_range[0], L_range[1]],
        cmap="magma",
        alpha=heatmap_alpha,
        aspect="auto",
    )
    plt.colorbar(im, ax=ax, label="tone activation")

    # center
    ax.scatter([tone.muC], [tone.muL], color="cyan", s=60, zorder=5)
    ax.text(tone.muC + 1, tone.muL + 1, tone.name, fontsize=10, weight="bold")

    # sigma ellipse
    ellipse = Ellipse(
        xy=(tone.muC, tone.muL),
        width=2 * tone.sigmaC * show_sigma,
        height=2 * tone.sigmaL * show_sigma,
        edgecolor="cyan",
        facecolor="none",
        linewidth=2,
        linestyle="--",
        zorder=6,
    )
    ax.add_patch(ellipse)

    # gate visualization
    if tone.gate in ("lowC", "highC"):
        ax.axvline(
            tone.gate_C0,
            color="white",
            linestyle=":",
            linewidth=2,
            label=f"{tone.gate} gate C0={tone.gate_C0}",
        )

    ax.set_xlabel("C* (chroma)")
    ax.set_ylabel("L* (lightness)")
    ax.set_xlim(*C_range)
    ax.set_ylim(*L_range)
    ax.set_title(f"Tone activation map: {tone.name}")
    ax.grid(True, alpha=0.25)

    if tone.gate:
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# Multi-tone heatmap grid
# ------------------------------------------------------------
def plot_tones_with_heatmaps(
    tones,
    *,
    L_range=(0, 100),
    C_range=(0, 100),
    grid_step=1.0,
    show_sigma=2.0,
    heatmap_alpha=0.75,
    cols=4,
    figsize=(16, 10),
    share_colorbar=True,
):
    """
    여러 tone을 하나의 이미지에 heatmap grid로 표시
    - tones: list[ToneProto]
    - cols: 한 행에 배치할 그래프 개수
    """
    if not tones:
        raise ValueError("tones must be a non-empty list of ToneProto")

    # grid
    L_vals = np.arange(L_range[0], L_range[1] + grid_step, grid_step)
    C_vals = np.arange(C_range[0], C_range[1] + grid_step, grid_step)
    Cg, Lg = np.meshgrid(C_vals, L_vals)

    rows = (len(tones) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)

    last_im = None
    for idx, tone in enumerate(tones):
        r, c = divmod(idx, cols)
        ax = axes[r][c]

        score = tone_score_grid(Lg, Cg, tone)
        score = score / (score.max() + 1e-9)

        last_im = ax.imshow(
            score,
            origin="lower",
            extent=[C_range[0], C_range[1], L_range[0], L_range[1]],
            cmap="magma",
            alpha=heatmap_alpha,
            aspect="auto",
        )

        # center + label
        ax.scatter([tone.muC], [tone.muL], color="cyan", s=30, zorder=5)
        ax.text(tone.muC + 1, tone.muL + 1, tone.name, fontsize=8, weight="bold")

        # sigma ellipse
        ellipse = Ellipse(
            xy=(tone.muC, tone.muL),
            width=2 * tone.sigmaC * show_sigma,
            height=2 * tone.sigmaL * show_sigma,
            edgecolor="cyan",
            facecolor="none",
            linewidth=1.5,
            linestyle="--",
            zorder=6,
        )
        ax.add_patch(ellipse)

        # gate visualization
        if tone.gate in ("lowC", "highC"):
            ax.axvline(
                tone.gate_C0,
                color="white",
                linestyle=":",
                linewidth=1.5,
                label=f"{tone.gate} gate C0={tone.gate_C0}",
            )

        ax.set_xlim(*C_range)
        ax.set_ylim(*L_range)
        ax.set_title(tone.name, fontsize=9)
        ax.grid(True, alpha=0.2)

        if tone.gate:
            ax.legend(loc="upper right", fontsize=6)

    # hide empty axes
    total_axes = rows * cols
    for idx in range(len(tones), total_axes):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    for ax in axes[:, 0]:
        ax.set_ylabel("L*")
    for ax in axes[-1, :]:
        ax.set_xlabel("C*")

    if share_colorbar and last_im is not None:
        fig.colorbar(last_im, ax=axes, label="tone activation", shrink=0.6)

    fig.suptitle("Tone activation maps", fontsize=12)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# Multi-tone overview (centers + ellipses + gates only)
# ------------------------------------------------------------
def plot_all_tone_prototypes(
    tones,
    *,
    show_sigma=2.0,
    L_range=(0, 100),
    C_range=(0, 100),
):
    fig, ax = plt.subplots(figsize=(9, 7))

    for t in tones:
        # center
        ax.scatter(t.muC, t.muL, s=40)
        ax.text(t.muC + 1, t.muL + 0.5, t.name, fontsize=9)

        # ellipse
        e = Ellipse(
            xy=(t.muC, t.muL),
            width=2 * t.sigmaC * show_sigma,
            height=2 * t.sigmaL * show_sigma,
            fill=False,
            linestyle="--",
        )
        ax.add_patch(e)

        # gate line
        if t.gate in ("lowC", "highC"):
            ax.axvline(t.gate_C0, linestyle=":", alpha=0.4)

    ax.set_xlabel("C* (chroma)")
    ax.set_ylabel("L* (lightness)")
    ax.set_xlim(*C_range)
    ax.set_ylim(*L_range)
    ax.set_title(f"PCCS Tone Prototypes (±{show_sigma}σ)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------
if __name__ == "__main__":
    # 전체 톤 구조 한눈에 보기
    plot_all_tone_prototypes(PCCS_TONES, show_sigma=2.0)

    # # 개별 톤 heatmap 보기 (예시)
    # plot_tone_with_heatmap(PCCS_TONES[2])  # light_grayish
    # plot_tone_with_heatmap(PCCS_TONES[6])  # vivid

    # 여러 톤 heatmap 그리드 보기
    plot_tones_with_heatmaps(
        PCCS_TONES,
        cols=4,
        figsize=(16, 10),
    )
