# pip install opencv-python matplotlib torch torchvision
# git clone https://github.com/facebookresearch/segment-anything.git
# pip install -e ./segment-anything
# + sam_vit_b_01ec64.pth 같은 checkpoint 파일을 다운로드해서 경로 지정

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from segment_anything import sam_model_registry, SamPredictor


def get_device() -> str:
    """
    M1/M2/M3(macOS): MPS 사용 가능하면 mps
    NVIDIA: cuda
    그 외: cpu
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = get_device()
print("DEVICE:", DEVICE)


def load_sam(checkpoint_path: str, model_type: str = "vit_b") -> SamPredictor:
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=DEVICE)
    sam.eval()
    predictor = SamPredictor(sam)
    return predictor


def sam_segment_with_box(
    predictor: SamPredictor, image_bgr: np.ndarray, box_xyxy: np.ndarray
):
    if image_bgr is None:
        raise ValueError("image_bgr is None. input.png 경로/파일명을 확인하세요.")

    # SAM은 RGB 입력을 기대
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # 추론 모드(속도/메모리)
    with torch.inference_mode():
        predictor.set_image(image_rgb)

        # box: (x1, y1, x2, y2) float32
        masks, scores, _ = predictor.predict(
            box=box_xyxy.astype(np.float32),
            multimask_output=True,
        )

    # 보통 score 가장 큰 mask 선택
    best_idx = int(np.argmax(scores))
    # masks는 bool(H,W)인 경우가 많음 -> 0/1 uint8로 변환
    best_mask = masks[best_idx].astype(np.uint8)
    best_score = float(scores[best_idx])
    return best_mask, best_score


if __name__ == "__main__":
    img_path = Path("./images/banner/006.jpeg")
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    predictor = load_sam("./models/sam_vit_h_4b8939.pth", model_type="vit_h")

    # 예시 box (x1,y1,x2,y2)
    box = np.array([50, 40, 420, 460], dtype=np.float32)

    mask, score = sam_segment_with_box(predictor, img, box)
    print("mask score:", score)

    # 배경 제거(투명 PNG 만들기): alpha = mask*255
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask * 255
    out_dir = Path("./result/segment")
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"{img_path.stem}_{timestamp}.png"
    out_path = out_dir / out_name
    cv2.imwrite(str(out_path), bgra)
