"""Face-identity drift over a video (facenet-pytorch, MIT). Runs inside the `tts` venv.

Compares the face embedding of the source image with a frame every `every` frames.
Job: {"items": [{"id": "...", "image": "...png", "video": "...mp4"}], "every": 25}
Result: {"results": [{"id", "min_sim", "mean_sim", "frames_checked", "no_face"}]}
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def main(job_path, result_path):
    job = json.loads(Path(job_path).read_text())
    from facenet_pytorch import MTCNN, InceptionResnetV1

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(image_size=160, margin=20, device=dev)
    net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

    def emb(img_rgb):
        face = mtcnn(Image.fromarray(img_rgb))
        if face is None:
            return None
        with torch.no_grad():
            e = net(face.unsqueeze(0).to(dev))[0]
        return torch.nn.functional.normalize(e, dim=0).cpu().numpy()

    every = int(job.get("every", 25))
    out = []
    for it in job["items"]:
        ref = emb(np.array(Image.open(it["image"]).convert("RGB")))
        cap = cv2.VideoCapture(it["video"])
        sims, i, no_face = [], 0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % every == 0:
                e = emb(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                if e is None or ref is None:
                    no_face += 1
                else:
                    sims.append(float(np.dot(ref, e)))
            i += 1
        cap.release()
        out.append({"id": it["id"], "min_sim": round(min(sims), 4) if sims else None,
                    "mean_sim": round(float(np.mean(sims)), 4) if sims else None,
                    "frames_checked": len(sims), "no_face": no_face})
    Path(result_path).write_text(json.dumps({"results": out}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
