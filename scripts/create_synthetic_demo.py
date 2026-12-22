"""Create a deterministic, non-biological DeepSlice practice session.

No downloads, model inference, patient images or atlas volumes are used.
The section illustrations and anchoring vectors are deliberately artificial.
The destination must not exist, to avoid overwriting user files.
"""
from pathlib import Path
import argparse
import json

import pandas as pd
from PIL import Image, ImageDraw

from DeepSlice.gui.state import DeepSliceAppState


def create_demo(output_dir: Path):
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    images = root / "sections"
    images.mkdir()
    names = [f"synthetic_s{index:03d}.png" for index in range(1, 4)]
    for index, name in enumerate(names):
        image = Image.new("RGB", (1024, 640), "#f8f6fa")
        draw = ImageDraw.Draw(image)
        # Geometric illustrations, intentionally not histology.
        inset = index * 30
        draw.ellipse((118+inset, 100, 906-inset, 520), fill="#a89aca", outline="#483d78", width=5)
        draw.ellipse((425, 210, 599, 410), fill="#eee7f6", outline="#483d78", width=4)
        for x in range(220, 820, 90):
            draw.line((x, 180, x+40, 440), fill="#7662a3", width=4)
        draw.text((30, 30), f"SYNTHETIC DEMO / {index+1:02d} / NOT HISTOLOGY", fill="#302946")
        image.save(images / name)

    predictions = pd.DataFrame({
        "Filenames": names, "nr": [1, 2, 3],
        "height": [640] * 3, "width": [1024] * 3,
        "ox": [481.1, 482.2, 483.3], "oy": [310., 300., 290.],
        "oz": [333., 334., 335.],
        "ux": [-502., -501.5, -503.1], "uy": [.70, .72, .71],
        "uz": [9.8, 10.1, 9.6],
        "vx": [-8.1, -8., -8.3], "vy": [1.30, 1.31, 1.29],
        "vz": [-381., -380.5, -381.4],
    })
    state = DeepSliceAppState()
    state.set_species("mouse")
    state.set_images([str(images / name) for name in names])
    state.predictions = predictions
    state.ensemble = False
    session = root / "synthetic-practice.deepslice-session.json"
    session.write_text(json.dumps(state.to_session_dict(), indent=2), encoding="utf-8")
    (root / "README.txt").write_text(
        "Synthetic training example. Images are geometric illustrations, not histology.\n"
        "Anchoring vectors are arbitrary; no model has been run.\n"
        "Open synthetic-practice.deepslice-session.json in DeepSlice Desktop.\n"
        "Keep this generated folder in place; the session references absolute paths.\n"
        "Do not use these data for scientific analysis or model accuracy assessment.\n",
        encoding="utf-8",
    )
    return session, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New folder to create")
    args = parser.parse_args()
    session, _ = create_demo(args.output_dir)
    print(f"Open this synthetic practice session in DeepSlice: {session}")


if __name__ == "__main__":
    main()
