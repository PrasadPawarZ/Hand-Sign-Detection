import argparse

from data import capture_samples


def parse_args():
    parser = argparse.ArgumentParser(description="Capture validation samples for a hand sign dataset.")
    parser.add_argument("--label", default="A", help="Class label folder to save images into.")
    parser.add_argument("--output-dir", default="data/test", help="Base output directory.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to open.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional limit on captured samples.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    capture_samples(
        label=args.label,
        output_dir=args.output_dir,
        camera_index=args.camera,
        max_samples=args.max_samples,
    )
