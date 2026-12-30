import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from lightglue import LightGlue


def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_features(image_id):
    w, h, start, m = catalog[image_id]
    a = torch.tensor(rows[start:start + m], dtype=torch.float32)
    return dict(keypoints=a[None, :, :2], scales=a[None, :, 2],
                oris=a[None, :, 3], descriptors=a[None, :, 4:],
                image_size=torch.tensor([[w, h]], dtype=torch.float32))


def match_pair(qid, tid, matcher, device):
    Q, I = load_features(qid), load_features(tid)
    if Q["keypoints"].shape[1] == 0 or I["keypoints"].shape[1] == 0:
        return [], 0.0
    Q = {k: v.to(device) for k, v in Q.items()}
    I = {k: v.to(device) for k, v in I.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = perf_counter()
    with torch.inference_mode():
        ij = matcher({"image0": Q, "image1": I})["matches"][0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1000 * (perf_counter() - t0)
    return ij.cpu().tolist(), ms


def match_file(pairs_path, out_path, device):
    matcher = LightGlue(features="sift").eval().to(device)
    with open(pairs_path, encoding="utf-8") as pairs_file, \
         open(out_path, "w", encoding="utf-8") as out:
        for line in pairs_file:
            qid, tid, _ = line.rstrip("\r\n").split("\t")
            ij, ms = match_pair(qid, tid, matcher, device)
            print(qid, tid, len(ij), ms, *(v for p in ij for v in p),
                  sep="\t", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["lightglue"])
    parser.add_argument("--cache", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cache = Path(args.cache)
    catalog = {}
    with (cache / "images.tsv").open(encoding="utf-8") as tsv:
        for line in tsv:
            image_id, path, w, h, start, m = line.rstrip("\r\n").split("\t")
            catalog[image_id] = tuple(map(int, (w, h, start, m)))
    rows = np.memmap(cache / "local.f32", "<f4", mode="r").reshape(-1, 132)

    match_file(args.pairs, args.out, choose_device(args.device))