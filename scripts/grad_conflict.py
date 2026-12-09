"""Gradient conflict between the tag, segmentation and part losses of model B (no parameter update).

    python scripts/grad_conflict.py --data D --runs R --model B24_base --updates 100 --out O
    --model init   : the state B24_base started from (pretrained backbone, seed-42 random decoder and heads)
    --model <run>  : R/<run>/best.pt (EMA weights) with that run's loss settings

The data pipeline, model and class weights come from train_segb.main itself: it runs unchanged up to the first
line of the training loop, where this script takes its local variables. Batches = the first `updates` updates
of epoch 1 (seed 42), identical for every model. FP32, train mode (drop path on, one mask per micro-batch
shared by the three losses). Per update (accum micro-batches, as in training) the gradients of
    tag  = tag loss          seg = lam x (CE + Dice)          part = part_w x part loss
are taken separately over the backbone, the decoder and the garment head (the only head two losses share)."""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_segb as T  # noqa: E402

PAIRS = (("tag", "seg"), ("tag", "part"), ("seg", "part"))
IGNORE = {"exp_id", "data", "prep", "out_dir", "workers", "save_raw"}


class Ready(Exception):
    def __init__(self, env):
        self.env = env


def take_locals(*_):
    raise Ready(dict(sys._getframe(1).f_locals))


def setup(args):
    """-> locals of train_segb.main just before its training loop."""
    source = "B24_base" if args.model == "init" else args.model
    saved = json.load(open(os.path.join(args.runs, source, "config.json")))
    argv = ["--exp_id", args.model, "--data", args.data, "--prep", os.path.join(args.data, "segb_prep"),
            "--out_dir", os.path.join(args.out, "setup"), "--workers", str(args.workers),
            "--epochs", str(saved["epochs"]), "--cw_cap", str(saved["cw_cap"])]
    parsed = vars(T.parse_args(argv))
    diff = {k: (parsed[k], saved[k]) for k in parsed if k in saved and k not in IGNORE and parsed[k] != saved[k]}
    assert not diff, f"settings differ from {source}/config.json: {diff}"
    T.GradNormLog = take_locals
    try:
        T.main(argv)
    except Ready as r:
        env = r.env
    else:
        raise RuntimeError("training loop was not intercepted")
    assert np.allclose(env["class_w"], saved["class_w"]) and np.allclose(env["ratio"], saved["ratio"])
    return env


def losses(model, b, env, device):
    a, cw, gw = env["a"], env["cw"], env["gw"]
    x = b["x"].to(device).contiguous(memory_format=torch.channels_last)
    g = {k: b[k].to(device) for k in ("y", "sizes", "kind", "soft", "t", "v", "hard", "pt", "pv")}
    o = model(x, g["sizes"])
    img_w = torch.where(g["kind"] == T.KIND_ID["coco"], torch.full_like(g["y"][:, 0], a.coco_seg_w),
                        torch.ones_like(g["y"][:, 0]))
    l_tag = T.tag_loss(o["tags"], g["y"], g["soft"], cw, a.distill_alpha)
    l_ce = T.seg_ce(o["logp"], g["t"], g["v"], gw, img_w)
    l_dice = T.seg_dice(o["logp"], g["t"], g["hard"], img_w)
    l_part = T.part_loss(o["part"], g["pt"], g["pv"])
    return {"tag": l_tag, "seg": a.lam * (l_ce + l_dice), "part": a.part_w * l_part}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out_csv = os.path.join(args.out, f"{args.model}.csv")
    assert not os.path.exists(out_csv), f"{out_csv} exists"

    env = setup(args)
    a, model, device, loader = env["a"], env["model"], env["device"], env["train_loader"]
    if args.model != "init":
        path = os.path.join(args.runs, args.model, "best.pt")
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        print(f"loaded {path} (epoch {state.get('epoch')}, weights {state.get('weights')})", flush=True)
    model.train()
    model.net.set_grad_checkpointing(True)      # recompute backbone blocks in backward: same gradients, less memory
    assert a.activation == "softmax" and not a.rc_w and not a.global_w

    parts = {"backbone": list(model.net.parameters()), "decoder": list(model.dec.parameters()),
             "seg_head": list(model.seg.parameters())}
    parts = {k: [p for p in v if p.requires_grad] for k, v in parts.items()}
    flat = [p for v in parts.values() for p in v]
    sizes = {k: sum(p.numel() for p in v) for k, v in parts.items()}
    print("parameters per position", sizes, flush=True)

    T.set_seed(a.seed)                       # same batches, augmentations and drop-path masks for every model
    loader.batch_sampler.set_epoch(1)
    it = iter(loader)
    rows, digest = [], hashlib.sha256()
    for u in range(1, args.updates + 1):
        acc = {n: torch.zeros(sum(sizes.values()), device=device) for n in ("tag", "seg", "part")}
        val = {n: 0.0 for n in acc}
        for _ in range(a.accum):
            b = next(it)
            digest.update(np.asarray(b["idx"], np.int64).tobytes())
            digest.update(np.float64(float(b["x"].double().sum())).tobytes())
            ls = losses(model, b, env, device)
            for k, n in enumerate(("tag", "seg", "part")):
                assert torch.isfinite(ls[n]), f"non-finite {n} loss at update {u}"
                gs = torch.autograd.grad(ls[n] / a.accum, flat, retain_graph=k < 2, allow_unused=True)
                acc[n] += torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(gs, flat)])
                val[n] += float(ls[n].item()) / a.accum
            del ls, gs
        s = 0
        for pos, size in sizes.items():
            g = {n: v[s:s + size].double() for n, v in acc.items()}
            s += size
            norm = {n: float(v.norm()) for n, v in g.items()}
            for x, y in PAIRS:
                if pos == "seg_head" and "part" in (x, y):
                    continue
                den = norm[x] * norm[y]
                rows.append(dict(update=u, position=pos, pair=f"{x}-{y}",
                                 cos=float(g[x] @ g[y]) / den if den > 0 else float("nan"),
                                 norm_a=norm[x], norm_b=norm[y], loss_a=val[x], loss_b=val[y]))
        if u == 1 or u % 10 == 0:
            now = {(r["position"], r["pair"]): r["cos"] for r in rows if r["update"] == u}
            print(f"update {u}/{args.updates} backbone cos " + " ".join(
                f"{p} {now[('backbone', p)]:+.3f}" for p in ("tag-seg", "tag-part", "seg-part"))
                + f" | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # fixed criteria (docs/plan/gradient_충돌_측정_계획.md): conflict = mean cos < 0 and > 50% negative;
    # imbalance = median norm ratio >= 10 or <= 0.1
    summary = {"model": args.model, "updates": args.updates, "batches_sha256": digest.hexdigest(), "rows": []}
    for pos, pair in dict.fromkeys((r["position"], r["pair"]) for r in rows):
        sel = [r for r in rows if r["position"] == pos and r["pair"] == pair]
        c = np.array([r["cos"] for r in sel])
        ratio = np.array([r["norm_a"] / r["norm_b"] if r["norm_b"] > 0 else np.nan for r in sel])
        ok = c[np.isfinite(c)]
        med = float(np.nanmedian(ratio))
        item = dict(position=pos, pair=pair, n=int(len(ok)), cos_mean=float(ok.mean()),
                    cos_median=float(np.median(ok)), cos_p10=float(np.percentile(ok, 10)),
                    cos_p90=float(np.percentile(ok, 90)), negative_frac=float((ok < 0).mean()),
                    norm_ratio_median=med, conflict=bool(ok.mean() < 0 and (ok < 0).mean() > 0.5),
                    imbalance=bool(med >= 10 or med <= 0.1))
        summary["rows"].append(item)
        print(f"{pos:9s} {pair:9s} cos mean {item['cos_mean']:+.4f} median {item['cos_median']:+.4f} "
              f"neg {item['negative_frac']:.0%} ratio {med:.3f} conflict {item['conflict']} "
              f"imbalance {item['imbalance']}", flush=True)
    print("batches", summary["batches_sha256"][:16])
    json.dump(summary, open(os.path.join(args.out, f"{args.model}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
