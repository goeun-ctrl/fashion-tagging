"""Unit tests for redesign B pieces (CPU, no data needed):  python tests/test_segb.py"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from fashion_tagging.segb.data import group_targets, part_targets, frac  # noqa: E402
from fashion_tagging.segb.losses import group_weights, region_ce, seg_bce, seg_ce, seg_dice, tag_loss  # noqa: E402
from fashion_tagging.segb.model import GlobalHead, SegB, class_probs, masked_avgmax, ratio_topk, valid_cells  # noqa: E402
from fashion_tagging.segb.spec import CLASS_TO_GROUP, GROUP_SIZES, GROUPS, N_SEG  # noqa: E402


class T(unittest.TestCase):
    def test_spec(self):
        self.assertEqual(N_SEG, 31)
        self.assertEqual(CLASS_TO_GROUP[1], (0, 2))
        self.assertEqual(CLASS_TO_GROUP[23], (2, 4))

    def test_ratio_topk_ignores_padding_and_uses_min_k(self):
        p = torch.zeros(1, 27, 4, 4)
        p[0, 0, 0, 0] = 1.0                       # one hot cell
        p[0, 0, 3, 3] = 1.0                       # padded cell (outside the real 8x8 px = 2x2 cells)
        valid = valid_cells(torch.tensor([[8, 8]]), 4, 4)
        self.assertEqual(int(valid.sum()), 4)
        r = ratio_topk(p, valid, torch.full((27,), 0.5), min_k=1)
        self.assertAlmostEqual(float(r[0, 0]), 0.5)          # k = round(0.5 * 4) = 2 -> (1 + 0) / 2
        r = ratio_topk(p, valid, torch.full((27,), 0.0), min_k=4)
        self.assertAlmostEqual(float(r[0, 0]), 0.25)         # k = min_k 4 -> 1 / 4

    def test_group_targets_soft_and_ignore(self):
        g = np.zeros((4, 4, 8), np.uint8)
        g[0, :, :2] = 2                            # top covers half of the first cell
        g[3, :, 4:] = 255                          # unknown second cell in accessories
        t, v = group_targets(g)
        self.assertEqual(t.shape, (N_SEG, 1, 2))
        self.assertAlmostEqual(float(t[2, 0, 0]), 0.5)       # group 0, class index 2 (top)
        self.assertAlmostEqual(float(t[0, 0, 0]), 0.5)       # none
        self.assertTrue(v[0, 0, 0] and not v[3, 0, 1])

    def test_part_and_frac(self):
        parts = np.zeros((4, 4), np.uint8); parts[:2] = 1
        self.assertAlmostEqual(float(part_targets(parts)[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(frac(np.ones((2, 2), bool))[0, 0]), 0.25)   # padded to 4x4

    def test_losses_ignore_invalid_cells(self):
        seg = torch.randn(2, N_SEG, 3, 3, requires_grad=True)
        _, logp = class_probs(seg)
        t = torch.zeros(2, N_SEG, 3, 3)
        s = 0
        for n in GROUP_SIZES:
            t[:, s] = 1.0; s += n
        v = torch.zeros(2, 4, 3, 3, dtype=torch.bool); v[0] = True
        gw = group_weights(torch.ones(27))
        l1 = seg_ce(logp, t, v, gw, torch.ones(2))
        t2 = t.clone(); t2[1] = 0; t2[1, 1] = 1                 # change only the invalid image
        self.assertAlmostEqual(float(l1), float(seg_ce(logp, t2, v, gw, torch.ones(2))), places=6)
        l1.backward()
        self.assertTrue(torch.isfinite(seg.grad).all())
        self.assertEqual(float(seg_dice(logp, t, v, torch.ones(2))), 0.0)   # no class present -> 0

    def test_region_ce(self):
        """region = soft target >= thr, >= min_cells; mean logits over garment classes; only `use` images."""
        h = w = 8
        seg = torch.zeros(2, N_SEG, h, w, requires_grad=True)
        t = torch.zeros(2, N_SEG, h, w)
        sh, top = 1 + GROUPS[0].index(0), 1 + GROUPS[0].index(1)        # shirt / top channels (group 0 starts at 0)
        t[:, sh, :4, :] = 1.0                                           # 32-cell shirt region
        t[:, top, 4:5, :2] = 1.0                                        # 2-cell top region (< min_cells)
        t[:, top, 6:, :] = 0.4                                          # boundary-like cells (< thr)
        cw = torch.ones(27)
        use = torch.tensor([True, False])
        l = region_ce(seg, t, use, [0], cw, 0.5, 16)
        n = GROUP_SIZES[0] - 1
        self.assertAlmostEqual(float(l), float(torch.log(torch.tensor(float(n)))), places=5)   # uniform logits
        with torch.no_grad():                                           # shirt logits high in half the region,
            seg[0, sh, :2, :] = 10.0                                    # top high in the other half -> split
            seg[0, top, 2:4, :] = 10.0
        split = float(region_ce(seg, t, use, [0], cw, 0.5, 16))
        with torch.no_grad():
            seg[0, top, 2:4, :] = 0.0; seg[0, sh, 2:4, :] = 10.0        # whole region says shirt
        self.assertLess(float(region_ce(seg, t, use, [0], cw, 0.5, 16)), split)
        t2 = t.clone(); t2[1, sh] = 0; t2[1, top, :, :] = 1.0           # change only the unused image
        self.assertAlmostEqual(float(region_ce(seg, t2, use, [0], cw, 0.5, 16)),
                               float(region_ce(seg, t, use, [0], cw, 0.5, 16)), places=6)
        self.assertEqual(float(region_ce(seg, t, torch.tensor([False, False]), [0], cw)), 0.0)
        region_ce(seg, t, use, [0, 1], cw).backward()
        self.assertTrue(torch.isfinite(seg.grad).all())
        self.assertEqual(float(seg.grad[1].abs().sum()), 0.0)           # no gradient into the unused image

    def test_tag_loss_unknown_and_teacher(self):
        p = torch.full((2, 27), 0.3)
        y = torch.full((2, 27), -1.0); y[0, 0] = 1
        soft = torch.full((2, 27), float("nan"))
        l = tag_loss(p, y, soft, torch.ones(27), 0.5)
        self.assertAlmostEqual(float(l), -np.log(0.3), places=4)          # only the one known label counts
        soft[1] = 0.3
        l2 = tag_loss(p, y, soft, torch.ones(27), 0.5)
        self.assertTrue(float(l2) > 0)

    def test_sigmoid_activation(self):
        seg = torch.randn(2, N_SEG, 5, 6)
        probs, logp = class_probs(seg, "sigmoid")
        s = 0
        for g, n in zip(GROUPS, GROUP_SIZES):
            self.assertTrue(torch.allclose(probs[:, g], torch.sigmoid(seg[:, s + 1:s + n]), atol=1e-6))
            s += n
        seg2 = seg.clone()
        seg2[:, 1] += 5.0                                       # raising one class leaves the others alone
        p2 = class_probs(seg2, "sigmoid")[0]
        self.assertTrue(torch.allclose(p2[:, GROUPS[0][1:]], probs[:, GROUPS[0][1:]]))
        self.assertTrue((p2[:, GROUPS[0][0]] > probs[:, GROUPS[0][0]]).all())

    def test_seg_bce(self):
        t = torch.zeros(1, N_SEG, 2, 2)
        s = 0
        for n in GROUP_SIZES:
            t[:, s] = 1.0                                       # every cell "none"
            s += n
        t[:, 0, 0, 0], t[:, 2, 0, 0] = 0.0, 1.0                 # one cell of the second class of group 0
        v = torch.ones(1, 4, 2, 2, dtype=torch.bool)
        gw = group_weights(torch.full((27,), 3.0))
        seg = torch.zeros(1, N_SEG, 2, 2, requires_grad=True)
        loss = seg_bce(seg, t, v, gw, torch.ones(1))
        want, s = 0.0, 0
        for gi, n in enumerate(GROUP_SIZES):                    # logits 0 -> BCE log 2 per class; weights 1 or 3
            w = 4 + (2 if gi == 0 else 0)
            want += (n - 1) * np.log(2) * w
        self.assertAlmostEqual(loss.item(), want / 16, places=5)   # mean over 4 groups x 4 valid cells
        loss.backward()
        none = np.cumsum([0] + GROUP_SIZES[:-1])
        self.assertEqual(float(seg.grad[:, list(none)].abs().sum()), 0.0)
        self.assertLess(seg.grad[0, 2, 0, 0].item(), 0)         # push the true class up

    def test_masked_avgmax_ignores_padding(self):
        f = torch.randn(2, 5, 4, 6)
        sizes = torch.tensor([[64, 96], [40, 50]])                  # 2nd image: ceil(40/16)=3 rows, ceil(50/16)=4 cols
        a = masked_avgmax(f, sizes, 16)
        self.assertTrue(torch.allclose(a[0], 0.5 * (f[0].mean((1, 2)) + f[0].amax((1, 2))), atol=1e-6))
        r = f[1, :, :3, :4]
        self.assertTrue(torch.allclose(a[1], 0.5 * (r.mean((1, 2)) + r.amax((1, 2))), atol=1e-6))
        f2 = f.clone(); f2[1, :, 3:, :] = 99; f2[1, :, :, 4:] = -99   # change only padded cells
        self.assertTrue(torch.equal(masked_avgmax(f2, sizes, 16), a))

    def test_global_head(self):
        h = GlobalHead([384, 768])
        self.assertEqual(sum(p.numel() for p in h.parameters()), 33435)
        maps = [torch.randn(2, 384, 4, 6), torch.randn(2, 768, 2, 3)]
        self.assertEqual(tuple(h(maps, torch.tensor([[64, 96], [40, 50]]), (64, 96)).shape), (2, 27))

    def test_global_head_leaves_map_unchanged(self):
        """global_head off = no new parameters; on = same decoder init, same map outputs, same RNG state."""
        def build(g):
            torch.manual_seed(0)
            m = SegB(pretrained=False, drop_path=0.0, global_head=g).eval()
            return m, torch.rand(3)
        (m0, r0), (m1, r1) = build(False), build(True)
        self.assertTrue(torch.equal(r0, r1))
        n0, n1 = (sum(p.numel() for p in m.parameters()) for m in (m0, m1))
        self.assertEqual((n0, n1), (37052038, 37085473))
        self.assertEqual(len(m1.head_parameters()) - len(m0.head_parameters()), 4)
        x, sizes = torch.randn(1, 3, 128, 160), torch.tensor([[100, 150]])
        with torch.no_grad():
            o0, o1 = m0(x, sizes), m1(x, sizes)
        self.assertNotIn("global", o0)
        for k in ("tags", "seg", "part"):
            self.assertTrue(torch.equal(o0[k], o1[k]), k)
        self.assertEqual(tuple(o1["global"].shape), (1, 27))

    def test_seg_kernel3(self):
        """3x3 garment head: only that layer changes (same other weights and RNG state, same bias start)."""
        def build(k):
            torch.manual_seed(0)
            m = SegB(pretrained=False, drop_path=0.0, seg_kernel=k).eval()
            return m, torch.rand(3)
        (m1, r1), (m3, r3) = build(1), build(3)
        self.assertTrue(torch.equal(r1, r3))
        self.assertEqual(sum(p.numel() for p in m3.parameters()), 37115526)
        s1, s3 = m1.state_dict(), m3.state_dict()
        self.assertEqual([k for k in s1 if s1[k].shape != s3[k].shape or not torch.equal(s1[k], s3[k])], ["seg.weight"])
        self.assertEqual(tuple(s3["seg.weight"].shape), (N_SEG, 256, 3, 3))
        x, sizes = torch.randn(1, 3, 128, 160), torch.tensor([[100, 150]])
        with torch.no_grad():
            o1, o3 = m1(x, sizes), m3(x, sizes)
        self.assertEqual(o1["seg"].shape, o3["seg"].shape)
        self.assertTrue(torch.equal(o1["part"], o3["part"]))
        self.assertIn(m3.seg.weight, set(m3.head_parameters()))

    def test_grad_norm_log(self):
        """returned norm = norm before clipping; the clipped flag matches what clip_grad_norm_ did."""
        import tempfile
        from train_segb import GradNormLog
        glog = GradNormLog(os.path.join(tempfile.mkdtemp(), "g.csv"), 1.0)
        for upd, g in ((1, [0.3, 0.4]), (2, [3.0, 4.0])):
            p = torch.nn.Parameter(torch.zeros(2)); p.grad = torch.tensor(g)
            n = float(torch.nn.utils.clip_grad_norm_([p], 1.0))
            self.assertAlmostEqual(n, float(np.linalg.norm(g)), places=5)
            glog.add(1, upd, n, False)
            self.assertEqual(glog.rows[-1][3], int(not torch.equal(p.grad, torch.tensor(g))))
        glog.add(1, 2, float("inf"), True)                    # AMP overflow: listed, not in the statistics
        s = glog.epoch_stats(1)
        self.assertEqual((s["grad_updates"], s["grad_clipped"], s["grad_skipped"]), (2, 1, 1))
        self.assertAlmostEqual(s["grad_clip_rate"], 0.5)
        self.assertAlmostEqual(s["grad_norm_max"], 5.0, places=5)
        self.assertAlmostEqual(s["grad_norm_median"], 2.75, places=5)
        self.assertEqual(glog.epoch_stats(2)["grad_updates"], 0)
        glog.write()
        with open(glog.path) as f:
            self.assertEqual(len(f.read().strip().splitlines()), 4)

    def test_save_checkpoints(self):
        """default writes only best.pt / last.pt; with a raw model the *_raw.pt files follow the same epochs."""
        import tempfile
        from train_segb import save_checkpoints
        ema, raw = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        d = tempfile.mkdtemp()
        save_checkpoints(d, {"model": ema.state_dict(), "epoch": 1}, None, True)
        self.assertEqual(sorted(os.listdir(d)), ["best.pt", "last.pt"])
        d = tempfile.mkdtemp()
        load = lambda f: torch.load(os.path.join(d, f), weights_only=False)
        save_checkpoints(d, {"model": ema.state_dict(), "epoch": 1}, raw, True)
        save_checkpoints(d, {"model": ema.state_dict(), "epoch": 2}, raw, False)
        self.assertEqual(sorted(os.listdir(d)), ["best.pt", "best_raw.pt", "last.pt", "last_raw.pt"])
        for suffix, m in (("", ema), ("_raw", raw)):
            self.assertEqual((load(f"best{suffix}.pt")["epoch"], load(f"last{suffix}.pt")["epoch"]), (1, 2))
            self.assertTrue(torch.equal(load(f"best{suffix}.pt")["model"]["weight"], m.weight))

    def test_loc_cache_validation(self):
        """a cache is reused only with identical metadata; metadata-less caches are ignored and left untouched."""
        import tempfile
        import diag_segb as dg
        d = tempfile.mkdtemp()
        data = os.path.join(d, "data")
        for sub_ in ("val/images", "diag_masks/val"):
            os.makedirs(os.path.join(data, sub_))
        def put(path, content):
            with open(path, "wb") as f:
                f.write(content)
        ck, img, msk = os.path.join(d, "best.pt"), os.path.join(data, "val/images/a.jpg"), \
            os.path.join(data, "diag_masks/val/a.jpg.npz")
        put(ck, b"w1"); put(img, b"i1"); put(msk, b"m1")
        args = dict(kind="segb", ckpt=ck, ratio=[0.001] * 27, min_k=4, resize={"test_short": 800},
                    padding="tight", data=data, split="val", names=["a.jpg"], code="c1", cam=None)
        meta = lambda **kw: dg.loc_meta(**dict(args, **kw))
        legacy = os.path.join(d, "loc_val.npz")
        np.savez_compressed(legacy, filenames=["a.jpg"], hit=np.zeros((1, 27)), mass=np.zeros((1, 27)))
        before = dg.sha_files([legacy])
        self.assertIsNone(dg.load_loc_cache(d, meta()))
        dg.save_loc_cache(d, meta(), {"device": "cpu"}, hit=np.ones((1, 27)), mass=np.ones((1, 27)))
        self.assertEqual(float(dg.load_loc_cache(d, meta())["hit"][0, 0]), 1.0)
        for kw in ({"ratio": [0.002] * 27}, {"min_k": 8}, {"resize": {"test_short": 640}}, {"padding": "canvas"},
                   {"code": "c2"}, {"cam": {"stages": 1}}, {"kind": "cnn_gradcam"}):
            self.assertIsNone(dg.load_loc_cache(d, meta(**kw)), kw)
        for path, new, old in ((ck, b"w2", b"w1"), (img, b"i2", b"i1"), (msk, b"m2", b"m1")):
            put(path, new)
            self.assertIsNone(dg.load_loc_cache(d, meta()), path)
            put(path, old)
        self.assertIsNotNone(dg.load_loc_cache(d, meta()))
        real = dg.decoder_info
        self.assertEqual(sorted(real()), ["jpeg_library", "jpeg_version", "pillow"])
        try:                                        # another Pillow / JPEG library -> not reused
            for k, v in (("pillow", "0.0"), ("jpeg_library", "other"), ("jpeg_version", "0")):
                dg.decoder_info = lambda k=k, v=v: dict(real(), **{k: v})
                self.assertIsNone(dg.load_loc_cache(d, meta()), k)
        finally:
            dg.decoder_info = real
        self.assertIsNotNone(dg.load_loc_cache(d, meta()))
        self.assertIn("torch", dg.environment("cpu", "fp32"))
        self.assertEqual(dg.sha_files([legacy]), before)


if __name__ == "__main__":
    unittest.main()
