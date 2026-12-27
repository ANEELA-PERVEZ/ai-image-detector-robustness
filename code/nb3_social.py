"""Study 3 – realistic social-media processing (simulations, not real platform files). Same 500 images (seed 42) as study 1. Detectors D3, D4.

Generalisation study: do public AI-image / deepfake detectors still work on images
from newer generators and after WhatsApp-style compression?

Detectors (all public, used as released, no retraining):
  D1  aneela-pervez/My-Deepfake-Models  Deepfake_Hybrid_SOTA.pth  (image model used in the
      DEEP-FAKE-DETECTOR Space; ResNet-18 + Transformer, face-manipulation detector)
  D2  umm-maybe/AI-image-detector              (Swin, 2022)
  D3  haywoodsloan/ai-image-detector-deploy    (SwinV2)
  D4  Ateeqq/ai-vs-human-image-detector        (SigLIP)
Data: ComplexDataLab/OpenFakeTiny, core/test (real photos + images from many generators,
      with generator name and release date).
Conditions: original file; "WhatsApp-like" = longest side <= 1600 px + JPEG quality 75
      (a simulation of WhatsApp's standard-quality recompression, not real WhatsApp files);
      "strong" = longest side <= 1024 px + JPEG quality 50.
"""
import io, os, json, time, random, threading, traceback, csv
import numpy as np

OUT = "/content/study3"
os.makedirs(OUT, exist_ok=True)
STATE = {"status": "starting", "done": 0, "total": 0, "log": []}
N_REAL, N_FAKE, SEED = 200, 300, 42


def log(m):
    STATE["log"].append(time.strftime("%H:%M:%S ") + m)
    STATE["log"] = STATE["log"][-40:]
    print(m, flush=True)


def jpeg(img, side, q):
    img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, side / max(w, h))
    if s < 1:
        from PIL import Image
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    b.seek(0)
    from PIL import Image
    return Image.open(b).convert("RGB")


def resize(img, f):
    from PIL import Image
    w, h = img.size
    return img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BICUBIC)


def center_crop(img, frac):
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    l, t = (w - cw) // 2, (h - ch) // 2
    return img.crop((l, t, l + cw, t + ch))


def insta_like(img):
    # crop to 4:5 portrait, width 1080, JPEG q80 (simulation of Instagram feed upload)
    w, h = img.size
    tw = min(w, int(h * 4 / 5)); th = int(tw * 5 / 4)
    if th > h: th = h; tw = int(th * 4 / 5)
    l, t = (w - tw) // 2, (h - th) // 2
    im = img.crop((l, t, l + tw, t + th))
    from PIL import Image
    im = im.resize((1080, 1350), Image.BICUBIC)
    return jpeg(im, 1350, 80)


def screenshot_like(img):
    # image shown on a phone (1170 px wide), screenshot saved as PNG, then sent on WhatsApp
    from PIL import Image
    w, h = img.size
    sc = 1170 / w
    im = img.resize((1170, max(1, int(h * sc))), Image.BILINEAR)
    canvas = Image.new("RGB", (1170, im.size[1] + 400), (255, 255, 255))
    canvas.paste(im, (0, 200))
    b = io.BytesIO(); canvas.save(b, "PNG"); b.seek(0)
    return jpeg(Image.open(b).convert("RGB"), 1600, 75)


def reshare_chain(img):
    # forwarded three times: q90 -> q75 (1600) -> q60 (1280)
    return jpeg(jpeg(jpeg(img, 4096, 90), 1600, 75), 1280, 60)


TRANSFORMS = {
    "original": lambda im: im,
    "whatsapp_like_1600_q75": lambda im: jpeg(im, 1600, 75),
    "facebook_like_2048_q71": lambda im: jpeg(im, 2048, 71),
    "instagram_like_4x5_1080_q80": insta_like,
    "center_crop_70pct": lambda im: center_crop(im, 0.7),
    "downscale_50pct": lambda im: resize(im, 0.5),
    "screenshot_then_whatsapp": screenshot_like,
    "reshared_3_times": reshare_chain,
}


def load_detectors():
    import torch, torch.nn as nn, torchvision.models as tvm, torchvision.transforms as T
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    
    dets = {}
    global DEV
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    log('device ' + DEV)

    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()
            r = tvm.resnet18(weights=None)
            self.cnn_extractor = nn.Sequential(*list(r.children())[:-2])
            el = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=1024, dropout=0.3, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(el, num_layers=2)
            self.classifier = nn.Sequential(nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 2))

        def forward(self, x):
            x = self.cnn_extractor(x)
            b, c, h, w = x.shape
            x = x.view(b, c, h * w).permute(0, 2, 1)
            return self.classifier(self.transformer_encoder(x).mean(dim=1))

    if False:
        p = hf_hub_download("aneela-pervez/My-Deepfake-Models", "Deepfake_Hybrid_SOTA.pth")
        sd = torch.load(p, map_location="cpu", weights_only=False)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        m = Hybrid(); m.load_state_dict(sd); m.eval().to(DEV)
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        def d1(img, m=m, tf=tf):
            with torch.no_grad():
                pr = torch.softmax(m(tf(img).unsqueeze(0).to(DEV))[0], 0)
            return float(pr[0])  # index 0 = "Fake (Deepfake)" in the original app
        dets["D1"] = d1

    for name, rid, fake_words in [
        ("D3 haywoodsloan/ai-image-detector-deploy", "haywoodsloan/ai-image-detector-deploy", ("artificial",)),
        ("D4 Ateeqq/ai-vs-human-image-detector", "Ateeqq/ai-vs-human-image-detector", ("ai",)),
    ]:
        try:
            proc = AutoImageProcessor.from_pretrained(rid)
            mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(DEV)
            idx = [int(i) for i, l in mdl.config.id2label.items() if l.lower() in fake_words][0]

            def f(img, proc=proc, mdl=mdl, idx=idx):
                with torch.no_grad():
                    lo = mdl(**{k: v.to(DEV) for k, v in proc(images=img, return_tensors="pt").items()}).logits[0]
                return float(torch.softmax(lo, 0)[idx])
            dets[name] = f
            log(name + " loaded")
        except Exception as e:
            log(name + " failed: %r" % e)
    return dets


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summarise(rows, dets, conds):
    lines = ["# Results (live)", "", f"Images scored: {len(rows)}", ""]
    if not rows:
        return "\n".join(lines), {}
    S = {}
    lines += ["## Overall (threshold 0.5)", "", "| Detector | Condition | Real correctly real | Fake correctly fake | Balanced acc. | AUC |", "|---|---|---|---|---|---|"]
    for d in dets:
        for c in conds:
            k = f"{d}|{c}"
            rr = [r for r in rows if k in r]
            y = [1 if r["label"] == "fake" else 0 for r in rr]
            s = [r[k] for r in rr]
            real = [x < 0.5 for x, t in zip(s, y) if t == 0]
            fake = [x >= 0.5 for x, t in zip(s, y) if t == 1]
            tr = np.mean(real) if real else float("nan")
            tf_ = np.mean(fake) if fake else float("nan")
            a = auc(y, s)
            S[k] = dict(real_acc=tr, fake_acc=tf_, bal=(tr + tf_) / 2, auc=a, n=len(rr))
            lines.append(f"| {d} | {c} | {tr:.1%} | {tf_:.1%} | {(tr + tf_) / 2:.1%} | {a:.3f} |")
    gens = sorted({r["model"] for r in rows if r["label"] == "fake"})
    lines += ["", "## Fake images caught, by generator (original files, threshold 0.5)", "",
              "| Generator | Released | n | " + " | ".join(d.split(" ")[0] for d in dets) + " |",
              "|---|---|---|" + "---|" * len(dets)]
    for g in gens:
        rr = [r for r in rows if r["model"] == g]
        cells = []
        for d in dets:
            k = f"{d}|original"
            v = [r[k] >= 0.5 for r in rr if k in r]
            cells.append(f"{np.mean(v):.0%}" if v else "–")
        lines.append(f"| {g} | {rr[0].get('release_date') or '?'} | {len(rr)} | " + " | ".join(cells) + " |")
    return "\n".join(lines), S


def run():
    try:
        from datasets import load_dataset
        STATE["status"] = "loading detectors"
        dets = load_detectors()
        STATE["status"] = "loading data"
        ds = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="test")
        meta = ds.remove_columns(["image"])
        idx_real = [i for i, l in enumerate(meta["label"]) if l == "real"]
        idx_fake = [i for i, l in enumerate(meta["label"]) if l == "fake"]
        random.Random(SEED).shuffle(idx_real)
        # stratified fake sample: round-robin over generators
        byg = {}
        for i in idx_fake:
            byg.setdefault(meta[i]["model"], []).append(i)
        for v in byg.values():
            random.Random(SEED).shuffle(v)
        pick_f = []
        while len(pick_f) < min(N_FAKE, len(idx_fake)):
            for g in sorted(byg):
                if byg[g] and len(pick_f) < N_FAKE:
                    pick_f.append(byg[g].pop())
        pick = idx_real[:N_REAL] + pick_f
        random.Random(SEED).shuffle(pick)
        conds = TRANSFORMS
        STATE.update(total=len(pick), status="scoring")
        log(f"{len(dets)} detectors, {len(pick)} images ({N_REAL} real / {len(pick_f)} fake from {len(byg)} generators)")
        rows = []
        for n, i in enumerate(pick):
            ex = ds[i]
            img = ex["image"].convert("RGB")
            r = {"idx": i, "label": ex["label"], "model": ex["model"], "type": ex["type"], "release_date": ex["release_date"]}
            for c, p in conds.items():
                im = p(img)
                for d, f in dets.items():
                    try:
                        r[f"{d}|{c}"] = f(im)
                    except Exception as e:
                        log(f"err {d} {i}: {e!r}")
            rows.append(r)
            STATE["done"] = n + 1
            if (n + 1) % 25 == 0 or n + 1 == len(pick):
                md, S = summarise(rows, dets, conds)
                open(f"{OUT}/summary.md", "w").write(md)
                json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
                keys = sorted({k for rr in rows for k in rr})
                with open(f"{OUT}/predictions.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
                log(f"{n + 1}/{len(pick)} scored")
                if (n + 1) % 100 == 0 or n + 1 == len(pick):
                    print("=====PARTIAL=====", json.dumps(S), "=====END=====", flush=True)
            import gc; gc.collect()
        STATE["status"] = "finished"
    except Exception:
        STATE["status"] = "error"
        log(traceback.format_exc()[-1500:])



run()
print(open(OUT + '/summary.md').read())
import zlib as _z, base64 as _b
print('=====CSV=====' + _b.b64encode(_z.compress(open(OUT + '/predictions.csv','rb').read(), 9)).decode() + '=====END=====')
