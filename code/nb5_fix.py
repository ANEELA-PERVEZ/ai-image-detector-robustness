"""Study 5 - simple fixes for compression / resharing (detectors D3, D4 used as released).
Fix A: threshold calibrated on a separate calibration set (incl. compressed copies).
Fix B: test-time recompression - every input re-saved as JPEG q75 (1600 px) before scoring.
Fix C: small logistic-regression head on the FROZEN detector features, trained with JPEG/reshare
       augmentation on images that are NOT in the 500 test images. Detector weights unchanged.
Fix D: same head on D3+D4 features joined (fusion).
Test: the same 500 images (seed 42) as studies 1 and 3.
"""
import io, os, json, time, random, threading, traceback, csv
import numpy as np

OUT = "/kaggle/working/study5" if __import__("os").path.isdir("/kaggle") else "/content/study5"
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



TEST_CONDS = {k: TRANSFORMS[k] for k in ["original", "whatsapp_like_1600_q75", "screenshot_then_whatsapp", "reshared_3_times"]}
AUGS = [TRANSFORMS[k] for k in ["whatsapp_like_1600_q75", "facebook_like_2048_q71", "instagram_like_4x5_1080_q80",
        "downscale_50pct", "screenshot_then_whatsapp", "reshared_3_times"]]
NORM = lambda im: jpeg(im, 1600, 75)
N_CAL_REAL, N_CAL_FAKE = 300, 450

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))



def load_dets():
    import torch, torch.nn as nn
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    global DEV
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    dets = {}
    for name, rid, fw in [("D3", "haywoodsloan/ai-image-detector-deploy", ("artificial",)),
                          ("D4", "Ateeqq/ai-vs-human-image-detector", ("ai",))]:
        proc = AutoImageProcessor.from_pretrained(rid)
        mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(DEV)
        idx = [int(i) for i, l in mdl.config.id2label.items() if l.lower() in fw][0]
        head = mdl.classifier; mdl.classifier = nn.Identity()
        def f(img, proc=proc, mdl=mdl, head=head, idx=idx):
            with torch.no_grad():
                x = {k: v.to(DEV) for k, v in proc(images=img, return_tensors="pt").items()}
                feat = mdl(**x).logits
                if feat.dim() > 2: feat = feat.mean(1)
                p = torch.softmax(head(feat)[0], 0)[idx]
            return float(p), feat[0].float().cpu().numpy()
        dets[name] = f
        log(name + " loaded, device " + DEV)
    return dets


def metrics(y, s, thr):
    y = np.asarray(y); s = np.asarray(s)
    ra = float(np.mean(s[y == 0] < thr)); fa = float(np.mean(s[y == 1] >= thr))
    return dict(real_acc=ra, fake_acc=fa, bal=(ra + fa) / 2, auc=auc(y, s))


def best_thr(y, s):
    best = (0, 0.5)
    for t in np.unique(np.round(s, 4)):
        m = metrics(y, s, t)["bal"]
        if m > best[0]: best = (m, float(t))
    return best[1]


def run():
    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    dets = load_dets()
    ds = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="test")
    meta = ds.remove_columns(["image"])
    idx_real = [i for i, l in enumerate(meta["label"]) if l == "real"]
    idx_fake = [i for i, l in enumerate(meta["label"]) if l == "fake"]
    random.Random(SEED).shuffle(idx_real)
    byg = {}
    for i in idx_fake: byg.setdefault(meta[i]["model"], []).append(i)
    for v in byg.values(): random.Random(SEED).shuffle(v)
    pick_f = []
    while len(pick_f) < min(N_FAKE, len(idx_fake)):
        for g in sorted(byg):
            if byg[g] and len(pick_f) < N_FAKE: pick_f.append(byg[g].pop())
    test = idx_real[:N_REAL] + pick_f
    random.Random(SEED).shuffle(test)
    # calibration / training images: try the train split, else leftover test images (never the 500)
    try:
        dc = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="train"); src_name = "train split"
        mc = dc.remove_columns(["image"]); cr = [i for i, l in enumerate(mc["label"]) if l == "real"]
        cf = [i for i, l in enumerate(mc["label"]) if l == "fake"]
    except Exception:
        dc = ds; src_name = "test split, images outside the 500"
        used = set(test); cr = [i for i in idx_real if i not in used]; cf = [i for v in byg.values() for i in v]
    rnd = random.Random(7); rnd.shuffle(cr); rnd.shuffle(cf)
    cal = [(i, 0) for i in cr[:N_CAL_REAL]] + [(i, 1) for i in cf[:N_CAL_FAKE]]
    rnd.shuffle(cal)
    log(f"calibration set: {len(cal)} images from {src_name}; test: {len(test)} images")
    STATE.update(total=len(cal) + len(test), status="calibration")
    C = {d: {"s": [], "f": [], "y": []} for d in dets}
    for n, (i, y) in enumerate(cal):
        img = dc[i]["image"].convert("RGB")
        for im in (img, rnd.choice(AUGS)(img)):
            for d, f in dets.items():
                s, fe = f(im); C[d]["s"].append(s); C[d]["f"].append(fe); C[d]["y"].append(y)
        STATE["done"] = n + 1
        if (n + 1) % 100 == 0: log(f"cal {n + 1}/{len(cal)}")
    thr = {d: best_thr(C[d]["y"], C[d]["s"]) for d in dets}
    heads = {}
    for d in dets:
        heads[d] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(np.array(C[d]["f"]), C[d]["y"])
    yy = C["D3"]["y"]
    heads["D3+D4"] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(
        np.hstack([np.array(C["D3"]["f"]), np.array(C["D4"]["f"])]), yy)
    log("calibrated thresholds: " + json.dumps(thr))
    R = {}  # key -> list of scores
    Y = []
    STATE["status"] = "testing"
    for n, i in enumerate(test):
        ex = ds[i]; img = ex["image"].convert("RGB"); Y.append(1 if ex["label"] == "fake" else 0)
        for c, p in TEST_CONDS.items():
            im = p(img)
            feats = {}
            for tag, x in (("", im), ("+recompress", NORM(im))):
                for d, f in dets.items():
                    s, fe = f(x)
                    R.setdefault(f"{d}|{c}|raw{tag}", []).append(s)
                    if tag == "": feats[d] = fe
            for d in dets:
                R.setdefault(f"{d}|{c}|head", []).append(float(heads[d].predict_proba(feats[d][None])[0, 1]))
            R.setdefault(f"D3+D4|{c}|head", []).append(float(heads["D3+D4"].predict_proba(np.hstack([feats["D3"], feats["D4"]])[None])[0, 1]))
        STATE["done"] = len(cal) + n + 1
        if (n + 1) % 100 == 0 or n + 1 == len(test):
            out = summary(R, Y, thr, n + 1)
            open(f"{OUT}/summary.md", "w").write(out)
            print("=====PARTIAL=====\n" + out + "\n=====END=====", flush=True)
    STATE["status"] = "finished"


def summary(R, Y, thr, n):
    L = [f"# Study 5 results ({n} test images)", "", "| Method | Condition | Real ok | Fake caught | Balanced | AUC |", "|---|---|---|---|---|---|"]
    for c in TEST_CONDS:
        for d in ("D3", "D4"):
            rows = [("baseline (thr 0.5)", f"{d}|{c}|raw", 0.5),
                    (f"A: calibrated thr {thr[d]:.3f}", f"{d}|{c}|raw", thr[d]),
                    ("B: recompress (thr 0.5)", f"{d}|{c}|raw+recompress", 0.5),
                    ("A+B", f"{d}|{c}|raw+recompress", thr[d]),
                    ("C: aug. head on frozen features", f"{d}|{c}|head", 0.5)]
            for lab, k, t in rows:
                m = metrics(Y[:len(R[k])], R[k], t)
                L.append(f"| {d} {lab} | {c} | {m['real_acc']:.1%} | {m['fake_acc']:.1%} | {m['bal']:.1%} | {m['auc']:.3f} |")
        k = f"D3+D4|{c}|head"; m = metrics(Y[:len(R[k])], R[k], 0.5)
        L.append(f"| D: D3+D4 fused head | {c} | {m['real_acc']:.1%} | {m['fake_acc']:.1%} | {m['bal']:.1%} | {m['auc']:.3f} |")
    return "\n".join(L)


try:
    run()
except Exception:
    STATE["status"] = "error"; print(traceback.format_exc()[-2000:])
