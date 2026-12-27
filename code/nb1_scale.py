"""Study 1 - scale-up: same detectors (D3, D4, public, used as released), 2000+ images,
3 conditions (original, WhatsApp-like, reshared 3 times). Bootstrap 95% CIs, per-generator and by release date.
Data: ComplexDataLab/OpenFakeTiny core (test split first; train split topped up, excluding study-5 calibration images)."""
import io, os, json, random, csv, time
import numpy as np
OUT = "/kaggle/working/study1" if os.path.isdir("/kaggle") else "/content/study1"
os.makedirs(OUT, exist_ok=True)
N_REAL, N_FAKE = 800, 1200
def log(m): print(time.strftime("%H:%M:%S ") + m, flush=True)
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



COND = {"original": lambda im: im, "whatsapp_like_1600_q75": lambda im: jpeg(im, 1600, 75), "reshared_3_times": reshare_chain}
def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))



def load_dets():
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"; log("device " + dev)
    dets = {}
    for name, rid, fw in [("D3", "haywoodsloan/ai-image-detector-deploy", ("artificial",)),
                          ("D4", "Ateeqq/ai-vs-human-image-detector", ("ai",))]:
        proc = AutoImageProcessor.from_pretrained(rid)
        mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(dev)
        if dev == "cuda": mdl = mdl.half()
        idx = [int(i) for i, l in mdl.config.id2label.items() if l.lower() in fw][0]
        def f(ims, proc=proc, mdl=mdl, idx=idx):
            with torch.no_grad():
                x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
                if dev == "cuda": x = x.half()
                return torch.softmax(mdl(pixel_values=x).logits.float(), 1)[:, idx].cpu().numpy().tolist()
        dets[name] = f
    return dets

def boot(y, s, fn, B=1000):
    y = np.asarray(y); s = np.asarray(s); r = np.random.RandomState(0); v = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y)); v.append(fn(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])

def stats(y, s):
    y = np.asarray(y); s = np.asarray(s)
    fa = lambda yy, ss: float(np.mean(ss[yy == 1] >= .5)); ra = lambda yy, ss: float(np.mean(ss[yy == 0] < .5))
    return dict(real=ra(y, s), fake=fa(y, s), auc=auc(y, s), fake_ci=boot(y, s, fa).tolist(), auc_ci=boot(y, s, auc, 300).tolist())

def run():
    from datasets import load_dataset
    dets = load_dets()
    ts = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="test")
    tr = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="train")
    def ids(ds):
        lab = ds.remove_columns(["image"])["label"]
        return [i for i, l in enumerate(lab) if l == "real"], [i for i, l in enumerate(lab) if l == "fake"]
    tr_r, tr_f = ids(ts)
    rr, rf = ids(tr); g = random.Random(7); g.shuffle(rr); g.shuffle(rf)
    rr, rf = rr[300:], rf[450:]  # skip study-5 calibration images
    real = [("test", i) for i in tr_r] + [("train", i) for i in rr]
    fake = [("test", i) for i in tr_f] + [("train", i) for i in rf]
    random.Random(42).shuffle(real); random.Random(42).shuffle(fake)
    pick = real[:N_REAL] + fake[:N_FAKE]; random.Random(42).shuffle(pick)
    log(f"{len(pick)} images: {min(N_REAL, len(real))} real / {min(N_FAKE, len(fake))} fake; test split has {len(tr_r)} real {len(tr_f)} fake")
    rows = []; B = 16
    for b in range(0, len(pick), B):
        batch = pick[b:b + B]; exs = [(ts if sp == "test" else tr)[i] for sp, i in batch]
        imgs = [e["image"].convert("RGB") for e in exs]
        rs = [{"split": sp, "idx": i, "label": e["label"], "model": e["model"], "release_date": e["release_date"]} for (sp, i), e in zip(batch, exs)]
        for c, p in COND.items():
            ims = [p(im) for im in imgs]
            for d, f in dets.items():
                for r, s in zip(rs, f(ims)): r[f"{d}|{c}"] = s
        rows += rs
        if len(rows) % 400 < B: log(f"{len(rows)}/{len(pick)}")
    with open(f"{OUT}/predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    y = [1 if r["label"] == "fake" else 0 for r in rows]
    L = [f"# Study 1 - {len(rows)} images ({sum(y)} fake, {len(y)-sum(y)} real, {len({r['model'] for r in rows if r['label']=='fake'})} generators)", "",
         "| Detector | Condition | Real ok | Fake caught [95% CI] | AUC [95% CI] |", "|---|---|---|---|---|"]
    for d in dets:
        for c in COND:
            S = stats(y, [r[f"{d}|{c}"] for r in rows])
            L.append(f"| {d} | {c} | {S['real']:.1%} | {S['fake']:.1%} [{S['fake_ci'][0]:.1%}-{S['fake_ci'][1]:.1%}] | {S['auc']:.3f} [{S['auc_ci'][0]:.3f}-{S['auc_ci'][1]:.3f}] |")
    L += ["", "## Fake caught by generator release date (original / reshared 3x)", "", "| Released | n | D3 orig | D3 reshare | D4 orig | D4 reshare |", "|---|---|---|---|---|---|"]
    def bucket(r):
        dt = str(r.get("release_date") or "")
        return "unknown" if len(dt) < 4 else ("before 2024" if dt[:4] < "2024" else dt[:4])
    for bk in sorted({bucket(r) for r in rows if r["label"] == "fake"}):
        rr_ = [r for r in rows if r["label"] == "fake" and bucket(r) == bk]
        cell = lambda k: f"{np.mean([r[k] >= .5 for r in rr_]):.0%}"
        L.append(f"| {bk} | {len(rr_)} | {cell('D3|original')} | {cell('D3|reshared_3_times')} | {cell('D4|original')} | {cell('D4|reshared_3_times')} |")
    L += ["", "## By generator (original files)", "", "| Generator | Released | n | D3 | D4 |", "|---|---|---|---|---|"]
    for gname in sorted({r["model"] for r in rows if r["label"] == "fake"}):
        rr_ = [r for r in rows if r["model"] == gname]
        L.append(f"| {gname} | {rr_[0].get('release_date') or '?'} | {len(rr_)} | {np.mean([r['D3|original'] >= .5 for r in rr_]):.0%} | {np.mean([r['D4|original'] >= .5 for r in rr_]):.0%} |")
    md = "\n".join(L); open(f"{OUT}/summary.md", "w").write(md); print(md)

run()
