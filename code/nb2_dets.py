"""Study 2 - more public detectors (all used as released, no retraining), same 500 images (seed 42) as studies 1/3/5.
Conditions: original, WhatsApp-like (1600px q75), reshared 3 times."""
import io, os, json, random, csv, time
import numpy as np
OUT = "/kaggle/working/study2" if os.path.isdir("/kaggle") else "/content/study2"
os.makedirs(OUT, exist_ok=True)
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


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))



def pick500():
    from datasets import load_dataset
    ds = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="test")
    meta = ds.remove_columns(["image"])
    idx_real = [i for i, l in enumerate(meta["label"]) if l == "real"]
    idx_fake = [i for i, l in enumerate(meta["label"]) if l == "fake"]
    random.Random(42).shuffle(idx_real)
    byg = {}
    for i in idx_fake: byg.setdefault(meta[i]["model"], []).append(i)
    for v in byg.values(): random.Random(42).shuffle(v)
    pf = []
    while len(pf) < min(300, len(idx_fake)):
        for g in sorted(byg):
            if byg[g] and len(pf) < 300: pf.append(byg[g].pop())
    p = idx_real[:200] + pf; random.Random(42).shuffle(p)
    return ds, p

COND = {"original": lambda im: im, "whatsapp_like_1600_q75": lambda im: jpeg(im, 1600, 75), "reshared_3_times": reshare_chain}
DETS = ["haywoodsloan/ai-image-detector-deploy", "Ateeqq/ai-vs-human-image-detector", "umm-maybe/AI-image-detector",
        "Organika/sdxl-detector", "dima806/ai_vs_real_image_detection", "Nahrawy/AIorNot",
        "prithivMLmods/Deep-Fake-Detector-v2-Model", "Smogy/SMOGY-Ai-images-detector"]
FAKE_WORDS = ("artificial", "ai", "fake", "deepfake", "sd", "generated", "synthetic", "machine")
REAL_WORDS = ("human", "real", "realism", "natural", "authentic")

def fake_index(id2label):
    labs = {int(k): str(v).lower() for k, v in id2label.items()}
    f = [k for k, v in labs.items() if any(w == v or w in v.replace("-", " ").split() or v.startswith(w) for w in FAKE_WORDS) and not any(r in v for r in REAL_WORDS)]
    if len(f) == 1: return f[0], labs
    r = [k for k, v in labs.items() if any(w in v for w in REAL_WORDS)]
    if len(labs) == 2 and len(r) == 1: return [k for k in labs if k != r[0]][0], labs
    return None, labs

def run():
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(os.cpu_count() or 4)
    ds, pick = pick500()
    imgs = [ds[i]["image"].convert("RGB") for i in pick]
    meta = [{"idx": i, "label": ds[i]["label"], "model": ds[i]["model"]} for i in pick]
    y = [1 if m["label"] == "fake" else 0 for m in meta]
    cond_imgs = {c: [p(im) for im in imgs] for c, p in COND.items()}
    log("images ready")
    L = ["# Study 2 - 8 public detectors, 500 images (200 real / 300 fake), threshold 0.5", "",
         "| Detector | Labels (fake index) | Condition | Real ok | Fake caught | Balanced | AUC |", "|---|---|---|---|---|---|---|"]
    rows = [dict(m) for m in meta]
    for rid in DETS:
        try:
            proc = AutoImageProcessor.from_pretrained(rid)
            mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(dev)
            fi, labs = fake_index(mdl.config.id2label)
            if fi is None: log(f"skip {rid}: cannot tell fake label {labs}"); L.append(f"| {rid} | {labs} | skipped - label unclear | | | | |"); continue
            for c, ims in cond_imgs.items():
                s = []
                for b in range(0, len(ims), 16):
                    with torch.no_grad():
                        x = proc(images=ims[b:b + 16], return_tensors="pt")["pixel_values"].to(dev)
                        s += torch.softmax(mdl(pixel_values=x).logits.float(), 1)[:, fi].cpu().numpy().tolist()
                for r, v in zip(rows, s): r[f"{rid}|{c}"] = v
                yy = np.array(y); ss = np.array(s)
                ra = float(np.mean(ss[yy == 0] < .5)); fa = float(np.mean(ss[yy == 1] >= .5))
                L.append(f"| {rid} | {labs} ({fi}) | {c} | {ra:.1%} | {fa:.1%} | {(ra + fa) / 2:.1%} | {auc(y, s):.3f} |")
                log(L[-1])
            del mdl
        except Exception as e:
            log(f"fail {rid}: {e!r}"); L.append(f"| {rid} | | failed to load: {type(e).__name__} | | | | |")
        open(f"{OUT}/summary.md", "w").write("\n".join(L))
    with open(f"{OUT}/predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    print("\n".join(L))
run()
