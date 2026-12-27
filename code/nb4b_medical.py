"""Study 4b - medical (square centre-crop, 512x512 both classes) images. Do public AI-image detectors (built for natural photos, used as released) flag
AI-generated chest X-rays? Real: hf-vision/chest-xray-pneumonia (test split). Fake: chimbiwide/synthetic-chest-xray-pneumonia
(Stable Diffusion 2.1 + DreamBooth trained on the same real dataset). 300 real / 300 fake, half normal half pneumonia.
Format-matched: every image resized to 512 px, grayscale->RGB, re-saved JPEG q95, so file format/size cannot give it away.
Conditions: format-matched, + WhatsApp-like, + reshared 3x. Extra: small logistic head on frozen D3/D4 features, 5-fold CV."""
import io, os, json, random, csv, time
import numpy as np
OUT = "/kaggle/working/study4b" if os.path.isdir("/kaggle") else "/content/study4b"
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


def norm(im):
    from PIL import Image
    im = im.convert("L").convert("RGB"); w, h = im.size; m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((512, 512), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=95); b.seek(0); return Image.open(b).convert("RGB")
COND = {"format_matched": lambda im: im, "whatsapp_like_1600_q75": lambda im: jpeg(im, 1600, 75), "reshared_3_times": reshare_chain}

def take(ds, n_per_class, seed):
    lab = ds.remove_columns(["image"])["label"]; out = []
    for c in sorted(set(lab)):
        ids = [i for i, l in enumerate(lab) if l == c]; random.Random(seed).shuffle(ids); out += ids[:n_per_class]
    return out

def run():
    import torch
    from datasets import load_dataset, concatenate_datasets
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(os.cpu_count() or 4)
    real = load_dataset("hf-vision/chest-xray-pneumonia", split="test")
    fake = concatenate_datasets([load_dataset("chimbiwide/synthetic-chest-xray-pneumonia", split="test"),
                                 load_dataset("chimbiwide/synthetic-chest-xray-pneumonia", split="train")])
    ri, fi_ = take(real, 150, 42), take(fake, 150, 42)
    raw = [real[i]["image"] for i in ri] + [fake[i]["image"] for i in fi_]
    y = [0] * len(ri) + [1] * len(fi_)
    sizes = {"real": [im.size for im in raw[:len(ri)]][:5], "fake": [im.size for im in raw[len(ri):]][:5]}
    base = [norm(im) for im in raw]
    cimgs = {c: [p(im) for im in base] for c, p in COND.items()}
    log(f"{len(ri)} real / {len(fi_)} fake ready; example sizes {sizes}")
    L = [f"# Study 4b - medical (square centre-crop, 512x512 both classes) (chest X-ray): {len(ri)} real vs {len(fi_)} AI-generated, threshold 0.5", "",
         f"Original sizes (first 5): real {sizes['real']} ; fake {sizes['fake']} - all format-matched to 512 px JPEG q95 before scoring.", "",
         "| Detector | Condition | Real ok | Fake caught | Balanced | AUC |", "|---|---|---|---|---|---|"]
    feats = {}
    for rid in DETS[:2]:
        try:
            proc = AutoImageProcessor.from_pretrained(rid); mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(dev)
            fidx, labs = fake_index(mdl.config.id2label)
            if fidx is None: L.append(f"| {rid} | skipped - label unclear {labs} | | | | |"); continue
            want_feat = rid.startswith("haywoodsloan") or rid.startswith("Ateeqq")
            for c, ims in cimgs.items():
                s = []; F = []
                for b in range(0, len(ims), 16):
                    with torch.no_grad():
                        x = proc(images=ims[b:b + 16], return_tensors="pt")["pixel_values"].to(dev)
                        o = mdl(pixel_values=x, output_hidden_states=want_feat)
                        s += torch.softmax(o.logits.float(), 1)[:, fidx].cpu().numpy().tolist()
                        if want_feat and c == "format_matched":
                            h = o.hidden_states[-1].float()
                            F.append((h.mean(1) if h.dim() == 3 else h.mean((2, 3))).cpu().numpy())
                if F: feats[rid] = np.vstack(F)
                yy = np.array(y); ss = np.array(s)
                ra = float(np.mean(ss[yy == 0] < .5)); fa = float(np.mean(ss[yy == 1] >= .5))
                L.append(f"| {rid} | {c} | {ra:.1%} | {fa:.1%} | {(ra + fa) / 2:.1%} | {auc(y, s):.3f} |"); log(L[-1])
            del mdl
        except Exception as e:
            log(f"fail {rid}: {e!r}"); L.append(f"| {rid} | failed: {type(e).__name__} | | | | |")
        open(f"{OUT}/summary.md", "w").write("\n".join(L))
    L += ["", "## Small logistic head on frozen features (5-fold cross-validation, format-matched images)", ""]
    for rid, F in feats.items():
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)), F, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        yy = np.array(y); ra = float(np.mean(p[yy == 0] < .5)); fa = float(np.mean(p[yy == 1] >= .5))
        L.append(f"- {rid}: real ok {ra:.1%}, fake caught {fa:.1%}, AUC {auc(y, p):.3f}")
    open(f"{OUT}/summary.md", "w").write("\n".join(L)); print("\n".join(L))
run()
