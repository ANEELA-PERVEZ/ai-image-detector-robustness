"""Study 6 - where do the detectors look? Occlusion-sensitivity maps (model-agnostic, Grad-CAM-like)
for D3 (haywoodsloan/ai-image-detector-deploy) and D4 (Ateeqq/ai-vs-human-image-detector), on the same 500-image set.
For selected images: fake caught on original but missed after 3 reshares; fake missed always; real images.
Also: how far the 'evidence' map changes after resharing (correlation original vs reshared)."""
import io, os, json, random, time
import numpy as np
OUT = "/kaggle/working/study6" if os.path.isdir("/kaggle") else "/content/study6"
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

def run():
    import torch
    from PIL import Image
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(os.cpu_count() or 4)
    ds, pick = pick500()
    D = {}
    for name, rid, fw in [("D3", "haywoodsloan/ai-image-detector-deploy", ("artificial",)), ("D4", "Ateeqq/ai-vs-human-image-detector", ("ai",))]:
        proc = AutoImageProcessor.from_pretrained(rid); mdl = AutoModelForImageClassification.from_pretrained(rid).eval().to(dev)
        idx = [int(i) for i, l in mdl.config.id2label.items() if l.lower() in fw][0]
        D[name] = (proc, mdl, idx)
    def score(name, ims):
        proc, mdl, idx = D[name]; out = []
        for b in range(0, len(ims), 32):
            with torch.no_grad():
                x = proc(images=ims[b:b + 32], return_tensors="pt")["pixel_values"].to(dev)
                out += torch.softmax(mdl(pixel_values=x).logits.float(), 1)[:, idx].cpu().numpy().tolist()
        return np.array(out)
    def occl(name, im, g=7):
        im = im.resize((224, 224), Image.BICUBIC); a = np.asarray(im).copy(); base = score(name, [im])[0]
        ims = []; ps = 224 // g
        for i in range(g):
            for j in range(g):
                b = a.copy(); b[i*ps:(i+1)*ps, j*ps:(j+1)*ps] = b[i*ps:(i+1)*ps, j*ps:(j+1)*ps].mean(axis=(0, 1)); ims.append(Image.fromarray(b))
        s = score(name, ims); return (base - s).reshape(g, g), base, im
    imgs = {i: ds[i]["image"].convert("RGB") for i in pick}
    lab = {i: ds[i]["label"] for i in pick}
    log("scoring all 500 for selection")
    o = {n: score(n, [imgs[i] for i in pick]) for n in D}
    rs_imgs = {i: reshare_chain(imgs[i]) for i in pick}
    r = {n: score(n, [rs_imgs[i] for i in pick]) for n in D}
    groups = {}
    for n in D:
        flip = [i for k, i in enumerate(pick) if lab[i] == "fake" and o[n][k] >= .5 and r[n][k] < .5]
        miss = [i for k, i in enumerate(pick) if lab[i] == "fake" and o[n][k] < .5 and r[n][k] < .5]
        real = [i for k, i in enumerate(pick) if lab[i] == "real" and o[n][k] < .5]
        groups[n] = {"caught_then_missed_after_reshare": flip, "always_missed": miss, "real_correct": real}
    L = ["# Study 6 - occlusion-sensitivity maps (7x7 grid, mean-colour occlusion), D3 and D4", ""]
    for n in D:
        L.append(f"## {n}: {len(groups[n]['caught_then_missed_after_reshare'])} fakes flip to 'real' after 3 reshares; {len(groups[n]['always_missed'])} always missed")
        corr = []; centre = []
        for gname, ids in groups[n].items():
            sel = ids[:6]
            if not sel: continue
            fig, ax = plt.subplots(2, len(sel), figsize=(3 * len(sel), 6), squeeze=False)
            for k, i in enumerate(sel):
                m1, b1, im1 = occl(n, imgs[i]); m2, b2, _ = occl(n, rs_imgs[i])
                c = np.corrcoef(m1.ravel(), m2.ravel())[0, 1] if m1.std() > 0 and m2.std() > 0 else float("nan"); corr.append(c)
                w = np.abs(m1); centre.append(w[2:5, 2:5].sum() / (w.sum() + 1e-9))
                for row, (m, b) in enumerate(((m1, b1), (m2, b2))):
                    ax[row, k].imshow(im1); ax[row, k].imshow(np.kron(m, np.ones((32, 32))), cmap="jet", alpha=.45, vmin=-abs(m).max() - 1e-9, vmax=abs(m).max() + 1e-9)
                    ax[row, k].set_title(("orig" if row == 0 else "reshared") + f" p(fake)={b:.2f}", fontsize=8); ax[row, k].axis("off")
            fig.suptitle(f"{n} - {gname}"); fig.tight_layout(); fig.savefig(f"{OUT}/{n}_{gname}.png", dpi=90); plt.close(fig)
        L.append(f"- mean correlation of evidence map, original vs reshared: {np.nanmean(corr):.2f} (n={len(corr)})")
        L.append(f"- share of evidence in the central 3x3 of 7x7 grid (centre = 18% of area): {np.mean(centre):.0%}")
        L.append("")
    open(f"{OUT}/summary.md", "w").write("\n".join(L)); print("\n".join(L))
run()
