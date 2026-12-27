"""Study 7 - compression-aware fine-tuning of a public AI-image detector.
Detector D3 = haywoodsloan/ai-image-detector-deploy (SwinV2-L, 256 px). Studies 1-6 used it exactly as released.
Here it is fine-tuned for the first time. Variants:
  late_cons  - last 4 transformer blocks (2 of stage 3, 2 of stage 4) + patch merging + final norm + classifier trained,
               all earlier layers frozen; loss = cross-entropy on a light and a heavy view + KL consistency term
  full_cons  - all layers trained (GPU only), same loss
  full_plain - all layers trained (GPU only), cross-entropy only (no consistency term)
Training data: OpenFakeTiny 'core' VALIDATION split (never used in studies 1-6); 85% train, 15% holdout.
The holdout (original + 3x-reshared copies) is used to pick the epoch, calibrate thresholds and pick the
primary variant - test sets are never used for any choice.
Tests: (1) the same 500 images (seed 42) as studies 2, 3, 5 - 4 conditions
       (2) OpenFakeTiny 'reddit' config - in-the-wild images and video frames posted on Reddit (real platform processing)
       (3) chest X-ray real vs synthetic, same 600 images as study 4b - side-effect check on an unseen domain
Released and fine-tuned models score exactly the same pixels. Stratified bootstrap 95% CIs (1,000 resamples),
paired bootstrap for differences, exact McNemar test.
"""
import io, os, json, time, math, random, copy, traceback, csv, contextlib
import numpy as np
from PIL import Image, ImageFilter, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

DRY = os.environ.get("S7_DRY", "0") == "1"
DET = os.environ.get("S7_DET", "haywoodsloan/ai-image-detector-deploy")
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
OUT = ("/kaggle/working/study7" if KAGGLE else "/content/study7") + ("_dry" if DRY else "")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
BUDGET_H = 11.3
N_REAL, N_FAKE, SEED = 200, 300, 42
LAMBDA = 1.0
LOGF = open(os.path.join(OUT, "log.txt"), "a")
R = {"config": {}, "train": {}, "thr": {}, "sets": {}, "notes": []}


def log(m):
    s = time.strftime("%H:%M:%S") + " [%6.1f min] " % ((time.time() - T0) / 60) + str(m)
    print(s, flush=True)
    LOGF.write(s + "\n"); LOGF.flush()


def hours_left():
    return BUDGET_H - (time.time() - T0) / 3600


# ---------------- image transforms (identical to studies 3 and 5) ----------------
def jpeg(img, side, q):
    img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, side / max(w, h))
    if s < 1:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def resize(img, f):
    w, h = img.size
    return img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BICUBIC)


def screenshot_like(img):
    w, h = img.size
    sc = 1170 / w
    im = img.resize((1170, max(1, int(h * sc))), Image.BILINEAR)
    canvas = Image.new("RGB", (1170, im.size[1] + 400), (255, 255, 255))
    canvas.paste(im, (0, 200))
    b = io.BytesIO(); canvas.save(b, "PNG"); b.seek(0)
    return jpeg(Image.open(b).convert("RGB"), 1600, 75)


def reshare_chain(img):
    return jpeg(jpeg(jpeg(img, 4096, 90), 1600, 75), 1280, 60)


def xray_norm(im):
    im = im.convert("L").convert("RGB"); w, h = im.size; m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((512, 512), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=95); b.seek(0)
    return Image.open(b).convert("RGB")


CONDS = {
    "original": lambda im: im,
    "format_matched": lambda im: im,
    "whatsapp_like_1600_q75": lambda im: jpeg(im, 1600, 75),
    "screenshot_then_whatsapp": screenshot_like,
    "reshared_3_times": reshare_chain,
}


# ---------------- randomized training views (never the exact fixed test pipelines) ----------------
def cap(img, side=2048):
    w, h = img.size
    s = side / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else img


def light_view(img, r):
    out = img if r.random() < 0.5 else jpeg(img, 4096, r.randint(85, 97))
    return out.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < 0.5 else out


def heavy_view(img, r):
    p = r.random()
    w, h = img.size
    if p < 0.30:  # one upload: random size and quality
        out = jpeg(img, r.choice([720, 1080, 1280, 1600, 2048]), r.randint(50, 92))
    elif p < 0.55:  # forwarded 2-4 times
        out, side = img, r.choice([2048, 1600, 1280])
        for _ in range(r.randint(2, 4)):
            out = jpeg(out, side, r.randint(45, 90))
            side = max(480, int(side * r.choice([1.0, 0.85, 0.75])))
    elif p < 0.72:  # phone screenshot, then messenger
        W = r.choice([720, 1080, 1170, 1284, 1440])
        im = img.resize((W, max(1, int(h * W / w))), r.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
        top, bot = r.randint(0, 300), r.randint(0, 500)
        col = r.choice([(255, 255, 255), (0, 0, 0), (18, 18, 18), (240, 242, 245)])
        canvas = Image.new("RGB", (W, im.size[1] + top + bot), col)
        canvas.paste(im, (0, top))
        b = io.BytesIO(); canvas.save(b, "PNG"); b.seek(0)
        out = jpeg(Image.open(b).convert("RGB"), r.choice([1280, 1600, 2048]), r.randint(60, 88))
    elif p < 0.87:  # crop to a platform aspect ratio, resize, compress
        ar = r.choice([1.0, 0.8, 1.25, 0.5625, 1.7778]); a = r.uniform(0.5, 1.0)
        cw = max(16, min(w, int(math.sqrt(a * w * h * ar)))); ch = max(16, min(h, int(cw / ar)))
        l = r.randint(0, max(0, w - cw)); t = r.randint(0, max(0, h - ch))
        out = jpeg(img.crop((l, t, l + cw, t + ch)), r.choice([1080, 1350, 1600]), r.randint(62, 92))
    else:  # downscale, optional mild blur, compress
        out = resize(img, r.uniform(0.3, 0.8))
        if r.random() < 0.5:
            out = out.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.0)))
        out = jpeg(out, 4096, r.randint(60, 92))
    return out.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < 0.5 else out


class TwoView:
    """Map-style dataset: (light view, heavy view, label 1=fake). Plain class, DataLoader accepts it."""

    def __init__(self, ds, items, proc):
        self.ds, self.items, self.proc = ds, items, proc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        for attempt in range(5):
            i, y = self.items[(k + attempt) % len(self.items)]
            try:
                img = cap(self.ds[i]["image"].convert("RGB"), 2048)
                v1, v2 = light_view(img, random), heavy_view(img, random)
                x = self.proc(images=[v1, v2], return_tensors="np")["pixel_values"].astype(np.float32)
                return x[0], x[1], y
            except Exception as e:
                print("bad training image", i, e, flush=True)
        raise RuntimeError("5 bad images in a row")


def _winit(wid):
    import torch
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s); np.random.seed(s % (2 ** 32))


# ---------------- metrics ----------------
def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(y, s, thr):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    ra = float(np.mean(s[y == 0] < thr)) if np.any(y == 0) else float("nan")
    fa = float(np.mean(s[y == 1] >= thr)) if np.any(y == 1) else float("nan")
    return dict(real_acc=ra, fake_acc=fa, bal=(ra + fa) / 2, auc=auc(y, s))


def best_thr(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    cands = np.unique(np.round(s, 4))
    if len(cands) > 400:
        cands = np.unique(np.quantile(s, np.linspace(0, 1, 401)))
    best = (-1.0, 0.5)
    for t in cands:
        m = metrics(y, s, t)["bal"]
        if m > best[0]:
            best = (m, float(t))
    return best[1]


def boot(y, S, thr, B=1000, seed=0):
    """Stratified bootstrap. S: model -> scores. Returns per-model CIs and paired CIs of (model - base)."""
    rng = np.random.default_rng(seed); y = np.asarray(y)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    A = {m: np.asarray(s, dtype=float) for m, s in S.items()}
    st = {m: {"fake": [], "real": [], "bal": [], "auc": []} for m in A}
    df = {m: {"bal": [], "auc": [], "fake": []} for m in A if m != "base"}
    for _ in range(B):
        ix = np.concatenate([rng.choice(pos, len(pos)) if len(pos) else pos, rng.choice(neg, len(neg)) if len(neg) else neg])
        yy = y[ix]; cur = {}
        for m, s in A.items():
            mt = metrics(yy, s[ix], thr[m]); cur[m] = mt
            st[m]["fake"].append(mt["fake_acc"]); st[m]["real"].append(mt["real_acc"])
            st[m]["bal"].append(mt["bal"]); st[m]["auc"].append(mt["auc"])
        if "base" in cur:
            for m in df:
                for k, kk in (("bal", "bal"), ("auc", "auc"), ("fake", "fake_acc")):
                    df[m][k].append(cur[m][kk] - cur["base"][kk])
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return ({m: {k: ci(v) for k, v in d.items()} for m, d in st.items()},
            {m: {k: ci(v) for k, v in d.items()} for m, d in df.items()})


def mcnemar(y, sa, ta, sb, tb):
    y = np.asarray(y).astype(int)
    ca = (np.asarray(sa) >= ta).astype(int) == y
    cb = (np.asarray(sb) >= tb).astype(int) == y
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb)); n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, float(min(1.0, p))


# ---------------- data selection ----------------
def select_test500(labels, models):
    """Exactly the selection of studies 2, 3 and 5 (seed 42)."""
    idx_real = [i for i, l in enumerate(labels) if l == "real"]
    idx_fake = [i for i, l in enumerate(labels) if l == "fake"]
    random.Random(SEED).shuffle(idx_real)
    byg = {}
    for i in idx_fake:
        byg.setdefault(models[i], []).append(i)
    for v in byg.values():
        random.Random(SEED).shuffle(v)
    pick_f = []
    while len(pick_f) < min(N_FAKE, len(idx_fake)):
        for g in sorted(byg):
            if byg[g] and len(pick_f) < N_FAKE:
                pick_f.append(byg[g].pop())
    test = idx_real[:N_REAL] + pick_f
    random.Random(SEED).shuffle(test)
    return test


def split_val(labels, frac=0.15, seed=11):
    tr, ho = [], []
    for c in ("real", "fake"):
        ids = [i for i, l in enumerate(labels) if l == c]
        random.Random(seed).shuffle(ids)
        k = int(round(len(ids) * frac))
        ho += [(i, int(c == "fake")) for i in ids[:k]]
        tr += [(i, int(c == "fake")) for i in ids[k:]]
    random.Random(seed).shuffle(tr); random.Random(seed).shuffle(ho)
    return tr, ho


def take(ds, n_per_class, seed):
    """Same as study 4b."""
    lab = ds.remove_columns(["image"])["label"]; out = []
    for c in sorted(set(lab)):
        ids = [i for i, l in enumerate(lab) if l == c]
        random.Random(seed).shuffle(ids)
        out += ids[:n_per_class]
    return out


# ---------------- model helpers ----------------
def fake_index(id2label):
    labs = {int(k): str(v).lower() for k, v in id2label.items()}
    for words in (("artificial", "ai", "fake"), ("generated", "synthetic", "ai-generated", "ai_generated")):
        c = [k for k, v in labs.items() if v in words]
        if len(c) == 1:
            return c[0]
    r = [k for k, v in labs.items() if ("real" in v or "human" in v or v == "hum")]
    if len(labs) == 2 and len(r) == 1:
        return [k for k in labs if k != r[0]][0]
    raise ValueError("cannot find fake label in %s" % labs)


def select_trainable(model, K):
    """K=None: all layers. Else: last K transformer blocks + merging between them + final norms + classifier."""
    if K is None:
        for p in model.parameters():
            p.requires_grad = True
        return [model]
    for p in model.parameters():
        p.requires_grad = False
    mods = []
    mt = model.config.model_type
    if mt in ("swinv2", "swin"):
        stages = model.base_model.encoder.layers
        blocks = [(si, b) for si, st in enumerate(stages) for b in st.blocks]
        chosen = blocks[-K:]
        mods += [b for _, b in chosen]
        for si in range(chosen[0][0], len(stages)):
            ds_ = getattr(stages[si], "downsample", None)
            if ds_ is not None:
                mods.append(ds_)
        mods.append(model.base_model.layernorm)
    else:
        vm = getattr(model, "vision_model", None) or model.base_model
        enc = vm.encoder
        layers = enc.layers if hasattr(enc, "layers") else enc.layer
        mods += list(layers[-K:])
        for nm in ("post_layernorm", "layernorm"):
            m = getattr(vm, nm, None)
            if m is not None:
                mods.append(m)
    mods.append(model.classifier)
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True
    return mods


def score_many(models, x, dev, idx, bs):
    import torch
    out = {k: [] for k in models}
    with torch.no_grad():
        for s in range(0, x.shape[0], bs):
            xb = x[s:s + bs].to(dev).float()
            for k, m in models.items():
                out[k] += torch.softmax(m(pixel_values=xb).logits.float(), 1)[:, idx].cpu().tolist()
    return out


def px(proc, imgs):
    return proc(images=[im.convert("RGB") for im in imgs], return_tensors="pt")["pixel_values"]


# ---------------- reporting ----------------
def pct(v):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else "%.1f%%" % (100 * v)


def ci_s(c):
    return "[%.1f-%.1f]" % (100 * c[0], 100 * c[1])


def write_summary():
    L = ["# Study 7 - compression-aware fine-tuning of detector D3 (%s)" % DET, ""]
    c = R["config"]
    L += ["Device: %s | train images: %s | holdout: %s | primary variant (picked on holdout): **%s**" % (
        c.get("gpu"), c.get("n_train"), c.get("n_holdout"), R.get("primary", "-")), ""]
    if R["train"]:
        L += ["## Training (holdout = 15% of OpenFakeTiny validation split, original + 3x reshared)", "",
              "| Variant | Trained weights | Epoch | Loss | Holdout AUC orig | Holdout AUC reshared | Holdout bal. (cal) | thr |",
              "|---|---|---|---|---|---|---|---|"]
        for v, d in R["train"].items():
            for h in d.get("hist", []):
                L.append("| %s | %s | %d%s | %.3f | %.3f | %.3f | %s | %.3f |" % (
                    v, d.get("trained_frac", "-"), h["epoch"], " (best)" if h["epoch"] == d.get("best_epoch") else "",
                    h["loss"], h["ho_auc_orig"], h["ho_auc_reshare"], pct(h["ho_bal_cal"]), h["thr"]))
        L += ["", "Baseline holdout: " + json.dumps(R.get("base_holdout", {})), ""]
    for sname, sd in R["sets"].items():
        L += ["## Test: %s (%d real / %d fake)" % (sname, sd["n_real"], sd["n_fake"]), ""]
        for cond, cd in sd["conds"].items():
            L += ["### %s" % cond, "", "| Model | Threshold | Real ok | Fake caught [95% CI] | Balanced [95% CI] | AUC [95% CI] |",
                  "|---|---|---|---|---|---|"]
            for m, md in cd["models"].items():
                for tk in ("t05", "tcal"):
                    r_ = md[tk]
                    L.append("| %s | %s | %s | %s %s | %s %s | %.3f [%.3f-%.3f] |" % (
                        m, "0.5" if tk == "t05" else "cal %.3f" % R["thr"][m], pct(r_["real_acc"]), pct(r_["fake_acc"]),
                        ci_s(r_["ci"]["fake"]), pct(r_["bal"]), ci_s(r_["ci"]["bal"]), r_["auc"], r_["ci"]["auc"][0], r_["ci"]["auc"][1]))
            if cd.get("paired"):
                L += ["", "| Fine-tuned vs released | Δ fake caught (cal) [95% CI] | Δ balanced (cal) [95% CI] | Δ AUC [95% CI] | McNemar b/c, p (cal) |",
                      "|---|---|---|---|---|"]
                for m, pd_ in cd["paired"].items():
                    L.append("| %s | %+.1f pts [%+.1f, %+.1f] | %+.1f pts [%+.1f, %+.1f] | %+.3f [%+.3f, %+.3f] | %d/%d, p=%.3g |" % (
                        m, 100 * pd_["d_fake"], 100 * pd_["ci"]["fake"][0], 100 * pd_["ci"]["fake"][1],
                        100 * pd_["d_bal"], 100 * pd_["ci"]["bal"][0], 100 * pd_["ci"]["bal"][1],
                        pd_["d_auc"], pd_["ci"]["auc"][0], pd_["ci"]["auc"][1], pd_["mc"][0], pd_["mc"][1], pd_["mc"][2]))
            L.append("")
        if sd.get("breakdown"):
            L += ["Breakdown (calibrated thresholds):", "", "| Group | n real | n fake | Model | Real ok | Fake caught | AUC |", "|---|---|---|---|---|---|---|"]
            for row in sd["breakdown"]:
                L.append("| %s | %d | %d | %s | %s | %s | %s |" % (row["group"], row["n_real"], row["n_fake"], row["model"],
                                                               pct(row["real_acc"]), pct(row["fake_acc"]),
                                                               "-" if math.isnan(row["auc"]) else "%.3f" % row["auc"]))
            L.append("")
    if R["notes"]:
        L += ["## Notes", ""] + ["- " + n for n in R["notes"]]
    L += ["", "Honesty: D3 is a public pretrained detector; only the fine-tuning (this study) and the small logistic heads of studies 4/5 "
              "involve training. Choices (epoch, threshold, primary variant) use the holdout only, never a test set."]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L))
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)


def report_set(sname, Y, S, conds, models, meta=None, group_key=None):
    y = np.asarray(Y)
    sd = {"n_real": int(np.sum(y == 0)), "n_fake": int(np.sum(y == 1)), "conds": {}}
    for cond in conds:
        Sc = {m: S[(cond, m)] for m in models}
        cd = {"models": {}, "paired": {}}
        ci05, _ = boot(y, Sc, {m: 0.5 for m in models}, B=1000, seed=1)
        cical, pci = boot(y, Sc, {m: R["thr"][m] for m in models}, B=1000, seed=2)
        for m in models:
            cd["models"][m] = {"t05": dict(metrics(y, Sc[m], 0.5), ci=ci05[m]),
                               "tcal": dict(metrics(y, Sc[m], R["thr"][m]), ci=cical[m])}
        for m in models:
            if m == "base":
                continue
            mb_, mm_ = cd["models"]["base"]["tcal"], cd["models"][m]["tcal"]
            cd["paired"][m] = {"d_fake": mm_["fake_acc"] - mb_["fake_acc"], "d_bal": mm_["bal"] - mb_["bal"],
                               "d_auc": mm_["auc"] - mb_["auc"], "ci": pci[m],
                               "mc": mcnemar(y, Sc["base"], R["thr"]["base"], Sc[m], R["thr"][m])}
        sd["conds"][cond] = cd
    if meta is not None and group_key:
        rows = []
        groups = sorted(set(str(mm.get(group_key)) for mm in meta))
        for g in groups:
            ix = np.array([str(mm.get(group_key)) == g for mm in meta])
            if ix.sum() < 5:
                continue
            for m in ["base", R.get("primary")]:
                if m not in models:
                    continue
                s = np.asarray(S[(conds[0], m)])[ix]; yy = y[ix]
                mt = metrics(yy, s, R["thr"][m])
                rows.append(dict(group="%s=%s" % (group_key, g), n_real=int(np.sum(yy == 0)), n_fake=int(np.sum(yy == 1)),
                                 model=m, **mt))
        sd["breakdown"] = rows
    R["sets"][sname] = sd
    write_summary()


def save_preds(fname, Y, S, conds, models, meta):
    with open(os.path.join(OUT, fname), "w", newline="") as f:
        w = csv.writer(f)
        keys = sorted(set(k for mm in meta for k in mm))
        cols = ["%s|%s" % (c, m) for c in conds for m in models]
        w.writerow(keys + ["label"] + cols)
        for k in range(len(Y)):
            w.writerow([meta[k].get(kk, "") for kk in keys] + ["fake" if Y[k] == 1 else "real"] +
                       ["%.6f" % S[(c, m)][k] for c in conds for m in models])


def eval_set(name, n, get_img, get_meta, conds, models, proc, dev, idx, bs, label_of):
    S = {(c, m): [] for c in conds for m in models}; Y = []; M = []
    t = time.time(); chunk = 16
    for s0 in range(0, n, chunk):
        imgs = []
        for k in range(s0, min(n, s0 + chunk)):
            try:
                im = get_img(k).convert("RGB")
            except Exception as e:
                log("skip %s %d: %s" % (name, k, e)); continue
            imgs.append(im); Y.append(label_of(k)); M.append(get_meta(k))
        if not imgs:
            continue
        for c in conds:
            x = px(proc, [CONDS[c](im) for im in imgs])
            sc = score_many(models, x, dev, idx, bs)
            for m in models:
                S[(c, m)] += sc[m]
        if (s0 // chunk) % 10 == 0:
            el = time.time() - t; done = min(n, s0 + chunk)
            log("%s %d/%d (%.1f min, eta %.1f min)" % (name, done, n, el / 60, el / done * (n - done) / 60))
    return Y, S, M


# ---------------- training ----------------
def train_variant(V, base, proc, idx, tr_items, val_ds, ho_x, ho_y, dev, amp, workers, bs):
    import torch
    import torch.nn.functional as F
    model = copy.deepcopy(base).to(dev)
    mods = select_trainable(model, V["K"])
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    nall = sum(p.numel() for p in model.parameters())
    head_ids = {id(p) for p in model.classifier.parameters()}
    bb = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    hd = list(model.classifier.parameters())
    opt = torch.optim.AdamW([{"params": bb, "lr": V["lr_bb"]}, {"params": hd, "lr": V["lr_hd"]}], weight_decay=0.05)
    dl = torch.utils.data.DataLoader(TwoView(val_ds, tr_items, proc), batch_size=V["mb"], shuffle=True, num_workers=workers,
                                     drop_last=True, worker_init_fn=_winit, pin_memory=(dev == "cuda"),
                                     persistent_workers=workers > 0)
    spe = max(1, len(dl) // V["accum"]); total = spe * V["epochs"]; warm = max(1, int(0.08 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    ys = np.array([y for _, y in tr_items]); n1 = int(ys.sum()); n0 = len(ys) - n1
    w = torch.zeros(2); w[idx] = len(ys) / (2 * max(1, n1)); w[1 - idx] = len(ys) / (2 * max(1, n0)); w = w.to(dev)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    actx = (lambda: torch.autocast(device_type="cuda", dtype=torch.float16)) if amp else contextlib.nullcontext
    params = [p for g in opt.param_groups for p in g["params"]]
    info = {"trained_params": int(ntr), "all_params": int(nall), "trained_frac": "%.0f%%" % (100 * ntr / nall), "hist": [],
            "K": V["K"], "cons": V["cons"], "epochs_planned": V["epochs"], "lr_bb": V["lr_bb"], "lr_hd": V["lr_hd"],
            "batch": V["mb"] * V["accum"]}
    log("%s: training %d of %d weights (%s); %d steps/epoch" % (V["name"], ntr, nall, info["trained_frac"], spe))
    best = (-1.0, None, 0); N = len(ho_y); yy2 = np.concatenate([ho_y, ho_y])
    for ep in range(1, V["epochs"] + 1):
        model.eval()
        for m in mods:
            m.train()
        tl = 0.0; tn = 0; tc = 0; t_ep = time.time(); opt.zero_grad(set_to_none=True)
        for it, (x1, x2, y) in enumerate(dl):
            x = torch.cat([x1, x2]).to(dev, non_blocking=True).float(); y = y.to(dev).long()
            tgt = torch.where(y == 1, torch.full_like(y, idx), torch.full_like(y, 1 - idx)); tgt2 = torch.cat([tgt, tgt])
            with actx():
                lo = model(pixel_values=x).logits
            lo = lo.float(); l1, l2 = lo[:len(y)], lo[len(y):]
            loss = F.cross_entropy(lo, tgt2, weight=w, label_smoothing=0.05)
            if V["cons"]:
                loss = loss + LAMBDA * F.kl_div(F.log_softmax(l2, 1), F.softmax(l1, 1).detach(), reduction="batchmean")
            if not torch.isfinite(loss):
                log("non-finite loss, batch skipped"); opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss / V["accum"]).backward()
            if (it + 1) % V["accum"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            tl += float(loss.detach()) * len(y); tn += len(y); tc += int((lo.argmax(1) == tgt2).sum())
            if it % 25 == 0:
                log("%s ep %d it %d/%d loss %.4f lr %.2e" % (V["name"], ep, it, len(dl), float(loss.detach()), opt.param_groups[0]["lr"]))
            if hours_left() < V.get("reserve_h", 2.5):
                log("time guard: stopping epoch early"); break
        model.eval()
        s = np.asarray(score_many({"m": model}, ho_x, dev, idx, bs)["m"])
        a0, a1 = auc(ho_y, s[:N]), auc(ho_y, s[N:]); thr = best_thr(yy2, s); mt = metrics(yy2, s, thr)
        h = dict(epoch=ep, loss=tl / max(1, tn), train_acc=tc / max(1, 2 * tn), ho_auc_orig=a0, ho_auc_reshare=a1,
                 ho_bal_cal=mt["bal"], thr=thr, minutes=(time.time() - t_ep) / 60)
        info["hist"].append(h)
        log("%s epoch %d: %s" % (V["name"], ep, json.dumps(h)))
        crit = (a0 + a1) / 2
        if crit > best[0]:
            best = (crit, {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}, ep)
        if hours_left() < V.get("reserve_h", 2.5):
            log("time guard: no more epochs"); break
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best[1]:
                p.copy_(best[1][n].to(dev))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    s = np.asarray(score_many({"m": model}, ho_x, dev, idx, bs)["m"])
    info.update(best_epoch=best[2], ho_crit=best[0], thr=best_thr(yy2, s), trained_names=sorted(best[1].keys()))
    del opt, dl
    if dev == "cuda":
        torch.cuda.empty_cache()
    return model, info


# ---------------- main ----------------
def run():
    import torch
    import transformers
    from datasets import load_dataset, concatenate_datasets
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    amp = dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 7
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu x%d" % (os.cpu_count() or 0)
    workers = 0 if DRY else (4 if dev == "cuda" else 1)
    bs = 32 if dev == "cuda" else 8
    if DRY:
        VARIANTS = [dict(name="late_cons", K=4, cons=True, epochs=1, lr_bb=3e-5, lr_hd=1e-4, mb=2, accum=1, reserve_h=0),
                    dict(name="full_plain", K=None, cons=False, epochs=1, lr_bb=1e-5, lr_hd=5e-5, mb=2, accum=1, reserve_h=0)]
    elif dev == "cuda":
        fmb, fac = (8, 2) if amp else (4, 4)
        VARIANTS = [dict(name="late_cons", K=4, cons=True, epochs=6, lr_bb=3e-5, lr_hd=1e-4, mb=16, accum=1),
                    dict(name="full_cons", K=None, cons=True, epochs=5, lr_bb=1e-5, lr_hd=5e-5, mb=fmb, accum=fac),
                    dict(name="full_plain", K=None, cons=False, epochs=5, lr_bb=1e-5, lr_hd=5e-5, mb=fmb, accum=fac)]
    else:
        VARIANTS = [dict(name="late_cons", K=4, cons=True, epochs=3, lr_bb=3e-5, lr_hd=1e-4, mb=8, accum=2)]
    R["config"] = dict(detector=DET, gpu=gpu, amp=amp, dry=DRY, torch=torch.__version__, transformers=transformers.__version__,
                       variants=VARIANTS, lambda_kl=LAMBDA, label_smoothing=0.05, weight_decay=0.05, workers=workers)
    log("device %s amp %s; variants %s" % (gpu, amp, [v["name"] for v in VARIANTS]))

    proc = AutoImageProcessor.from_pretrained(DET)
    base = AutoModelForImageClassification.from_pretrained(DET).to(dev).eval()
    for p in base.parameters():
        p.requires_grad = False
    idx = fake_index(base.config.id2label)
    assert base.config.num_labels == 2
    log("fake label index %d (%s)" % (idx, base.config.id2label))

    # ---- training / holdout data: validation split ----
    val = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="validation")
    vmeta = val.remove_columns(["image"])
    vlab = list(vmeta["label"])
    tr_items, ho_items = split_val(vlab)
    if DRY:
        tr_items = [t for t in tr_items if t[1] == 0][:6] + [t for t in tr_items if t[1] == 1][:6]
        ho_items = [t for t in ho_items if t[1] == 0][:3] + [t for t in ho_items if t[1] == 1][:3]
    R["config"].update(n_train=len(tr_items), n_holdout=len(ho_items),
                       val_counts={l: vlab.count(l) for l in set(vlab)})
    log("validation split %s; train %d / holdout %d" % (R["config"]["val_counts"], len(tr_items), len(ho_items)))
    ho_x0, ho_x1, ho_y = [], [], []
    for i, y in ho_items:
        try:
            im = val[i]["image"].convert("RGB")
        except Exception as e:
            log("skip holdout %d: %s" % (i, e)); continue
        ho_x0.append(px(proc, [im]).half()); ho_x1.append(px(proc, [reshare_chain(im)]).half()); ho_y.append(y)
    ho_x = torch.cat(ho_x0 + ho_x1); ho_y = np.array(ho_y)
    s = np.asarray(score_many({"base": base}, ho_x, dev, idx, bs)["base"]); N = len(ho_y); yy2 = np.concatenate([ho_y, ho_y])
    R["thr"]["base"] = best_thr(yy2, s)
    R["base_holdout"] = dict(auc_orig=auc(ho_y, s[:N]), auc_reshare=auc(ho_y, s[N:]), thr=R["thr"]["base"],
                             bal_cal=metrics(yy2, s, R["thr"]["base"])["bal"])
    log("baseline holdout: %s" % json.dumps(R["base_holdout"]))
    write_summary()

    # ---- fine-tuning ----
    models = {"base": base}
    for V in VARIANTS:
        if hours_left() < 4.0 and not DRY and V["name"] != VARIANTS[0]["name"]:
            R["notes"].append("variant %s skipped: time budget" % V["name"]); continue
        try:
            m, info = train_variant(V, base, proc, idx, tr_items, val, ho_x, ho_y, dev, amp, workers, bs)
            R["train"][V["name"]] = {k: v for k, v in info.items() if k != "trained_names"}
            R["thr"][V["name"]] = info["thr"]
            models[V["name"]] = m
            m._s7_trained = info["trained_names"]
            if dev == "cuda" and len(VARIANTS) > 1:
                m.to("cpu")
        except Exception as e:
            log("variant %s FAILED: %s\n%s" % (V["name"], e, traceback.format_exc()))
            R["notes"].append("variant %s failed: %s" % (V["name"], e))
            if dev == "cuda":
                torch.cuda.empty_cache()
        write_summary()
    ft = [k for k in models if k != "base"]
    if ft:
        R["primary"] = max(ft, key=lambda k: R["train"][k]["ho_crit"])
        R["notes"].append("primary variant %s chosen by mean holdout AUC (original, 3x reshared)" % R["primary"])
    for m in models.values():
        m.to(dev).eval()
    write_summary()

    # save the primary variant's trained weights (fp16)
    try:
        from safetensors.torch import save_file
        if ft:
            pm = models[R["primary"]]; keep = set(pm._s7_trained)
            sd = {n: p.detach().cpu().half().contiguous() for n, p in pm.named_parameters() if n in keep}
            save_file(sd, os.path.join(OUT, "%s_trained_weights_fp16.safetensors" % R["primary"]),
                      metadata={"base_model": DET, "variant": R["primary"], "note": "only the trained tensors; load on top of the base model"})
            log("saved %d tensors of %s" % (len(sd), R["primary"]))
    except Exception as e:
        log("weight save failed: %s" % e)

    # ---- test 1: the 500 images of studies 2/3/5 ----
    try:
        ts = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="test")
        tm = ts.remove_columns(["image"]); tl = list(tm["label"]); tmod = list(tm["model"]); trel = list(tm["release_date"])
        test = select_test500(tl, tmod)
        if DRY:
            test = test[:8]
        conds = ["original", "whatsapp_like_1600_q75", "screenshot_then_whatsapp", "reshared_3_times"]
        Y, S, M = eval_set("test500", len(test), lambda k: ts[test[k]]["image"],
                           lambda k: {"idx": test[k], "model": tmod[test[k]], "release_date": trel[test[k]]},
                           conds, models, proc, dev, idx, bs, lambda k: int(tl[test[k]] == "fake"))
        save_preds("pred_test500.csv", Y, S, conds, list(models), M)
        report_set("OpenFakeTiny test - same 500 images as studies 2/3/5", Y, S, conds, list(models))
    except Exception as e:
        log("test500 FAILED: %s\n%s" % (e, traceback.format_exc())); R["notes"].append("test500 failed: %s" % e)

    # ---- test 2: in-the-wild Reddit images ----
    try:
        rd = load_dataset("ComplexDataLab/OpenFakeTiny", "reddit", split="test")
        rm = rd.remove_columns(["image"]); rl = list(rm["label"]); rty = list(rm["type"]); rrel = list(rm["release_date"])
        keep = [i for i, l in enumerate(rl) if l in ("real", "fake")]
        if DRY:
            keep = [i for i in keep if rl[i] == "real"][:4] + [i for i in keep if rl[i] == "fake"][:4]
        conds = ["original", "whatsapp_like_1600_q75"] if (dev == "cuda" or DRY) else ["original"]
        Y, S, M = eval_set("reddit", len(keep), lambda k: rd[keep[k]]["image"],
                           lambda k: {"idx": keep[k], "type": rty[keep[k]], "month": str(rrel[keep[k]])[:7]},
                           conds, models, proc, dev, idx, bs, lambda k: int(rl[keep[k]] == "fake"))
        save_preds("pred_reddit.csv", Y, S, conds, list(models), M)
        report_set("OpenFakeTiny reddit - in-the-wild images and video frames", Y, S, conds, list(models), meta=M, group_key="type")
    except Exception as e:
        log("reddit FAILED: %s\n%s" % (e, traceback.format_exc())); R["notes"].append("reddit failed: %s" % e)

    # ---- test 3: chest X-ray (study 4b images) ----
    try:
        if hours_left() > 0.7 or DRY:
            real = load_dataset("hf-vision/chest-xray-pneumonia", split="test")
            fake = concatenate_datasets([load_dataset("chimbiwide/synthetic-chest-xray-pneumonia", split="test"),
                                         load_dataset("chimbiwide/synthetic-chest-xray-pneumonia", split="train")])
            ri, fi = take(real, 150, 42), take(fake, 150, 42)
            if DRY:
                ri, fi = ri[:3], fi[:3]
            items = [(real, i, 0) for i in ri] + [(fake, i, 1) for i in fi]
            conds = ["format_matched", "reshared_3_times"] if (dev == "cuda" or DRY) else ["format_matched"]
            Y, S, M = eval_set("xray", len(items), lambda k: xray_norm(items[k][0][items[k][1]]["image"]),
                               lambda k: {"idx": items[k][1], "source": "real" if items[k][2] == 0 else "synthetic"},
                               conds, models, proc, dev, idx, bs, lambda k: items[k][2])
            save_preds("pred_xray.csv", Y, S, conds, list(models), M)
            report_set("Chest X-ray real vs synthetic (study 4b images, unseen domain)", Y, S, conds, list(models))
        else:
            R["notes"].append("x-ray test skipped: time budget")
    except Exception as e:
        log("xray FAILED: %s\n%s" % (e, traceback.format_exc())); R["notes"].append("xray failed: %s" % e)

    R["config"]["minutes_total"] = (time.time() - T0) / 60
    write_summary()
    log("ALL DONE in %.1f min" % ((time.time() - T0) / 60))


try:
    run()
except Exception as e:
    log("FATAL %s\n%s" % (e, traceback.format_exc()))
    R["notes"].append("fatal: %s" % e)
    write_summary()
