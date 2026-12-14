# ==============================================================================
# GEO-BENFORD ANALİZİ - SUNUM SÜRÜMÜ (yalnızca temel matematik ve istatistik)
# ==============================================================================
# Kullanılan araçlar: logaritma, Pisagor komşuluk gradyanı, aritmetik ortalama,
# standart sapma, Ki-Kare uyum testi, Ortalama Mutlak Sapma (MAD), ROC-AUC, Youden J.
#
# DEĞİŞKEN (keyfi katsayı / üs yok, sınıfa bağlı koşul yok):
#   Z = ln(1 + İndeks),   İndeks = NDVI veya NDBI
#   S = |∇Z| = sqrt( (∂Z/∂x)^2 + (∂Z/∂y)^2 )         (Pisagor komşuluk gradyanı)
#
#   Gerekçe: 1 + NDVI = 2·NIR / (NIR + RED)  =>  Z = ln2 + ln(NIR) - ln(NIR + RED).
#   Yani Z, bantların OR ANLARININ logaritmasıdır ve |∇Z|, komşu pikseller arasındaki
#   ORANSAL (çarpımsal) değişimin büyüklüğüdür. Birimsizdir; ortak bir aydınlanma çarpanından
#   bağımsızdır. Benford yasası, çarpımsal süreçlerle oluşan ve birden fazla büyüklük
#   mertebesine yayılan nicelikler için beklenen bir örüntüdür (ilk basamak log-ölçekte
#   ölçek değişmezliği). Bu değişkenin Benford'a uyacağı bir HİPOTEZDİR; sonuç, aynı formül
#   tüm bloklara uygulanarak ölçülür ve bulunduğu gibi raporlanır.
# ==============================================================================
import csv
import io
import math
import warnings

import ee
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from scipy.stats import chi2 as chi2_dist

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# PARAMETRELER
# ------------------------------------------------------------------------------
PROJECT_ID        = "YOUR_PROJECT_ID"
GRID_SIZE         = 32      # blok kenarı (piksel) = 320 m x 320 m
SPATIAL_STEP      = 2       # 2x2 seyreltme (otokorelasyonu azaltır, ortadan kaldırmaz)
TILE              = 4       # bootstrap karo kenarı (seyreltilmiş piksel) -> blokta 16 karo
N_BOOT            = 200
MIN_OBS           = 3       # piksel başına en az geçerli gözlem (kompozit)
KEEP_WATER        = True    # SCL 6 (su) korunur
SCENE_CLOUD       = 30      # sahne düzeyi ön filtre (piksel maskesi ayrıca uygulanır)
MONTHS            = ("05-01", "09-01")
RES_M             = 10
BUFFER_BLOCKS     = 1       # eğitim/test arası tampon (blok)
PURITY_CANDIDATES = (0.80, 0.75, 0.70, 0.65, 0.60)
MIN_CLASS_BLOCKS  = 10      # Bodrum Batı ve Doğu'nun her birinde, her sınıftan en az blok
FLAG_PCT          = 95      # değişim adayı: doğal bloklar içinde Δ'nın en yüksek %5'i (etiketsiz, önceden sabit)
N_PER_STRATUM     = 25      # göz kontrolü için her gruptan örneklenecek blok
PURITY_CHANGE     = 0.80    # değişim analizinde doğal başlangıç saflığı (önceden sabit)
SEED              = 42

BENFORD  = np.log10(1 + 1 / np.arange(1, 10))
DIGITS   = np.arange(1, 10)
MIN_N    = int(math.ceil(5.0 / BENFORD.min()))   # E_d >= 5 için gereken en az örnek (=110)
WC_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
NATURAL  = (10, 20, 30)
MIN_WC_VALID = 0.50


# ------------------------------------------------------------------------------
# 1. EARTH ENGINE: SABİT WGS84 IZGARASI VE İNDİRME
# ------------------------------------------------------------------------------
def make_grid(lon_min, lat_min, lon_max, lat_max, res_m=RES_M):
    lat_c = 0.5 * (lat_min + lat_max)
    dy = res_m / 111320.0
    dx = res_m / (111320.0 * np.cos(np.radians(lat_c)))
    W = int(round((lon_max - lon_min) / dx))
    H = int(round((lat_max - lat_min) / dy))
    lon_max_a, lat_min_a = lon_min + W * dx, lat_max - H * dy
    return dict(W=W, H=H, transform=[dx, 0, lon_min, 0, -dy, lat_max],
                extent=[lon_min, lon_max_a, lat_min_a, lat_max],
                bounds=(lon_min, lat_min_a, lon_max_a, lat_max))


def s2_composite(roi, year):
    """SCL 4/5/6 korunur; piksel başına en az MIN_OBS geçerli gözlem; medyan kompozit."""
    def mask_scl(img):
        scl = img.select("SCL")
        keep = scl.eq(4).Or(scl.eq(5))
        if KEEP_WATER:
            keep = keep.Or(scl.eq(6))
        return img.resample("bilinear").updateMask(keep)       # B11 (20 m) açıkça bilineer

    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi)
           .filterDate(f"{year}-{MONTHS[0]}", f"{year}-{MONTHS[1]}")
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", SCENE_CLOUD)).map(mask_scl))
    comp = col.select(["B4", "B8", "B11"]).median()
    comp = comp.updateMask(col.select("B8").count().gte(MIN_OBS))
    ndvi = comp.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = comp.normalizedDifference(["B11", "B8"]).rename("NDBI")
    return ndvi.addBands(ndbi).toFloat()


def fetch_bands(img, bands, grid):
    """crs + crs_transform + dimensions: tüm katmanlar aynı H x W ızgarasında iner
    (region bu durumda yok sayılır). Tek istekte birden çok bant indirilir."""
    W, H = grid["W"], grid["H"]
    if max(W, H) > 10000 or W * H * len(bands) * 4 > 32e6:
        raise ValueError("Earth Engine istek sınırı aşılıyor; bölgeyi küçültün.")
    url = img.select(bands).unmask(-9999).toFloat().getDownloadURL({
        "crs": "EPSG:4326", "crs_transform": grid["transform"],
        "dimensions": [W, H], "format": "NPY"})
    r = requests.get(url, timeout=900)
    r.raise_for_status()
    arr = np.load(io.BytesIO(r.content))
    out = {}
    for b in bands:
        a = arr[b].astype(np.float64)
        if a.shape != (H, W):
            raise ValueError(f"Izgara uyuşmazlığı: beklenen {(H, W)}, gelen {a.shape}")
        a[a == -9999] = np.nan
        out[b] = a
    return out


def load_region(name, bbox, years):
    grid = make_grid(*bbox)
    roi = ee.Geometry.Rectangle(list(grid["bounds"]), proj="EPSG:4326", geodesic=False)
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("WC").toFloat()
    out = {"grid": grid}
    for y in years:
        print(f"  {name} {y} indiriliyor...")
        img = s2_composite(roi, y)
        bands = ["NDVI", "NDBI"]
        if y == 2021:                                  # WorldCover yılı: aynı istekte, aynı ızgarada
            img, bands = img.addBands(wc), bands + ["WC"]
        d = fetch_bands(img, bands, grid)
        out[y] = {"NDVI": d["NDVI"], "NDBI": d["NDBI"]}
        if "WC" in d:
            w = d["WC"]; w[np.isnan(w)] = 0
            out["wc"] = w.astype(np.int32)             # 0 = NoData
    return out


# ------------------------------------------------------------------------------
# 2. WORLDCOVER BLOK YÜZDELERİ
# ------------------------------------------------------------------------------
def crop_to_blocks(a, g):
    return a[: a.shape[0] // g * g, : a.shape[1] // g * g]


def wc_block_fractions(wc, g):
    """Sınıf yüzdeleri (NoData=0 hariç); geçerli piksel oranı < MIN_WC_VALID ise blok NaN."""
    wc = crop_to_blocks(wc, g)
    gr, gc = wc.shape[0] // g, wc.shape[1] // g
    t = wc.reshape(gr, g, gc, g)
    valid = (t > 0).sum(axis=(1, 3))
    fr = {}
    for code in WC_CODES:
        f = ((t == code).sum(axis=(1, 3)) / np.maximum(valid, 1)).astype(float)
        f[valid / float(g * g) < MIN_WC_VALID] = np.nan
        fr[code] = f
    return fr


def class_mask(fr, codes, purity):
    s = sum(fr[c] for c in codes)
    return np.isfinite(s) & (s >= purity)


# ------------------------------------------------------------------------------
# 3. DEĞİŞKEN VE BLOK DÜZEYİNDE BENFORD İSTATİSTİKLERİ
# ------------------------------------------------------------------------------
def log10_relative_gradient(index, g):
    """log10( |∇ ln(1+İndeks)| ). Aynı formül her pikselde, her sınıfta uygulanır."""
    idx = crop_to_blocks(index, g)
    with np.errstate(all="ignore"):
        z = np.where(idx > -1, np.log1p(idx), np.nan)
        gy, gx = np.gradient(z)
        s = np.sqrt(gx ** 2 + gy ** 2)                  # Pisagor
        s[~np.isfinite(s) | (s <= 1e-8)] = np.nan
        return np.log10(s)


def first_digits(v):
    fd = np.floor(10 ** np.mod(v, 1.0) + 1e-12).astype(int)
    fd[(fd < 1) | (fd > 9)] = 0
    return fd


def lag1_rho(Lb):
    """Birinci derece komşuluk korelasyonu (yatay ve dikey ortalaması), [0, 0.95]."""
    rs = []
    for a, b in ((Lb[:, :-1], Lb[:, 1:]), (Lb[:-1, :], Lb[1:, :])):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 10 and np.std(a[m]) > 0 and np.std(b[m]) > 0:
            rs.append(np.corrcoef(a[m], b[m])[0, 1])
    return float(np.clip(np.mean(rs), 0.0, 0.95)) if rs else np.nan


def benford_blocks(L, g=GRID_SIZE, step=SPATIAL_STEP, boot=True, seed=SEED):
    """Her blok için: Ki-Kare (ham ve tasarım-etkisi düzeltmeli), yaklaşık p (df=8), MAD,
    MAD için karo-bootstrap %95 aralığı, rho, N, N_eff, log10 yayılımı, ilk basamak yüzdeleri.
    Geçerlilik: seyreltilmiş blokta N >= MIN_N (E_d >= 5 koşulu). Test edilemeyen blok = NaN."""
    rng = np.random.default_rng(seed)
    gr, gc = L.shape[0] // g, L.shape[1] // g
    keys = ("chi2_raw", "chi2_adj", "p", "mad", "mad_lo", "mad_hi", "rho", "n", "neff", "span")
    res = {k: np.full((gr, gc), np.nan) for k in keys}
    res["digits"] = np.full((gr, gc, 9), np.nan)
    for r in range(gr):
        for c in range(gc):
            Lb = L[r*g:(r+1)*g:step, c*g:(c+1)*g:step]
            fin = np.isfinite(Lb)
            if fin.sum() < MIN_N:
                continue
            fd = np.zeros(Lb.shape, dtype=int)
            fd[fin] = first_digits(Lb[fin])
            N = int((fd > 0).sum())
            rho = lag1_rho(Lb)
            if N < MIN_N or not np.isfinite(rho):
                continue
            deff = (1 + rho) / (1 - rho)                  # tasarım etkisi
            obs = np.bincount(fd[fd > 0], minlength=10)[1:]
            exp = BENFORD * N
            chi2_raw = float(np.sum((obs - exp) ** 2 / exp))
            chi2_adj = chi2_raw / deff
            res["chi2_raw"][r, c], res["chi2_adj"][r, c] = chi2_raw, chi2_adj
            res["p"][r, c] = chi2_dist.sf(chi2_adj, 8)
            res["mad"][r, c] = np.mean(np.abs(obs / N - BENFORD))
            res["rho"][r, c], res["n"][r, c], res["neff"][r, c] = rho, N, N / deff
            res["span"][r, c] = np.percentile(Lb[fin], 95) - np.percentile(Lb[fin], 5)
            res["digits"][r, c] = obs / N * 100
            if boot:
                th, tw = fd.shape[0] // TILE, fd.shape[1] // TILE
                if th * tw >= 4:
                    tc = np.array([np.bincount(fd[i*TILE:(i+1)*TILE, j*TILE:(j+1)*TILE].ravel(),
                                               minlength=10)[1:] for i in range(th) for j in range(tw)])
                    cb = tc[rng.integers(0, len(tc), (N_BOOT, len(tc)))].sum(axis=1)
                    nb = cb.sum(axis=1, keepdims=True)
                    ok = nb[:, 0] > 0
                    mb = np.mean(np.abs(cb[ok] / nb[ok] - BENFORD), axis=1)
                    res["mad_lo"][r, c], res["mad_hi"][r, c] = np.percentile(mb, [2.5, 97.5])
    return res


def bu_on_sample(ndvi, ndbi, L_v, g, step):
    """BU = ort(NDBI - NDVI), Benford NDVI analizindeki AYNI (seyreltilmiş, geçerli) piksellerden."""
    ndvi, ndbi = crop_to_blocks(ndvi, g), crop_to_blocks(ndbi, g)
    D = ndbi - ndvi
    gr, gc = L_v.shape[0] // g, L_v.shape[1] // g
    out = np.full((gr, gc), np.nan)
    for r in range(gr):
        for c in range(gc):
            sl = (slice(r*g, (r+1)*g, step), slice(c*g, (c+1)*g, step))
            m = np.isfinite(L_v[sl]) & np.isfinite(D[sl])
            if m.sum() >= MIN_N:
                out[r, c] = D[sl][m].mean()
    return out


def analyze(ndvi, ndbi, g=GRID_SIZE, step=SPATIAL_STEP):
    L_v, L_b = log10_relative_gradient(ndvi, g), log10_relative_gradient(ndbi, g)
    rv = benford_blocks(L_v, g, step, boot=True)
    rv["ndbi"] = benford_blocks(L_b, g, step, boot=False)     # NDVI ve NDBI χ²'leri TOPLANMAZ
    rv["bu"] = bu_on_sample(ndvi, ndbi, L_v, g, step)         # taban çizgisi özelliği
    return rv


# ------------------------------------------------------------------------------
# 4. SINIF ÖZETLERİ VE SAFLIK (PURITY) SEÇİMİ
# ------------------------------------------------------------------------------
def class_stats(res, mask):
    tot = int(mask.sum())
    sel = mask & np.isfinite(res["chi2_adj"])
    n = int(sel.sum())
    if n == 0:
        return dict(n=0, total=tot)
    d = res["digits"][sel]
    return dict(n=n, total=tot, coverage=n / max(tot, 1),
                mean_obs=d.mean(0), std_obs=d.std(0),
                mean_c2=float(np.mean(res["chi2_adj"][sel])), sd_c2=float(np.std(res["chi2_adj"][sel])),
                med_c2=float(np.median(res["chi2_adj"][sel])),
                mean_mad=float(np.mean(res["mad"][sel])),
                mad_lo=float(np.nanmean(res["mad_lo"][sel])), mad_hi=float(np.nanmean(res["mad_hi"][sel])),
                frac_p05=float(np.mean(res["p"][sel] <= 0.05)),
                mean_rho=float(np.mean(res["rho"][sel])), mean_neff=float(np.mean(res["neff"][sel])),
                mean_span=float(np.mean(res["span"][sel])))


def choose_purity(fr, res, west, east):
    """Saflık eşiği yalnızca ETİKET ve GEÇERLİLİK SAYILARINA bakılarak seçilir (χ², MAD, AUC
    değerlerine bakılmaz): Bodrum Batı ve Doğu'nun her birinde, her iki sınıftan en az
    MIN_CLASS_BLOCKS testlenebilir blok bırakan EN YÜKSEK aday seçilir."""
    ok_blocks = np.isfinite(res["chi2_adj"]) & np.isfinite(res["bu"])
    cols = {"Batı": west, "Doğu": east}
    print("\n--- SAFLIK (PURITY) SEÇİMİ: testlenebilir blok sayıları (yapılaşma / doğal) ---")
    chosen = None
    for p in PURITY_CANDIDATES:
        pos, neg = class_mask(fr, [50], p), class_mask(fr, NATURAL, p)
        counts = {}
        for nm, cidx in cols.items():
            m = np.zeros(ok_blocks.shape, bool); m[:, cidx] = True
            counts[nm] = (int((pos & ok_blocks & m).sum()), int((neg & ok_blocks & m).sum()))
        good = all(a >= MIN_CLASS_BLOCKS and b >= MIN_CLASS_BLOCKS for a, b in counts.values())
        print(f"PURITY={p:.2f} | Batı: {counts['Batı'][0]:3d}/{counts['Batı'][1]:3d} | "
              f"Doğu: {counts['Doğu'][0]:3d}/{counts['Doğu'][1]:3d} | {'yeterli' if good else 'yetersiz'}")
        if good and chosen is None:
            chosen = p
    if chosen is None:
        chosen = PURITY_CANDIDATES[-1]
        print(f"UYARI: hiçbir aday her bölgede >= {MIN_CLASS_BLOCKS} blok sağlamadı; "
              f"en düşük aday ({chosen:.2f}) kullanıldı.")
    print(f"Seçilen PURITY = {chosen:.2f}")
    return chosen


# ------------------------------------------------------------------------------
# 5. YAPILAŞMA SINIFLAMASI: Youden J + ROC-AUC (eğitim: Batı; test: Doğu, Ankara, Erzurum)
# ------------------------------------------------------------------------------
def labelled_set(res, fr, purity, cols_idx=None):
    pos, neg = class_mask(fr, [50], purity), class_mask(fr, NATURAL, purity)
    cols = np.ones(pos.shape, bool)
    if cols_idx is not None:
        cols[:] = False; cols[:, cols_idx] = True
    valid = np.isfinite(res["chi2_adj"]) & np.isfinite(res["bu"]) & (pos | neg) & cols
    return dict(chi2=res["chi2_adj"][valid], bu=res["bu"][valid], y=pos[valid],
                pos_total=int((pos & cols).sum()), neg_total=int((neg & cols).sum()))


def roc_auc(score, y):
    """AUC = P(skor_pozitif > skor_negatif) + 0.5 * P(eşit)  (Mann-Whitney)."""
    sp, sn = score[y], score[~y]
    if sp.size == 0 or sn.size == 0:
        return np.nan
    return float(((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean()))


def youden_threshold(score, y):
    best_t, best_j = None, -np.inf
    for t in np.unique(score):
        pred = score >= t
        j = (pred & y).sum() / max(y.sum(), 1) - (pred & ~y).sum() / max((~y).sum(), 1)
        if j > best_j:
            best_j, best_t = j, t
    return best_t


def confusion(pred, y):
    TP, FP = int((pred & y).sum()), int((pred & ~y).sum())
    FN, TN = int((~pred & y).sum()), int((~pred & ~y).sum())
    prec, rec = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    bacc = 0.5 * (rec + TN / max(TN + FP, 1))
    return TP, FP, TN, FN, prec, rec, f1, bacc


def evaluate_classification(train, tests):
    """Beklenen yön ÖNCEDEN belirlenmiştir: yüksek χ² ve yüksek BU = yapılaşma. Yön eğitimde
    değiştirilmez; AUC < 0.5 ise hipotezin desteklenmediği olarak raporlanır."""
    print("\n--- YAPILAŞMA SINIFLAMASI (eşik Batı'dan, Youden J; test: tampon sonrası Doğu, Ankara, Erzurum) ---")
    print(f"Eğitim (Bodrum Batı): yapılaşma {int(train['y'].sum())}/{train['pos_total']}, "
          f"doğal {int((~train['y']).sum())}/{train['neg_total']} (testlenebilir/etiketli)")
    if train["y"].sum() < 5 or (~train["y"]).sum() < 5:
        print("Eğitim kümesinde yeterli blok yok; sınıflama değerlendirilemedi."); return
    thr = {k: youden_threshold(train[k], train["y"]) for k in ("chi2", "bu")}
    print(f"Eşikler: χ²düz >= {thr['chi2']:.3f} | BU >= {thr['bu']:.4f} | eğitim AUC: "
          f"χ²düz={roc_auc(train['chi2'], train['y']):.3f}, BU={roc_auc(train['bu'], train['y']):.3f}")
    hdr = f"{'Bölge':20s} {'Özellik':22s} {'AUC':>5s} {'TP':>4s} {'FP':>4s} {'TN':>4s} {'FN':>4s} " \
          f"{'Kesinlik':>8s} {'Duyarlılık':>10s} {'F1':>5s} {'DengeliDoğ.':>11s}"
    print(hdr)
    for name, ts in tests.items():
        if ts["y"].sum() < 5 or (~ts["y"]).sum() < 5:
            print(f"{name:20s} yeterli blok yok (yapılaşma {int(ts['y'].sum())}, doğal {int((~ts['y']).sum())})")
            continue
        rows = (("Benford χ²düz", ts["chi2"] >= thr["chi2"], roc_auc(ts["chi2"], ts["y"])),
                ("BU taban çizgisi", ts["bu"] >= thr["bu"], roc_auc(ts["bu"], ts["y"])),
                ("Benford VE BU", (ts["chi2"] >= thr["chi2"]) & (ts["bu"] >= thr["bu"]), np.nan))
        for lab, pred, auc in rows:
            TP, FP, TN, FN, p, r, f1, b = confusion(pred, ts["y"])
            a = f"{auc:.3f}" if np.isfinite(auc) else "  -  "
            print(f"{name:20s} {lab:22s} {a:>5s} {TP:4d} {FP:4d} {TN:4d} {FN:4d} {p:8.2f} {r:10.2f} {f1:5.2f} {b:11.2f}")
        print(f"{'':20s} kapsama: yapılaşma {int(ts['y'].sum())}/{ts['pos_total']}, "
              f"doğal {int((~ts['y']).sum())}/{ts['neg_total']}")


# ------------------------------------------------------------------------------
# 6. ŞEKİLLER
# ------------------------------------------------------------------------------
def cmap_nd(name):
    cm = plt.get_cmap(name).copy(); cm.set_bad("lightgrey"); return cm


def vmax95(a):
    v = a[np.isfinite(a)]
    return float(np.percentile(v, 95)) if v.size else 1.0


def bar_panel(ax, st, color, label):
    ax.bar(DIGITS - 0.2, BENFORD * 100, 0.4, label="Teorik Benford", color="darkslateblue")
    ax.bar(DIGITS + 0.2, st["mean_obs"], 0.4, yerr=st["std_obs"], capsize=3, color=color,
           label=f"{label} (n={st['n']} blok) ort.±SS")
    ax.set_xlabel("İlk basamak"); ax.set_ylabel("Frekans (%)")
    ax.set_xticks(DIGITS); ax.legend(fontsize=8); ax.grid(axis="y", ls="--", alpha=.5)


def make_figures(B, A, S):
    ext = B["grid"]["extent"]
    r21 = A["bodrum_2021"]

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    vm = vmax95(r21["chi2_adj"])
    for a, d, t in ((ax[0], r21["chi2_adj"], r"A) NDVI Tabanlı Düzeltilmiş Ki-Kare Haritası ($\chi^2_{düz}$, df=8)"),
                    (ax[1], r21["ndbi"]["chi2_adj"], r"B) NDBI Tabanlı Düzeltilmiş Ki-Kare Haritası ($\chi^2_{düz}$, df=8)")):
        im = a.imshow(d, cmap=cmap_nd("turbo"), vmin=0, vmax=vm, extent=ext, aspect="auto")
        a.set_title(t, fontweight="bold", fontsize=10.5)
        a.set_xlabel("Boylam (°D)"); a.set_ylabel("Enlem (°K)"); plt.colorbar(im, ax=a, label=r"$\chi^2_{düz}$")
    plt.tight_layout(); plt.savefig("Sekil1_NDVI_NDBI_Ki_Kare.png", dpi=300, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(8.2, 6.5), dpi=300)
    im = ax.imshow(r21["mad"], cmap=cmap_nd("turbo"), vmin=0, vmax=vmax95(r21["mad"]), extent=ext, aspect="auto")
    ax.set_title("Muğla / Bodrum 2021 - Geo-Benford MAD Haritası (32x32 Izgara, EPSG:4326)",
                 fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Boylam (°D)"); ax.set_ylabel("Enlem (°K)"); plt.colorbar(im, ax=ax, label="MAD")
    plt.tight_layout(); plt.savefig("Sekil3_GeoBenford_MAD_Haritasi.png", dpi=300, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)
    for a, key, col, lab, nm in ((ax[0], "forest", "forestgreen", "Orman blokları", "A) Doğal Orman Sınıfı (WorldCover 10)"),
                                 (ax[1], "urban", "crimson", "Yapılaşma blokları", "B) Yapılaşma Sınıfı (WorldCover 50)")):
        st = S[key]
        if st["n"] == 0:
            a.set_title(f"{nm}: testlenebilir blok yok"); continue
        bar_panel(a, st, col, lab)
        a.set_title(f"{nm}\nOrt. $\\chi^2_{{düz}}$={st['mean_c2']:.1f}, MAD={st['mean_mad']:.4f}",
                    fontweight="bold", fontsize=10)
    plt.tight_layout(); plt.savefig("Sekil4_Benford_Frekans_Dagilimi.png", dpi=300, bbox_inches="tight"); plt.close()

    delta = A["bodrum_2024"]["chi2_adj"] - A["bodrum_2018"]["chi2_adj"]
    dl = float(np.nanpercentile(np.abs(delta), 95)) if np.isfinite(delta).any() else 1.0
    fig, ax = plt.subplots(figsize=(8.2, 6.5), dpi=300)
    im = ax.imshow(delta, cmap=cmap_nd("RdYlGn_r"), vmin=-dl, vmax=dl, extent=ext, aspect="auto")
    ax.set_title(r"Muğla / Bodrum 2018-2024 Zamansal Fark Haritası ($\Delta\chi^2_{düz}$)",
                 fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Boylam (°D)"); ax.set_ylabel("Enlem (°K)")
    plt.colorbar(im, ax=ax, label=r"$\Delta\chi^2_{düz} = \chi^2_{2024} - \chi^2_{2018}$")
    plt.tight_layout(); plt.savefig("Sekil5_Delta_Chi2_Haritasi.png", dpi=300, bbox_inches="tight"); plt.close()

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 13.5), dpi=300)
    panel = [("Muğla / Bodrum", B[2021]["NDVI"], r21, S["bodrum_nat"]),
             ("Ankara / Polatlı", A["_ank_ndvi"], A["ankara_2021"], S["ankara_nat"]),
             ("Erzurum / Palandöken", A["_erz_ndvi"], A["erzrm_2021"], S["erzrm_nat"])]
    for i, (title, ndvi, res, st) in enumerate(panel):
        im = axes[i, 0].imshow(ndvi, cmap=cmap_nd("YlGn"), vmin=-0.05, vmax=0.65, aspect="auto")
        axes[i, 0].set_title(f"{title}\nSentinel-2 NDVI (2021, EPSG:4326)", fontweight="bold", fontsize=10.5)
        axes[i, 0].axis("off"); plt.colorbar(im, ax=axes[i, 0], fraction=.046, pad=.04)
        im = axes[i, 1].imshow(res["chi2_adj"], cmap=cmap_nd("turbo"), vmin=0, vmax=vmax95(res["chi2_adj"]), aspect="auto")
        axes[i, 1].set_title(f"{title}\n" + r"NDVI Tabanlı $\chi^2_{düz}$ Haritası", fontweight="bold", fontsize=10.5)
        axes[i, 1].axis("off"); plt.colorbar(im, ax=axes[i, 1], fraction=.046, pad=.04)
        if st["n"] > 0:
            bar_panel(axes[i, 2], st, "forestgreen", "Doğal örtü blokları")
            axes[i, 2].set_title(f"Bölge Geneli Doğal Örtü (Ort. $\\chi^2_{{düz}}$={st['mean_c2']:.1f}, MAD={st['mean_mad']:.4f})",
                                 fontweight="bold", fontsize=9.8)
        else:
            axes[i, 2].axis("off")
    plt.tight_layout(); plt.savefig("Sekil6_Capraz_Cografi_Validasyon.png", dpi=300, bbox_inches="tight"); plt.close()


# ------------------------------------------------------------------------------
# 6b. DOĞAL ALANDA YENİ YAPILAŞMA ADAYLARI (2021 -> 2024, Bodrum)
# ------------------------------------------------------------------------------
STRATA = ("her_ikisi", "yalniz_benford", "yalniz_bu", "isaretsiz")


def change_candidates(r21, r24, fr, pct=FLAG_PCT, purity=PURITY_CHANGE):
    """Başlangıç: 2021 WorldCover'a göre doğal (>= purity) ve iki yılda da testlenebilir bloklar.
    Özellikler: Δχ²düz (Benford) ve ΔBU (spektral taban çizgisi), 2024 - 2021.
    Aday: her özellikte, doğal bloklar içindeki en yüksek %(100-pct). Etiket kullanılmaz."""
    base = (class_mask(fr, NATURAL, purity) & np.isfinite(r21["chi2_adj"]) & np.isfinite(r24["chi2_adj"])
            & np.isfinite(r21["bu"]) & np.isfinite(r24["bu"]))
    out = dict(base=base, ok=False)
    if base.sum() < 40:
        return out
    d_chi, d_bu = r24["chi2_adj"] - r21["chi2_adj"], r24["bu"] - r21["bu"]
    t_chi, t_bu = np.percentile(d_chi[base], pct), np.percentile(d_bu[base], pct)
    f_chi, f_bu = base & (d_chi >= t_chi), base & (d_bu >= t_bu)
    strata = np.full(base.shape, -1)
    strata[base] = 3
    strata[f_bu] = 2; strata[f_chi] = 1; strata[f_chi & f_bu] = 0
    out.update(ok=True, d_chi=d_chi, d_bu=d_bu, t_chi=float(t_chi), t_bu=float(t_bu), strata=strata,
               r=float(np.corrcoef(d_chi[base], d_bu[base])[0, 1]))
    return out


def write_verification_csv(cand, grid, g, n_per=N_PER_STRATUM, seed=SEED):
    """Kör (blinded) göz kontrolü: etiketleyici dosyada grup bilgisi YOKTUR; anahtar ayrı dosyadadır."""
    dx, dy, lon0, lat0 = grid["transform"][0], -grid["transform"][4], grid["transform"][2], grid["transform"][5]
    rng = np.random.default_rng(seed)
    rows = []
    for code, name in enumerate(STRATA):
        idx = np.argwhere(cand["strata"] == code)
        n_tot = len(idx)
        take = rng.choice(n_tot, size=min(n_per, n_tot), replace=False) if n_tot else []
        for k in take:
            r, c = idx[k]
            rows.append(dict(satir=int(r), sutun=int(c), grup=name, grup_toplam=n_tot,
                             enlem=lat0 - (r + 0.5) * g * dy, boylam=lon0 + (c + 0.5) * g * dx,
                             d_chi2=float(cand["d_chi"][r, c]), d_bu=float(cand["d_bu"][r, c])))
    rng.shuffle(rows)
    with open("Degisim_Etiketleme.csv", "w", newline="", encoding="utf-8-sig") as f1, \
         open("Degisim_Anahtar.csv", "w", newline="", encoding="utf-8-sig") as f2:
        w1 = csv.writer(f1); w2 = csv.writer(f2)
        w1.writerow(["blok_id", "enlem", "boylam", "harita_baglantisi", "etiket_1_yeni_yapi_0_yok", "not"])
        w2.writerow(["blok_id", "grup", "grup_toplam", "d_chi2", "d_bu"])
        for i, r in enumerate(rows, 1):
            link = (f"https://www.google.com/maps/@?api=1&map_action=map&center={r['enlem']:.6f},"
                    f"{r['boylam']:.6f}&zoom=18&basemap=satellite")
            w1.writerow([i, f"{r['enlem']:.6f}", f"{r['boylam']:.6f}", link, "", ""])
            w2.writerow([i, r["grup"], r["grup_toplam"], f"{r['d_chi2']:.3f}", f"{r['d_bu']:.4f}"])
    return len(rows)


def make_change_figure(B, cand):
    from matplotlib.colors import ListedColormap
    cat = np.where(cand["strata"] >= 0, cand["strata"], np.nan).astype(float)
    cm = ListedColormap(["crimson", "darkorange", "royalblue", "honeydew"]); cm.set_bad("lightgrey")
    fig, ax = plt.subplots(figsize=(8.6, 6.5), dpi=300)
    ax.imshow(cat, cmap=cm, vmin=-0.5, vmax=3.5, extent=B["grid"]["extent"], aspect="auto")
    ax.set_title("Muğla / Bodrum - Doğal Alanda Değişim Adayları (2021→2024)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Boylam (°D)"); ax.set_ylabel("Enlem (°K)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(
        ["crimson", "darkorange", "royalblue", "honeydew", "lightgrey"],
        ["Benford ve BU adayı", "Yalnız Benford adayı", "Yalnız BU adayı", "İşaretsiz doğal blok",
         "Doğal başlangıç dışı / testlenemedi"])], fontsize=8, loc="lower left")
    plt.tight_layout(); plt.savefig("Sekil7_Degisim_Adaylari.png", dpi=300, bbox_inches="tight"); plt.close()


# ------------------------------------------------------------------------------
# 7. ANA AKIŞ VE KONSOL ÇIKTISI
# ------------------------------------------------------------------------------
def print_class(name, st):
    if st["n"] == 0:
        print(f"{name:26s} | testlenebilir blok yok (etiketli {st['total']})"); return
    print(f"{name:26s} | blok {st['n']:4d}/{st['total']:4d} | χ²düz {st['mean_c2']:6.2f} ± {st['sd_c2']:5.2f} "
          f"(med {st['med_c2']:6.2f}) | MAD {st['mean_mad']:.4f} [bootstrap {st['mad_lo']:.4f}-{st['mad_hi']:.4f}] | "
          f"p<=0.05 oranı {st['frac_p05']:.2f} | rho {st['mean_rho']:.2f} N_eff {st['mean_neff']:.0f} | "
          f"log10 yayılım {st['mean_span']:.2f}")


def main():
    try:
        ee.Initialize(project=PROJECT_ID)
    except Exception:
        ee.Authenticate(auth_mode="notebook")
        ee.Initialize(project=PROJECT_ID)

    print("1/4: Veriler indiriliyor (EPSG:4326, crs_transform + dimensions)...")
    B = load_region("Bodrum", (27.32, 37.00, 27.45, 37.115), (2018, 2021, 2024))
    K = load_region("Ankara", (32.10, 39.52, 32.23, 39.635), (2021,))
    E = load_region("Erzurum", (41.22, 39.82, 41.35, 39.935), (2021,))

    print("2/4: Geo-Benford analizleri...")
    A = {"bodrum_2018": analyze(B[2018]["NDVI"], B[2018]["NDBI"]),     # yalnızca Delta haritası
         "bodrum_2021": analyze(B[2021]["NDVI"], B[2021]["NDBI"]),
         "bodrum_2024": analyze(B[2024]["NDVI"], B[2024]["NDBI"]),     # yalnızca Delta haritası
         "ankara_2021": analyze(K[2021]["NDVI"], K[2021]["NDBI"]),
         "erzrm_2021":  analyze(E[2021]["NDVI"], E[2021]["NDBI"]),
         "_ank_ndvi": K[2021]["NDVI"], "_erz_ndvi": E[2021]["NDVI"]}
    FR = {"bodrum": wc_block_fractions(B["wc"], GRID_SIZE),
          "ankara": wc_block_fractions(K["wc"], GRID_SIZE),
          "erzrm":  wc_block_fractions(E["wc"], GRID_SIZE)}

    gcols = A["bodrum_2021"]["chi2_adj"].shape[1]
    west = np.arange(0, gcols // 2 - BUFFER_BLOCKS)
    east = np.arange(gcols // 2 + BUFFER_BLOCKS, gcols)
    purity = choose_purity(FR["bodrum"], A["bodrum_2021"], west, east)

    S = {"forest":     class_stats(A["bodrum_2021"], class_mask(FR["bodrum"], [10], purity)),
         "urban":      class_stats(A["bodrum_2021"], class_mask(FR["bodrum"], [50], purity)),
         "bodrum_nat": class_stats(A["bodrum_2021"], class_mask(FR["bodrum"], NATURAL, purity)),
         "ankara_nat": class_stats(A["ankara_2021"], class_mask(FR["ankara"], NATURAL, purity)),
         "erzrm_nat":  class_stats(A["erzrm_2021"],  class_mask(FR["erzrm"],  NATURAL, purity))}

    print("3/4: Şekiller çiziliyor...")
    make_figures(B, A, S)

    print("\n" + "=" * 100 + "\nANALİZ SONUÇLARI\n" + "=" * 100)
    print(f"Parametreler: blok={GRID_SIZE}x{GRID_SIZE} piksel (320 m), seyreltme={SPATIAL_STEP}, "
          f"PURITY={purity:.2f}, MIN_N={MIN_N}, MIN_OBS={MIN_OBS}, tampon={BUFFER_BLOCKS} blok")
    print("\n--- TABLO 1: SINIF BAZLI GEO-BENFORD İSTATİSTİKLERİ (2021 Sentinel-2 / 2021 WorldCover) ---")
    print_class("Bodrum Orman (10)", S["forest"])
    print_class("Bodrum Yapılaşma (50)", S["urban"])
    print_class("Bodrum Doğal (10/20/30)", S["bodrum_nat"])
    print_class("Ankara Doğal (10/20/30)", S["ankara_nat"])
    print_class("Erzurum Doğal (10/20/30)", S["erzrm_nat"])

    train = labelled_set(A["bodrum_2021"], FR["bodrum"], purity, west)
    tests = {"Bodrum Doğu": labelled_set(A["bodrum_2021"], FR["bodrum"], purity, east),
             "Ankara": labelled_set(A["ankara_2021"], FR["ankara"], purity),
             "Erzurum": labelled_set(A["erzrm_2021"], FR["erzrm"], purity)}
    print("\n--- TABLO 2: SINIFLAMA DEĞERLENDİRMESİ ---")
    evaluate_classification(train, tests)

    print("\n--- TABLO 3: DOĞAL ALANDA YENİ YAPILAŞMA ADAYLARI (Bodrum, 2021 -> 2024) ---")
    cand = change_candidates(A["bodrum_2021"], A["bodrum_2024"], FR["bodrum"])
    if not cand["ok"]:
        print(f"Başlangıç doğal blok sayısı yetersiz ({int(cand['base'].sum())}); değişim analizi yapılamadı.")
    else:
        n = {nm: int((cand["strata"] == k).sum()) for k, nm in enumerate(STRATA)}
        print(f"Doğal başlangıç blokları: {int(cand['base'].sum())} | aday eşikleri (en yüksek %{100-FLAG_PCT}): "
              f"Δχ²düz >= {cand['t_chi']:.2f}, ΔBU >= {cand['t_bu']:.4f}")
        print(f"Gruplar: her ikisi={n['her_ikisi']}, yalnız Benford={n['yalniz_benford']}, "
              f"yalnız BU={n['yalniz_bu']}, işaretsiz={n['isaretsiz']} | Δχ²düz ile ΔBU korelasyonu r={cand['r']:.2f}")
        make_change_figure(B, cand)
        m = write_verification_csv(cand, B["grid"], GRID_SIZE)
        print(f"Göz kontrolü için {m} blok yazıldı: Degisim_Etiketleme.csv (kör), Degisim_Anahtar.csv.")
        print("Sonraki adım: her bloğu 2021 ve 2024 yüksek çözünürlüklü görüntüde inceleyip 'etiket' sütununa "
              "1 (yeni yapı/yapılaşma izi var) veya 0 (yok) yazın; sonra degisim_degerlendir.py'yi çalıştırın.")

    print("\n" + "=" * 100 + "\nMETODOLOJİK NOTLAR VE SINIRLILIKLAR\n" + "=" * 100)
    for t in (
        "1. Değişken S = |∇ ln(1+İndeks)| tüm bloklara aynı formülle uygulanmıştır; sınıfa bağlı koşul yoktur. "
        "Benford uyumu bu değişken için bir hipotezdir; sonuçlar elde edildiği gibi raporlanmıştır.",
        "2. χ²düz = χ² / deff, deff = (1+rho)/(1-rho) (birinci derece komşuluk korelasyonu). p-değerleri bu "
        "düzeltilmiş istatistiğin df=8 dağılımına uyduğu varsayımıyla hesaplanmış yaklaşık değerlerdir.",
        "3. 2x2 seyreltme mekânsal otokorelasyonu azaltır, ortadan kaldırmaz; bloklar komşuluk nedeniyle "
        "bağımsız değildir, bloklar-arası SS bağımsız örneklem belirsizliği değildir.",
        "4. Geçerlilik koşulu seyreltilmiş blokta N >= MIN_N (E_d >= 5); N_eff raporlanır, geçit N üzerindedir.",
        "5. NDVI ve NDBI aynı bantlardan türediği için ki-kareleri toplanmamıştır; BU = NDBI-NDVI yalnızca "
        "taban çizgisi ve mantıksal (VE) filtre olarak kullanılmıştır.",
        "6. B11 doğal olarak 20 m'dir ve 10 m ızgaraya bilineer yeniden örneklenmiştir; NDBI 10 m'lik bağımsız bilgi taşımaz.",
        "7. Sınıf karşılaştırmaları yalnızca 2021 Sentinel-2 ile 2021 WorldCover arasındadır; 2018 ve 2024 "
        "yalnızca Bodrum Δχ² haritasında kullanılmıştır.",
        "8. PURITY, yalnızca etiket ve geçerlilik sayılarına bakılarak seçilmiştir. Beklenen yön (yüksek χ², yüksek BU "
        "= yapılaşma) önceden belirlenmiş, eğitimde değiştirilmemiştir. Eşik yalnızca Bodrum Batı'dan seçilmiştir.",
        "9. Geçerli blok sayısı yapılaşma sınıfında sınırlı olabilir; kapsama değerleri tablolarda verilmiştir.",
        "10. Değişim adayları resmî imar/orman katmanı olmadan 'doğal alanda yeni yapılaşma adayı'dır; hukuki durum belirlenmez. "
        "Aday eşikleri etiketsizdir (en yüksek %5); doğrulama bağımsız, kör göz kontrolüyle yapılır. 2021 ve 2024 arasındaki "
        "fark mevsimsel/yıllık bitki örtüsü değişiminden de etkilenebilir. 10 m çözünürlükte tek tek küçük yapılar tespit edilemez.",
    ):
        print(t)


if __name__ == "__main__":
    main()
