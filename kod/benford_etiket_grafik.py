# -*- coding: utf-8 -*-
"""
Geo-Benford: Elle etiketlenen 80 blokta ilk rakam dağılımı (0 = yeni yapı yok, 1 = yeni yapı var)

Ne yapar (basit anlatım):
  1. Bodrum'un 2021 ve 2024 yaz uydu görüntüsünü (Sentinel-2) indirir, NDVI'yi hesaplar.
  2. Her pikselde komşusuyla arasındaki değişim oranını bulur:  S = |∇ ln(1 + NDVI)|
  3. Etiketlediğimiz 80 bloğun her birinde bu sayıların İLK RAKAMINI sayar (1..9).
  4. Blokları senin etiketine göre iki gruba ayırır (0 ve 1), her grubun ortalama
     rakam yüzdesini Benford eğrisiyle yan yana çizer.
  5. Her blok için Benford'dan sapmayı tek sayıyla ölçer (MAD) ve iki grubu karşılaştırır.

Karar kuralı (sonuçlara bakmadan önce yazıldı):
  1 grubunun 2024 MAD ortalaması 0 grubundan yüksekse VE farkın %95 güven aralığı
  sıfırı içermiyorsa "fark var", aksi halde "fark gösterilemedi" denir.

Colab: PROJECT_ID'yi kendi projenle değiştir, hücreye yapıştır ve çalıştır (~1-2 dk).
Çıktı: Sekil8_Etiket_Benford.png, Sekil9_Etiket_MAD.png, Maket_Dogal.png,
       Maket_Yapilasma.png, Etiket_Blok_Sonuclari.csv ve konsol özeti.
"""
import csv
import io

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import requests

PROJECT_ID = "YOUR_PROJECT_ID"
SEED = 42

# Ana kodla (geobenford_final.py) birebir aynı ayarlar
BBOX = (27.32, 37.00, 27.45, 37.115)          # Bodrum: lon_min, lat_min, lon_max, lat_max
RES_M, GRID, STEP = 10, 32, 2
MIN_OBS, SCENE_CLOUD, MONTHS = 3, 30, ("05-01", "09-01")
MIN_N = 110                                    # E9 = 0.0458 * N >= 5

DIGITS = np.arange(1, 10)
BENFORD = np.log10(1 + 1 / DIGITS)

# --- Etiketler (blok_id sırasıyla) ve kör örneklemin grup anahtarı -------------------------
ETIKET = [int(x) for x in
          "1 0 0 0 0 1 1 1 1 0 1 1 0 1 1 1 0 0 1 1 0 0 1 1 1 0 1 0 0 1 1 1 1 1 1 0 1 0 1 1 "
          "0 1 0 1 1 0 1 1 1 0 0 0 0 0 1 1 1 1 0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 0 0 0 1 0 1 1".split()]
KOORD = """37.067569,27.332607 37.067569,27.415456 37.018701,27.386639 37.104939,27.411854
37.064695,27.372231 37.035949,27.325403 37.107814,27.397445 37.102064,27.372231 37.061820,27.336209
37.001453,27.325403 37.113563,27.408252 37.044572,27.361424 37.033074,27.372231 37.073318,27.383037
37.050322,27.329005 37.047447,27.325403 37.067569,27.375833 37.067569,27.368628 37.047447,27.368628
37.027325,27.347016 37.070444,27.361424 37.070444,27.447875 37.102064,27.357822 37.044572,27.372231
37.038823,27.329005 37.033074,27.375833 37.064695,27.325403 37.093441,27.386639 37.102064,27.383037
37.061820,27.321801 37.107814,27.393843 37.047447,27.321801 37.081942,27.325403 37.038823,27.354220
37.110688,27.433466 37.081942,27.440671 37.079068,27.332607 37.064695,27.368628 37.096315,27.437069
37.090566,27.357822 37.102064,27.404650 37.110688,27.325403 37.076193,27.357822 37.058945,27.390241
37.113563,27.433466 37.102064,27.415456 37.104939,27.401047 37.053196,27.339812 37.058945,27.336209
37.076193,27.408252 37.102064,27.411854 37.021576,27.447875 37.076193,27.343414 37.073318,27.347016
37.110688,27.393843 37.113563,27.437069 37.081942,27.347016 37.090566,27.339812 37.027325,27.336209
37.070444,27.444273 37.033074,27.361424 37.113563,27.390241 37.081942,27.390241 37.079068,27.397445
37.047447,27.329005 37.058945,27.332607 37.024450,27.411854 37.038823,27.343414 37.058945,27.329005
37.081942,27.415456 37.010077,27.386639 37.073318,27.361424 37.058945,27.365026 37.001453,27.321801
37.076193,27.447875 37.073318,27.350618 37.030199,27.343414 37.056071,27.321801 37.110688,27.375833
37.027325,27.447875"""
GRUP = ("B I B U U U I B U U U B B I U B I I I U B I I B B B U I B H U H B U U I B I I U U B "
        "B I U U I U H I U U U U H U I B B B B U I I B B B H B I I I I U I I B B I U").split()
GRUP_AD = {"H": "her_ikisi", "B": "yalniz_benford", "U": "yalniz_bu", "I": "isaretsiz"}


# --- 1. Veri ---------------------------------------------------------------------------------
def make_grid(lon_min, lat_min, lon_max, lat_max, res_m=RES_M):
    lat_c = 0.5 * (lat_min + lat_max)
    dy = res_m / 111320.0
    dx = res_m / (111320.0 * np.cos(np.radians(lat_c)))
    W = int(round((lon_max - lon_min) / dx))
    H = int(round((lat_max - lat_min) / dy))
    return dict(W=W, H=H, dx=dx, dy=dy, lon0=lon_min, lat0=lat_max,
                transform=[dx, 0, lon_min, 0, -dy, lat_max],
                bounds=(lon_min, lat_max - H * dy, lon_min + W * dx, lat_max))


def ndvi_composite(roi, year):
    import ee

    def mask_scl(img):
        scl = img.select("SCL")
        keep = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
        return img.resample("bilinear").updateMask(keep)

    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi)
           .filterDate(f"{year}-{MONTHS[0]}", f"{year}-{MONTHS[1]}")
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", SCENE_CLOUD)).map(mask_scl))
    comp = col.select(["B4", "B8"]).median()
    comp = comp.updateMask(col.select("B8").count().gte(MIN_OBS))
    return comp.normalizedDifference(["B8", "B4"]).rename("NDVI").toFloat()


def download_ndvi(year, grid):
    import ee
    roi = ee.Geometry.Rectangle(list(grid["bounds"]), proj="EPSG:4326", geodesic=False)
    url = ndvi_composite(roi, year).unmask(-9999).getDownloadURL({
        "crs": "EPSG:4326", "crs_transform": grid["transform"],
        "dimensions": [grid["W"], grid["H"]], "format": "NPY"})
    r = requests.get(url, timeout=900)
    r.raise_for_status()
    a = np.load(io.BytesIO(r.content))["NDVI"].astype(np.float64)
    a[a == -9999] = np.nan
    return a


# --- 2. Değişim oranı ve ilk rakam -------------------------------------------------------------
def log10_gradient(ndvi):
    """log10 |∇ ln(1+NDVI)|  — ana koddaki formülün aynısı."""
    with np.errstate(all="ignore"):
        z = np.where(ndvi > -1, np.log1p(ndvi), np.nan)
        gy, gx = np.gradient(z)
        s = np.sqrt(gx ** 2 + gy ** 2)
        s[~np.isfinite(s) | (s <= 1e-8)] = np.nan
        return np.log10(s)


def block_digits(L, r, c):
    b = L[r * GRID:(r + 1) * GRID, c * GRID:(c + 1) * GRID][::STEP, ::STEP]
    v = b[np.isfinite(b)]
    d = np.floor(10 ** np.mod(v, 1.0) + 1e-12).astype(int)
    d = d[(d >= 1) & (d <= 9)]
    return np.bincount(d, minlength=10)[1:]


def mad(p):
    return float(np.mean(np.abs(p - BENFORD)))


def boot_diff(a, b, n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def auc(score_pos, score_neg):
    s = np.concatenate([score_pos, score_neg])
    rank = s.argsort().argsort() + 1.0
    # eşitliklerde ortalama sıra
    for v in np.unique(s):
        m = s == v
        rank[m] = rank[m].mean()
    n1, n0 = len(score_pos), len(score_neg)
    return float((rank[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --- 3. Analiz ---------------------------------------------------------------------------------
def analyze(nd21, nd24, grid):
    L = {2021: log10_gradient(nd21), 2024: log10_gradient(nd24)}
    coords = [tuple(map(float, p.split(","))) for p in KOORD.split()]
    rows = []
    for i, ((lat, lon), y, gk) in enumerate(zip(coords, ETIKET, GRUP), 1):
        r = int(round((grid["lat0"] - lat) / (GRID * grid["dy"]) - 0.5))
        c = int(round((lon - grid["lon0"]) / (GRID * grid["dx"]) - 0.5))
        row = dict(blok_id=i, etiket=y, grup=GRUP_AD[gk], enlem=lat, boylam=lon)
        for yr in (2021, 2024):
            cnt = block_digits(L[yr], r, c)
            n = int(cnt.sum())
            p = cnt / n if n else np.full(9, np.nan)
            row[f"N_{yr}"] = n
            row[f"p_{yr}"] = p
            row[f"MAD_{yr}"] = mad(p) if n >= MIN_N else np.nan
        row["dMAD"] = row["MAD_2024"] - row["MAD_2021"]
        rows.append(row)
    return rows


def summarize(rows):
    out = {}
    for yr in (2021, 2024):
        for lab in (0, 1):
            g = [r for r in rows if r["etiket"] == lab and np.isfinite(r[f"MAD_{yr}"])]
            P = np.array([r[f"p_{yr}"] for r in g])
            out[(yr, lab)] = dict(n=len(g), mean=P.mean(0), sd=P.std(0, ddof=1),
                                  mad=np.array([r[f"MAD_{yr}"] for r in g]))
    return out


# --- 4. Şekiller -------------------------------------------------------------------------------
C0, C1, CB = "#2e7d32", "#c62828", "#333333"


def bars(ax, st, color, title, big=False):
    fs = 18 if big else 10
    ax.bar(DIGITS, st["mean"] * 100, color=color, alpha=0.85, width=0.7,
           yerr=st["sd"] * 100, capsize=4 if big else 3, ecolor="#555555",
           label=f"Ölçülen (ortalama ± SS, n = {st['n']} blok)")
    ax.plot(DIGITS, BENFORD * 100, "--o", color=CB, lw=2.5 if big else 1.6, ms=7 if big else 4,
            label="Benford (kuramsal)")
    ax.set_xticks(DIGITS)
    ax.set_xlabel("İlk rakam", fontsize=fs)
    ax.set_ylabel("Yüzde (%)", fontsize=fs)
    ax.set_title(title, fontsize=fs + 1, fontweight="bold")
    ax.tick_params(labelsize=fs - 1)
    ax.set_ylim(0, max(40, float((st["mean"] + st["sd"]).max() * 100) + 3))
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=fs - 2, loc="upper right")
    ax.text(0.98, 0.62, f"Ortalama MAD = {st['mad'].mean():.4f}", transform=ax.transAxes,
            ha="right", fontsize=fs - 1)


def make_figures(S, rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    bars(axes[0], S[(2024, 0)], C0, "Etiket 0: yeni yapı yok (2024)")
    bars(axes[1], S[(2024, 1)], C1, "Etiket 1: yeni yapı var (2024)")
    fig.suptitle("Bodrum - Elle Etiketlenen Bloklarda İlk Rakam Dağılımı (Sentinel-2, NDVI değişim oranı)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig("Sekil8_Etiket_Benford.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, (key, lab) in enumerate([("MAD_2024", "2024 MAD"), ("dMAD", "MAD değişimi (2024 - 2021)")]):
        data = [[r[key] for r in rows if r["etiket"] == e and np.isfinite(r[key])] for e in (0, 1)]
        bp = ax[k].boxplot(data, widths=0.5, patch_artist=True)
        for patch, col in zip(bp["boxes"], (C0, C1)):
            patch.set_facecolor(col); patch.set_alpha(0.45)
        rng = np.random.default_rng(SEED)
        for j, d in enumerate(data, 1):
            ax[k].scatter(j + rng.uniform(-0.12, 0.12, len(d)), d, s=12, color=(C0, C1)[j - 1], zorder=3)
        ax[k].set_xticks([1, 2], [f"0: yapı yok (n={len(data[0])})", f"1: yeni yapı (n={len(data[1])})"])
        ax[k].set_title(lab, fontweight="bold")
        ax[k].grid(axis="y", ls=":", alpha=0.5)
    ax[1].axhline(0, color="#777777", lw=1)
    fig.suptitle("Benford'dan sapma (MAD): etiket gruplarına göre", fontsize=11)
    fig.tight_layout()
    fig.savefig("Sekil9_Etiket_MAD.png", dpi=300)
    plt.close(fig)

    for lab, col, name, title in [(0, C0, "Maket_Dogal.png", "Doğal alan, yeni yapı yok (etiket 0)"),
                                  (1, C1, "Maket_Yapilasma.png", "Doğal alanda yeni yapılaşma (etiket 1)")]:
        fig, axm = plt.subplots(figsize=(10, 7))
        bars(axm, S[(2024, lab)], col, title, big=True)
        axm.text(0.0, -0.17, "Bodrum, Sentinel-2 (2024 yaz). Her çubuk, gruptaki tüm blokların ortalamasıdır.",
                 transform=axm.transAxes, fontsize=12, color="#444444")
        fig.tight_layout()
        fig.savefig(name, dpi=300)
        plt.close(fig)


# --- 5. Ana akış -------------------------------------------------------------------------------
def report(rows, S):
    print("\n=== ETİKETLİ BLOKLARDA BENFORD SAPMASI (Bodrum, NDVI) ===")
    print(f"Etiket sayısı: 1 = {sum(ETIKET)}, 0 = {len(ETIKET) - sum(ETIKET)}; MIN_N = {MIN_N}")
    for yr in (2021, 2024):
        for lab in (0, 1):
            st = S[(yr, lab)]
            pct = " ".join(f"{d}:{v * 100:4.1f}" for d, v in zip(DIGITS, st["mean"]))
            print(f"{yr} etiket {lab} (n={st['n']:2d}) MAD ort={st['mad'].mean():.4f} "
                  f"ortanca={np.median(st['mad']):.4f} | {pct}")
    print("Benford                        | " + " ".join(f"{d}:{v * 100:4.1f}" for d, v in zip(DIGITS, BENFORD)))

    print("\nKARŞILAŞTIRMA (1 grubu - 0 grubu):")
    res = {}
    for key, lab in [("MAD_2024", "2024 MAD"), ("MAD_2021", "2021 MAD"), ("dMAD", "MAD değişimi")]:
        a = np.array([r[key] for r in rows if r["etiket"] == 1 and np.isfinite(r[key])])
        b = np.array([r[key] for r in rows if r["etiket"] == 0 and np.isfinite(r[key])])
        lo, hi = boot_diff(a, b)
        res[key] = (a.mean() - b.mean(), lo, hi)
        print(f"  {lab:14s}: fark = {a.mean() - b.mean():+.4f}  %95 GA [{lo:+.4f}, {hi:+.4f}]  "
              f"AUC = {auc(a, b):.3f}")
    d, lo, hi = res["MAD_2024"]
    karar = "FARK VAR" if (d > 0 and lo > 0) else "FARK GÖSTERİLEMEDİ"
    print(f"  Önceden yazılan kural (2024 MAD) -> {karar}")

    print("\nGRUP x ETİKET (2024 MAD ortalaması; örnekleme etkisini görmek için):")
    for g in ("her_ikisi", "yalniz_benford", "yalniz_bu", "isaretsiz"):
        line = f"  {g:15s}"
        for lab in (0, 1):
            v = [r["MAD_2024"] for r in rows if r["grup"] == g and r["etiket"] == lab
                 and np.isfinite(r["MAD_2024"])]
            line += f" | etiket {lab}: n={len(v):2d} " + (f"MAD={np.mean(v):.4f}" if v else "MAD=   -  ")
        print(line)

    print("\nMAKET İÇİN TİPİK BLOKLAR (grubun ortanca 2024 MAD'ına en yakın):")
    for lab in (0, 1):
        g = [r for r in rows if r["etiket"] == lab and np.isfinite(r["MAD_2024"])]
        med = np.median([r["MAD_2024"] for r in g])
        best = min(g, key=lambda r: abs(r["MAD_2024"] - med))
        print(f"  etiket {lab}: blok {best['blok_id']} ({best['enlem']:.6f}, {best['boylam']:.6f}), "
              f"MAD={best['MAD_2024']:.4f}, ortanca={med:.4f}")

    with open("Etiket_Blok_Sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["blok_id", "etiket", "grup", "N_2021", "N_2024", "MAD_2021", "MAD_2024", "dMAD"])
        for r in rows:
            w.writerow([r["blok_id"], r["etiket"], r["grup"], r["N_2021"], r["N_2024"],
                        f"{r['MAD_2021']:.5f}", f"{r['MAD_2024']:.5f}", f"{r['dMAD']:.5f}"])
    print("\nNot: 80 blok rastgele değil, gruplara göre seçildi (bir kısmı Benford sapması yüksek diye).")
    print("Bu yüzden 0/1 karşılaştırması betimleyicidir; grup x etiket tablosu bu etkiyi gösterir.")


def main():
    import ee
    try:
        ee.Initialize(project=PROJECT_ID)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT_ID)
    grid = make_grid(*BBOX)
    print("2021 ve 2024 NDVI indiriliyor...")
    nd21, nd24 = download_ndvi(2021, grid), download_ndvi(2024, grid)
    rows = analyze(nd21, nd24, grid)
    S = summarize(rows)
    make_figures(S, rows)
    report(rows, S)
    print("\nŞekiller: Sekil8_Etiket_Benford.png, Sekil9_Etiket_MAD.png, Maket_Dogal.png, Maket_Yapilasma.png")


if __name__ == "__main__":
    main()
