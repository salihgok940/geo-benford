# -*- coding: utf-8 -*-
"""
Geo-Benford: YENİ VE BAĞIMSIZ SINAV (ön kayıtlı)

Amaç: Bodrum'da en umut verici çıkan sonucu ("Benford ve BU birlikte işaretlediğinde 5 bloğun 5'inde
yeni yapı var") Bodrum'u hiç görmemiş yeni bölgelerde, sonuca bakmadan önce yazılmış kurallarla sınamak.
Ek olarak Google Dynamic World uydu arazi haritasıyla elle etiketlemeden bağımsız ikinci bir kontrol yapar.

Bu dosya geobenford_final.py ile aynı klasörde olmalıdır. Colab'da:
    !python yeni_sinav.py
Çıktılar:
    Yeni_Etiketleme.csv   -> kör etiketleme dosyası (grup bilgisi YOK)
    Yeni_Anahtar.csv      -> grup ve bölge anahtarı (etiketleme bitene kadar AÇMAYIN)
    DW_Kontrol.csv        -> Dynamic World'e göre blok bazında "yapı olasılığı" değişimi
    Konsol özeti          -> ön kayıt metni, grup sayıları, Dynamic World karşılaştırması
"""
import csv

import ee
import numpy as np

import geobenford_final as gb

# ==============================================================================
# ÖN KAYIT (sonuçlara bakmadan önce yazıldı; çalıştırdıktan sonra DEĞİŞTİRMEYİN)
# ==============================================================================
ON_KAYIT = """
ÖN KAYIT - Geo-Benford bağımsız sınav (yazılış: Aralık 2026, sonuçlar görülmeden önce)
1. Eşikler Bodrum'dan DONDURULMUŞTUR ve yeni bölgelerde yeniden hesaplanmaz:
   Benford adayı: Δχ²düz >= 12.31   |   BU adayı: ΔBU >= 0.0389   (2024 - 2021)
2. Başlangıç: ESA WorldCover 2021'e göre en az %80 doğal (ağaç, çalı, çayır) ve iki yılda da test edilebilir bloklar.
3. Örnekleme (her bölgede, tohum 2026): 'her_ikisi' grubunun tamamı (en fazla 12), 'yalniz_benford' 6,
   'yalniz_bu' 6, 'isaretsiz' 10 blok. Etiketleyici grubu ve bölgeyi görmez.
4. Etiket kuralları Bodrum ile aynıdır (Ek-5). Etiketler sonuç görüldükten sonra değiştirilmez.
5. ANA HİPOTEZ: 'her_ikisi' grubunda yeni yapı oranı, 'isaretsiz' grubundan yüksektir.
   Karar: fark > 0 ve %95 güven aralığının alt sınırı > 0 ise "desteklendi", aksi halde "desteklenmedi".
6. İKİNCİL: Benford'un ve BU'nun ağırlıklı kesinliği; Benford - BU farkı (yalnızca betimleyici).
7. DYNAMIC WORLD KONTROLÜ: blok ortalaması 'built' olasılığındaki artış (2024 - 2021) >= 0.10 ise
   "otomatik yeni yapı işareti". Elle verilen etiketlerle uyumu (AUC) Bodrum'un 80 bloğunda raporlanır.
"""

T_CHI, T_BU = 12.31, 0.0389          # Bodrum'dan dondurulmuş eşikler
DW_ESIK = 0.10
SEED = 2026
ORNEK = {"her_ikisi": 12, "yalniz_benford": 6, "yalniz_bu": 6, "isaretsiz": 10}   # "her_ikisi" = en fazla
GRUPLAR = ("her_ikisi", "yalniz_benford", "yalniz_bu", "isaretsiz")

# Bodrum ile aynı boyutta (0,13° x 0,115°) yeni bölgeler. Kıyıya taşan veya doğal blok sayısı 40'tan az
# çıkan bölge otomatik atlanır; istenirse koordinatlar değiştirilebilir (değişiklik çalıştırmadan ÖNCE yapılmalı).
BOLGELER = {
    "Milas_Gulluk":  (27.55, 37.20, 27.68, 37.315),
    "Didim_Akbuk":   (27.36, 37.36, 27.49, 37.475),
    "Marmaris":      (28.18, 36.80, 28.31, 36.915),
}
BODRUM = (27.32, 37.00, 27.45, 37.115)


# ------------------------------------------------------------------------------
def dw_built(grid, year):
    """Dynamic World 'built' (yapı) olasılığının yaz ortalaması, ana kodla aynı ızgarada."""
    roi = ee.Geometry.Rectangle(list(grid["bounds"]), proj="EPSG:4326", geodesic=False)
    img = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(roi)
           .filterDate(f"{year}-{gb.MONTHS[0]}", f"{year}-{gb.MONTHS[1]}")
           .select("built").mean().rename("built"))
    return gb.fetch_bands(img, ["built"], grid)["built"]


def blok_ortalama(a, g=gb.GRID_SIZE):
    a = gb.crop_to_blocks(a, g)
    gr, gc = a.shape[0] // g, a.shape[1] // g
    t = a.reshape(gr, g, gc, g)
    n = np.isfinite(t).sum(axis=(1, 3))
    s = np.nansum(t, axis=(1, 3))
    out = s / np.maximum(n, 1)
    out[n < 0.5 * g * g] = np.nan
    return out


def gruplar(r21, r24, fr):
    base = (gb.class_mask(fr, gb.NATURAL, gb.PURITY_CHANGE) & np.isfinite(r21["chi2_adj"])
            & np.isfinite(r24["chi2_adj"]) & np.isfinite(r21["bu"]) & np.isfinite(r24["bu"]))
    d_chi, d_bu = r24["chi2_adj"] - r21["chi2_adj"], r24["bu"] - r21["bu"]
    fc, fb = base & (d_chi >= T_CHI), base & (d_bu >= T_BU)
    s = np.full(base.shape, -1)
    s[base] = 3; s[fb] = 2; s[fc] = 1; s[fc & fb] = 0
    return s, d_chi, d_bu, base


def merkez(grid, r, c, g=gb.GRID_SIZE):
    dx, dy = grid["transform"][0], -grid["transform"][4]
    lon0, lat0 = grid["transform"][2], grid["transform"][5]
    return lat0 - (r + 0.5) * g * dy, lon0 + (c + 0.5) * g * dx


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def bolge_isle(ad, bbox):
    R = gb.load_region(ad, bbox, (2021, 2024))
    r21 = gb.analyze(R[2021]["NDVI"], R[2021]["NDBI"])
    r24 = gb.analyze(R[2024]["NDVI"], R[2024]["NDBI"])
    fr = gb.wc_block_fractions(R["wc"], gb.GRID_SIZE)
    s, d_chi, d_bu, base = gruplar(r21, r24, fr)
    dw = blok_ortalama(dw_built(R["grid"], 2024)) - blok_ortalama(dw_built(R["grid"], 2021))
    dw = dw[: s.shape[0], : s.shape[1]]
    return dict(grid=R["grid"], s=s, d_chi=d_chi, d_bu=d_bu, base=base, dw=dw)


def bodrum_dw_kontrol():
    """Bodrum'daki 80 elle etiketli blokta Dynamic World ile uyum (etiketlerden bağımsız kontrol)."""
    try:
        et = {r["blok_id"]: r for r in csv.DictReader(open("Degisim_Etiketleme.csv", encoding="utf-8-sig"))}
    except FileNotFoundError:
        print("  Degisim_Etiketleme.csv bulunamadı; Bodrum kontrolü atlandı.")
        return
    grid = gb.make_grid(*BODRUM)
    dw = blok_ortalama(dw_built(grid, 2024)) - blok_ortalama(dw_built(grid, 2021))
    g = gb.GRID_SIZE
    rows, pos, neg = [], [], []
    for k, r in et.items():
        y = r["etiket_1_yeni_yapi_0_yok"].strip()
        if y not in ("0", "1"):
            continue
        dx, dy = grid["transform"][0], -grid["transform"][4]
        lon0, lat0 = grid["transform"][2], grid["transform"][5]
        rr = int(round((lat0 - float(r["enlem"])) / (g * dy) - 0.5))
        cc = int(round((float(r["boylam"]) - lon0) / (g * dx) - 0.5))
        v = dw[rr, cc] if 0 <= rr < dw.shape[0] and 0 <= cc < dw.shape[1] else np.nan
        rows.append((k, y, v))
        if np.isfinite(v):
            (pos if y == "1" else neg).append(v)
    with open("DW_Kontrol.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["blok_id", "elle_etiket", "dw_built_artis"])
        for k, y, v in rows:
            w.writerow([k, y, f"{v:.4f}" if np.isfinite(v) else ""])
    tp = sum(v >= DW_ESIK for v in pos); fp = sum(v >= DW_ESIK for v in neg)
    print(f"  Elle etiket 1 olan bloklar (n={len(pos)}): DW artış ortalaması {np.mean(pos):+.3f}")
    print(f"  Elle etiket 0 olan bloklar (n={len(neg)}): DW artış ortalaması {np.mean(neg):+.3f}")
    print(f"  AUC (DW artışı, elle etiketi ne kadar ayırıyor): {auc(pos, neg):.2f}  (0,5 = şans, 1 = tam uyum)")
    print(f"  DW eşiği ({DW_ESIK}) ile: etiket 1'lerin {tp}/{len(pos)}'i, etiket 0'ların {fp}/{len(neg)}'i işaretlendi.")


def main():
    try:
        ee.Initialize(project=gb.PROJECT_ID)
    except Exception:
        ee.Authenticate(auth_mode="notebook")
        ee.Initialize(project=gb.PROJECT_ID)
    print(ON_KAYIT)

    print("=== 1) Bodrum: elle etiketlerin Dynamic World ile kontrolü ===")
    bodrum_dw_kontrol()

    print("\n=== 2) Yeni bölgelerde değişim taraması (Bodrum eşikleriyle) ===")
    rng = np.random.default_rng(SEED)
    ornek = []
    for ad, bbox in BOLGELER.items():
        B = bolge_isle(ad, bbox)
        nbase = int(B["base"].sum())
        if nbase < 40:
            print(f"{ad}: doğal başlangıç bloğu {nbase} (<40), bölge atlandı.")
            continue
        say = {gname: int((B["s"] == k).sum()) for k, gname in enumerate(GRUPLAR)}
        print(f"{ad}: doğal blok {nbase} | " + ", ".join(f"{k}={v}" for k, v in say.items()))
        for k, gname in enumerate(GRUPLAR):
            idx = np.argwhere(B["s"] == k)
            n = len(idx)
            sec = rng.choice(n, size=min(ORNEK[gname], n), replace=False) if n else []
            for j in sec:
                r, c = idx[j]
                lat, lon = merkez(B["grid"], r, c)
                ornek.append(dict(bolge=ad, grup=gname, grup_toplam=n, enlem=lat, boylam=lon,
                                  d_chi=float(B["d_chi"][r, c]), d_bu=float(B["d_bu"][r, c]),
                                  dw=float(B["dw"][r, c]) if np.isfinite(B["dw"][r, c]) else np.nan))
        # Dynamic World ile otomatik karşılaştırma (tüm bloklar, elle etiket gerekmez)
        for k, gname in enumerate(GRUPLAR):
            v = B["dw"][(B["s"] == k) & np.isfinite(B["dw"])]
            if len(v):
                print(f"    DW: {gname:15s} n={len(v):4d}  'yapı artışı >= {DW_ESIK}' oranı %{100*np.mean(v >= DW_ESIK):5.1f}")

    if not ornek:
        print("Hiçbir bölge yeterli doğal blok vermedi; BOLGELER koordinatlarını değiştirin.")
        return
    rng.shuffle(ornek)
    with open("Yeni_Etiketleme.csv", "w", newline="", encoding="utf-8-sig") as f1, \
         open("Yeni_Anahtar.csv", "w", newline="", encoding="utf-8-sig") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["blok_id", "enlem", "boylam", "harita_baglantisi", "etiket_1_yeni_yapi_0_yok", "not"])
        w2.writerow(["blok_id", "bolge", "grup", "grup_toplam", "d_chi2", "d_bu", "dw_built_artis"])
        for i, o in enumerate(ornek, 1):
            link = (f"https://www.google.com/maps/@?api=1&map_action=map&center={o['enlem']:.6f},"
                    f"{o['boylam']:.6f}&zoom=18&basemap=satellite")
            w1.writerow([i, f"{o['enlem']:.6f}", f"{o['boylam']:.6f}", link, "", ""])
            w2.writerow([i, o["bolge"], o["grup"], o["grup_toplam"], f"{o['d_chi']:.3f}", f"{o['d_bu']:.4f}",
                         f"{o['dw']:.4f}" if np.isfinite(o["dw"]) else ""])
    print(f"\nKör etiketleme için {len(ornek)} blok yazıldı: Yeni_Etiketleme.csv. "
          "Yeni_Anahtar.csv'yi etiketleme bitene kadar açmayın. Sonra: !python yeni_sinav_degerlendir.py")


if __name__ == "__main__":
    main()
