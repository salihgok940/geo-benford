# -*- coding: utf-8 -*-
"""
Yeni bağımsız sınavın değerlendirilmesi (ön kayıttaki kurallarla).
Yeni_Etiketleme.csv (doldurulmuş) ve Yeni_Anahtar.csv aynı klasörde olmalı:
    !python yeni_sinav_degerlendir.py

Her bölge x grup ayrı bir tabakadır. Tabakadaki yeni yapı oranı p, tabakanın bölgedeki blok sayısı N ile
çarpılarak bölgeye yayılır (ağırlıklandırma). %95 güven aralığı, tabakalar içinde 5000 kez yeniden örneklemeyle
(bootstrap) bulunur.
"""
import csv
from collections import defaultdict

import numpy as np

et = {r["blok_id"]: r["etiket_1_yeni_yapi_0_yok"].strip()
      for r in csv.DictReader(open("Yeni_Etiketleme.csv", encoding="utf-8-sig"))}
an = list(csv.DictReader(open("Yeni_Anahtar.csv", encoding="utf-8-sig")))

N, lab, dw = {}, defaultdict(list), defaultdict(list)
for r in an:
    key = (r["bolge"], r["grup"])
    N[key] = int(r["grup_toplam"])
    if et.get(r["blok_id"]) in ("0", "1"):
        lab[key].append(int(et[r["blok_id"]]))
        if r["dw_built_artis"]:
            dw[int(et[r["blok_id"]])].append(float(r["dw_built_artis"]))

print("Bölge | grup | bölgedeki blok | etiketli | yeni yapı")
for key in sorted(N):
    print(f"{key[0]:13s} | {key[1]:15s} | {N[key]:5d} | {len(lab[key]):3d} | {sum(lab[key])}")
bos = [k for k in N if N[k] > 0 and not lab[k]]
if bos:
    print("Uyarı: etiketi olmayan tabakalar hesaba katılmadı:", bos)


def oran(L, gruplar):
    """Seçilen grupların ağırlıklı yeni yapı oranı (tüm bölgeler birlikte)."""
    keys = [k for k in N if k[1] in gruplar and L.get(k)]
    n = sum(N[k] for k in keys)
    return sum(np.mean(L[k]) * N[k] for k in keys) / n if n else np.nan


OLCU = {
    "İki yöntem birlikte (her_ikisi)": ("her_ikisi",),
    "İşaretsiz": ("isaretsiz",),
    "Benford kesinliği": ("her_ikisi", "yalniz_benford"),
    "BU kesinliği": ("her_ikisi", "yalniz_bu"),
}

nokta = {m: oran(lab, g) for m, g in OLCU.items()}
rng = np.random.default_rng(0)
B = []
for _ in range(5000):
    Lb = {k: list(rng.choice(v, size=len(v))) for k, v in lab.items() if v}
    B.append({m: oran(Lb, g) for m, g in OLCU.items()})


def ga(f):
    v = np.array([f(b) for b in B], float)
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


print("\nÖlçü | tahmin | %95 güven aralığı")
for m in OLCU:
    lo, hi = ga(lambda b, m=m: b[m])
    print(f"{m:32s} | %{100*nokta[m]:5.1f} | %{100*lo:5.1f} – %{100*hi:5.1f}")

fark = nokta["İki yöntem birlikte (her_ikisi)"] - nokta["İşaretsiz"]
lo, hi = ga(lambda b: b["İki yöntem birlikte (her_ikisi)"] - b["İşaretsiz"])
karar = "DESTEKLENDİ" if (fark > 0 and lo > 0) else "DESTEKLENMEDİ"
print(f"\nANA HİPOTEZ (her_ikisi > işaretsiz): fark = {100*fark:+.1f} puan, %95 GA [{100*lo:+.1f}, {100*hi:+.1f}] -> {karar}")

fb = nokta["Benford kesinliği"] - nokta["BU kesinliği"]
lo, hi = ga(lambda b: b["Benford kesinliği"] - b["BU kesinliği"])
print(f"İkincil (betimleyici) Benford - BU kesinlik farkı: {100*fb:+.1f} puan, %95 GA [{100*lo:+.1f}, {100*hi:+.1f}]")

if dw[0] and dw[1]:
    a = float(np.mean([(p > n) + 0.5 * (p == n) for p in dw[1] for n in dw[0]]))
    print(f"\nDynamic World ile elle etiketlerin uyumu (yeni bölgeler): AUC = {a:.2f} "
          f"(etiket 1: n={len(dw[1])}, etiket 0: n={len(dw[0])})")
