"""
DEĞİŞİM ADAYLARI - GÖZ KONTROLÜ SONUÇLARININ DEĞERLENDİRİLMESİ
Kullanım: Degisim_Etiketleme.csv içindeki 'etiket' sütununu doldurun (1 = yeni yapı/yapılaşma izi var,
0 = yok, boş = belirsiz/kullanılmaz); aynı klasörde çalıştırın:  python3 degisim_degerlendir.py

Yöntem (tabakalı örnekleme): her grup (her_ikisi, yalniz_benford, yalniz_bu, isaretsiz) için örnekteki
"evet" oranı p_g bulunur; gruptaki tüm blok sayısıyla N_g çarpılarak tahmini gerçek-evet sayısı Y_g = p_g * N_g elde edilir.
Bir yöntemin işaretlediği gruplar için:  Kesinlik = ΣY_g / ΣN_g   ;   Duyarlılık = ΣY_g / (tüm gruplar ΣY_g).
Belirsizlik: her grup içinde etiketli örnek yerine koyarak 2000 kez yeniden örneklenir (%95 aralık).
"""
import csv
import numpy as np

GR = ("her_ikisi", "yalniz_benford", "yalniz_bu", "isaretsiz")
METOT = {"Benford (Δχ²düz)": ("her_ikisi", "yalniz_benford"),
         "BU (ΔBU)": ("her_ikisi", "yalniz_bu"),
         "Benford VE BU": ("her_ikisi",)}

et = {r["blok_id"]: r["etiket_1_yeni_yapi_0_yok"].strip() for r in csv.DictReader(open("Degisim_Etiketleme.csv", encoding="utf-8-sig"))}
anahtar = list(csv.DictReader(open("Degisim_Anahtar.csv", encoding="utf-8-sig")))
Ntot = {g: 0 for g in GR}; lab = {g: [] for g in GR}
for r in anahtar:
    g = r["grup"]; Ntot[g] = int(r["grup_toplam"])
    if et.get(r["blok_id"]) in ("0", "1"):
        lab[g].append(int(et[r["blok_id"]]))

print("Grup | toplam blok | etiketli örnek | örnekte evet")
for g in GR:
    print(f"{g:15s} | {Ntot[g]:5d} | {len(lab[g]):3d} | {sum(lab[g])}")
if any(len(lab[g]) == 0 for g in GR if Ntot[g] > 0):
    raise SystemExit("Bazı gruplarda etiket yok; önce etiketleri doldurun.")

def Yhat(labels):
    return {g: (np.mean(labels[g]) * Ntot[g] if len(labels[g]) else 0.0) for g in GR}

def metrikler(Y):
    tot = sum(Y.values()); out = {}
    for m, gs in METOT.items():
        n = sum(Ntot[g] for g in gs); y = sum(Y[g] for g in gs)
        p = y / n if n else np.nan; r = y / tot if tot else np.nan
        f = 2 * p * r / (p + r) if p and r and (p + r) else np.nan
        out[m] = (p, r, f)
    return out

pt = metrikler(Yhat(lab))
rng = np.random.default_rng(0); boots = []
for _ in range(2000):
    bl = {g: list(rng.choice(lab[g], size=len(lab[g]), replace=True)) if lab[g] else [] for g in GR}
    boots.append(metrikler(Yhat(bl)))
print("\nYöntem | Kesinlik | Duyarlılık | F1  (nokta tahmini [%95 aralık])")
for m in METOT:
    cells = []
    for k in range(3):
        v = np.array([b[m][k] for b in boots], dtype=float)
        cells.append(f"{pt[m][k]:.2f} [{np.nanpercentile(v,2.5):.2f}-{np.nanpercentile(v,97.5):.2f}]")
    print(f"{m:18s} | " + " | ".join(cells))
print("\nFark (Benford - BU):")
for k, nm in enumerate(("Kesinlik", "Duyarlılık", "F1")):
    d = np.array([b["Benford (Δχ²düz)"][k] - b["BU (ΔBU)"][k] for b in boots], dtype=float)
    print(f"{nm:11s}: {pt['Benford (Δχ²düz)'][k]-pt['BU (ΔBU)'][k]:+.2f} [{np.nanpercentile(d,2.5):+.2f}, {np.nanpercentile(d,97.5):+.2f}]")
print("\nAralık sıfırı içeriyorsa Benford ile BU arasında fark gösterilememiştir. Duyarlılık, işaretsiz gruptan "
      "gelen az sayıdaki 'evet'e çok duyarlıdır; kontrol grubunda 'evet' yoksa duyarlılık fazla iyimser çıkar.")
