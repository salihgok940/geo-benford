# Geo-Benford

Sentinel-2 uydu görüntülerinde **Benford Yasası** ile doğal alanlardaki yeni yapılaşma adaylarının belirlenmesi.
TÜBİTAK lise araştırma projesi.

Bitki örtüsü indeksinin (NDVI) komşu pikseller arasındaki değişim oranı hesaplanır, bu sayıların ilk rakamları
320 m × 320 m bloklarda sayılır ve Benford dağılımından sapma (ki-kare, MAD) ölçülür. Yöntem Bodrum, Ankara/Polatlı
ve Erzurum/Palandöken'de sınanmış; 2021–2024 değişim adayları Bodrum'da ve önceden yazılmış kurallarla üç yeni bölgede
(Milas/Güllük, Didim/Akbük, Marmaris) kör görsel etiketlemeyle doğrulanmıştır.

## Klasörler

| Dosya | Görevi |
|---|---|
| `kod/geobenford_final.py` | Ana analiz: veri indirme, Benford hesabı, bölgeler arası sınama, değişim adayları, şekiller |
| `kod/degisim_degerlendir.py` | Bodrum etiketlerine göre ağırlıklı kesinlik, duyarlılık ve güven aralıkları |
| `kod/benford_etiket_grafik.py` | Etiket 0 ve 1 gruplarının ilk rakam dağılımı ve MAD karşılaştırması |
| `kod/yeni_sinav.py` | Ön kayıtlı bağımsız sınav (3 yeni bölge) ve Google Dynamic World kontrolü |
| `kod/yeni_sinav_degerlendir.py` | Bağımsız sınavın değerlendirmesi |
| `veri/Degisim_Etiketleme.csv`, `veri/Degisim_Anahtar.csv` | Bodrum: elle etiketlenen 80 blok ve grup anahtarı |
| `veri/Yeni_Etiketleme.csv`, `veri/Yeni_Anahtar.csv` | Bağımsız sınav: elle etiketlenen 88 blok ve grup anahtarı |

Etiketler: 1 = 2021–2024 arasında yeni yapı veya yapılaşma izi (bina, yol, kazı), 0 = yok, boş = belirsiz.

## Çalıştırma (Google Colab)

1. Google Earth Engine için bir Google Cloud projesi açın ve Earth Engine API'yi etkinleştirin.
2. `geobenford_final.py` ve `benford_etiket_grafik.py` içindeki `PROJECT_ID = "YOUR_PROJECT_ID"` satırına kendi proje adınızı yazın.
3. Kod ve veri dosyalarını aynı Colab klasörüne yükleyip çalıştırın:
   ```
   !python geobenford_final.py
   !python degisim_degerlendir.py
   !python benford_etiket_grafik.py
   !python yeni_sinav_degerlendir.py
   ```
Rastgelelik tohumları sabittir; aynı kod aynı sonuçları üretir.

## Veri kaynakları

- Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED), Avrupa Uzay Ajansı / Copernicus
- ESA WorldCover 10 m 2021 v200 (Zanaga vd., 2022), CC BY 4.0
- Google Dynamic World V1 (Brown vd., 2022), CC BY 4.0

## Not

İşaretlenen bloklar "doğal alanda yeni yapılaşma adayı"dır; imar ve ruhsat verisi kullanılmadığı için yasal durumları bilinmez.
Yapay zekâ araçlarının kullanımı proje raporundaki beyanda açıklanmıştır.
