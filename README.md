# skor-kredit-usaha-mikro

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Ekonomi%20%26%20UMKM-EC4899?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Credit scoring usaha mikro: binning WOE/IV, regresi logistik berbasis WOE, konversi ke skor kredit (PDO 20), dan tier risiko dengan rekomendasi keputusan.

![Preview skor-kredit-usaha-mikro](assets/preview.png)

## Struktur Proyek

```
skor-kredit-usaha-mikro/
├── .gitignore
├── requirements.txt
├── data/
│   ├── micro_loan_sample.csv
├── models/
├── src/
│   ├── risk_tier.py
│   ├── scorecard_logreg.py
│   ├── woe_iv.py
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/woe_iv.py
python src/scorecard_logreg.py
python src/risk_tier.py
```

Model tersimpan di `models/scorecard.joblib`.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
