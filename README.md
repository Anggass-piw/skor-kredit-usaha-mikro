# skor-kredit-usaha-mikro

Credit scoring usaha mikro: binning WOE/IV, regresi logistik berbasis WOE, konversi ke skor kredit (PDO 20), dan tier risiko dengan rekomendasi keputusan.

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
