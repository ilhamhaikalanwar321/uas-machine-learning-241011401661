<div align="center">

# 🚀 Tugas UAS - Machine Learning (2026_class)

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=38BDF8&center=true&vCenter=true&width=720&lines=K-Means+Clustering+%7C+PCA+Dimensionality+Reduction;Tabular+Q-Learning+Reinforcement+Learning;Implemented+from+Scratch+with+NumPy+%26+Matplotlib)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

<p>
  <a href="#identitas-mahasiswa">Identitas</a> •
  <a href="#ketentuan-dan-standar-implementasi">Ketentuan</a> •
  <a href="#struktur-repositori">Struktur Repo</a> •
  <a href="#ringkasan-metodologi-dan-hasil">Ringkasan Hasil</a> •
  <a href="#cara-menjalankan-proyek">Cara Menjalankan</a>
</p>

</div>

---

Repositori ini berisi penyelesaian **Tugas Ujian Akhir Semester (UAS)** untuk mata kuliah Machine Learning. Project ini mencakup alur lengkap implementasi algoritma Unsupervised Learning dan Reinforcement Learning secara mandiri menggunakan NumPy, mulai dari pemrosesan data awal (data preprocessing), reduksi dimensi (PCA), pengelompokan data (K-Means Clustering), pelatihan agen cerdas (Tabular Q-Learning), hingga evaluasi dan perbandingan performa model.

> [!IMPORTANT]
> Seluruh model dan metrik evaluasi utama (`StandardScaler`, `KMeans`, `silhouette_score`, `PCA`, `GridWorld`, `QLearning`, dan `draw_grid`) diimplementasikan **secara mandiri menggunakan NumPy** tanpa `scikit-learn`. Penggunaan `scikit-learn` hanya dilakukan pada bagian **Bonus** sebagai pembanding validasi.

---

## Identitas Mahasiswa

| Atribut | Keterangan |
|---|---|
| Nama | Ilham Haikal Anwar |
| NIM | 241011401661 |
| Kelas | Reguler C |
| Mata Kuliah | Machine Learning |
| Random State | `61` (2 digit terakhir NIM untuk reprodusibilitas) |
| Instagram | [@ilhamhaikal.a](https://www.instagram.com/ilhamhaikal.a/) |
| Email | [84ilhamhaikalanwar@gmail.com](mailto:84ilhamhaikalanwar@gmail.com) |

---

## Ketentuan dan Standar Implementasi

1. **Implementasi Mandiri (From Scratch):** Semua algoritma inti dibangun menggunakan operasi vektor dan matriks `NumPy` tanpa bergantung pada library ML tingkat tinggi.
2. **Reprodusibilitas Penuh:** Seluruh eksperimen acak (inisialisasi centroid K-Means, simulasi Random Agent, dan pelatihan Q-Learning) dikunci menggunakan `RANDOM_STATE = 61`.
3. **Alur Pipeline Konsisten:** Data baru melewati urutan transformasi yang identik dengan data latih (`StandardScaler -> PCA -> KMeans`) untuk mencegah *data leakage* dan distorsi skala.
4. **Notebook Terverifikasi:** Seluruh sel di dalam `tugas_UAS.ipynb` telah dijalankan ulang dari awal hingga akhir (`Run All`) dengan seluruh tabel dan grafik tersimpan lengkap.

---

## Struktur Repositori

```text
uas-machine-learning-241011401661/
├── README.md              # Dokumentasi proyek, ketentuan, dan ringkasan hasil
├── tugas_UAS.ipynb        # Notebook utama (sudah dijalankan lengkap dengan output dan grafik)
├── Kopi_Data.csv          # Dataset pelanggan kedai kopi (120 baris, 2 fitur)
├── Smartphone_Data.csv    # Dataset spesifikasi smartphone (120 baris, 7 fitur)
└── Maze_Map.csv           # Peta labirin 7x9 untuk Q-Learning (dengan sel lumpur 'M')
```

---

## Ringkasan Metodologi dan Hasil

### Bagian A – K-Means Clustering (`Kopi_Data.csv`)

Segmentasi 120 pelanggan kedai kopi berdasarkan jumlah kunjungan per bulan (`Kunjungan`) dan rata-rata belanja per kunjungan (`Belanja`).

- **Standardisasi (`StandardScaler`):** `mean_ = [13.125, 63.925]` dan `std_ = [6.994, 35.101]` agar kedua fitur memiliki skala seimbang.
- **Sensitivitas Inisialisasi (`kmeans_best`):** Dari 10 percobaan (`random_state` 61–70) pada `K = 4`, sebanyak 9 percobaan konvergen ke inertia `23.6910`, sedangkan `random_state = 63` terjebak di local minimum `45.7919`. Fungsi `kmeans_best` memilih model dengan inertia terkecil.
- **K Optimal Terpilih:** `K = 4` (didukung oleh Elbow Method dan puncak Silhouette Score sebesar **`0.6325`**).

<details>
<summary>Lihat Detail Profil Segmen Pelanggan dan Prediksi Data Baru (Bagian A)</summary>

| Cluster | Nama Segmen | Jumlah Pelanggan | Rata-rata Kunjungan | Rata-rata Belanja | Rekomendasi Promosi |
|---|---|---:|---:|---:|---|
| 0 | Pelanggan Loyal Premium | 31 | 13.87 kali/bln | Rp 75.81 rb | Kartu member VIP dan poin loyalitas ganda |
| 1 | Pelanggan Sesekali Royal | 24 | 10.33 kali/bln | Rp 121.79 rb | Paket bundling premium dan diskon transaksi besar |
| 2 | Pelanggan Rutin Hemat | 35 | 21.80 kali/bln | Rp 27.91 rb | Paket langganan kopi harian dan upselling add-on |
| 3 | Pelanggan Kasual / Jarang | 30 | 4.47 kali/bln | Rp 47.37 rb | Voucher comeback dan promo Beli 2 Gratis 1 |

- **Prediksi Pelanggan Baru:** P1 -> C2, P2 -> C3, P3 -> C1, P4 -> C0, P5 -> C1.
- **Posisi Paling Meragukan:** Pelanggan **P5** (`Kunjungan = 8`, `Belanja = 95`), karena selisih jaraknya ke dua centroid terdekat (C1 dan C0) hanya **`0.1689`**.

</details>

---

### Bagian B – PCA + K-Means (`Smartphone_Data.csv`)

Reduksi dimensi dan segmentasi 120 data smartphone berdasarkan 7 spesifikasi (`Harga`, `RAM`, `Storage`, `Kamera`, `Baterai`, `Berat`, `Layar`).

- **Explained Variance PCA:**
  - `PC1 = 44.52%` (tingkat performa dan kelas harga).
  - `PC2 = 34.43%` (dimensi fisik dan kapasitas baterai).
  - **2 Komponen = `78.95%`** informasi; dibutuhkan **3 komponen (`85.81%`)** untuk melampaui batas 80%.
- **Clustering pada Ruang PCA:** `K = 4` terpilih dengan Silhouette Score **`0.7101`** dan Inertia `57.9624`.
- **Konsistensi PCA vs 7 Fitur Asli:** `118/120` smartphone (**98.33%**) dikelompokkan ke segmen yang sama; hanya **2 data (1.67%)** yang berbeda.

<details>
<summary>Lihat Detail Profil Segmen Smartphone dan Prediksi HP Baru (Bagian B)</summary>

| Cluster | Nama Segmen | Jumlah HP | Karakteristik Utama |
|---|---|---:|---|
| 0 | Mid-Range Kamera / Ringan | 32 | Harga Rp 5.06 jt, kamera 85.12 MP, bodi paling ringan (178.09 g) |
| 1 | Powerhouse / Baterai Jumbo | 30 | RAM 14.13 GB, baterai terbesar (6228 mAh), layar 6.79 inci |
| 2 | Flagship | 28 | Harga tertinggi (Rp 14.71 jt), RAM 14.43 GB, kamera 130.36 MP |
| 3 | Entry-Level | 30 | Harga terjangkau (Rp 1.56 jt), RAM 3.23 GB, storage 45.87 GB |

- **Prediksi Smartphone Baru (`StandardScaler -> PCA -> KMeans`):**
  - **H1** -> Cluster 3 (Entry-Level)
  - **H2** -> Cluster 2 (Flagship)
  - **H3** -> Cluster 1 (Powerhouse / Baterai Jumbo)
  - **H4** -> Cluster 0 (Mid-Range Kamera / Ringan)

</details>

---

### Bagian C – Q-Learning (`Maze_Map.csv`)

Pencarian rute optimal oleh robot pada labirin `7 x 9` dari `S (0,0)` menuju `G (6,0)` dengan rintangan tembok `W`, lubang `H` (-20), dan sel lumpur `M` (-10).

- **Baseline Random Agent (1000 Episode):** `54` goal, `918` hole, `28` time out.
- **Training Q-Learning (500 Episode, `alpha=0.1`, `gamma=0.9`, `epsilon_decay=0.99`):**
  - Rata-rata total reward meningkat dari **`-40.92`** (50 episode awal) menjadi **`+7.92`** (50 episode akhir).
  - Agent mulai konsisten mencapai goal (>= 90%) pada **episode 151–200**.
- **Jalur Optimal (`mud_reward = -10`):** **10 langkah**, **Total Reward = `+11`**, **tidak melewati lumpur**.

<details>
<summary>Lihat Detail Rute Optimal, Eksperimen Reward Lumpur, dan Hyperparameter (Bagian C)</summary>

- **Rute Optimal yang Dipelajari:** `(0,0) -> (1,0) -> (2,0) -> (2,1) -> (2,2) -> (3,2) -> (4,2) -> (4,1) -> (4,0) -> (5,0) -> (6,0)`.
- **Eksperimen Variasi Reward Lumpur:**
  - `mud_reward = -1` dan `-2` -> melewati lumpur (8 langkah, reward `+13` dan `+12`).
  - `mud_reward = -5` dan `-10` -> memutar menghindari lumpur (10 langkah, reward `+11`).
  - Titik impas kedua jalur (reward sama `+11`): **`mud_reward = -3`**.
- **Eksperimen Hyperparameter:**
  - `alpha = 0.01` terlalu lambat untuk konvergen dalam 500 episode (`time out`).
  - `epsilon_decay = 0.999` mempertahankan eksplorasi terlalu tinggi hingga akhir training sehingga rata-rata reward training rendah (`-23.68`), meski jalur greedy saat evaluasi sudah optimal.

</details>

---

### Bagian D dan Bonus

- **Bagian D (Pemahaman Konsep):** Pembahasan lengkap mengenai perbedaan Supervised/Unsupervised/RL, kelemahan inertia vs kelebihan silhouette score, informasi yang hilang pada PCA, dilema exploration vs exploitation, serta bahaya reward hacking pada desain reward.
- **Bonus (`scikit-learn`):** Implementasi mandiri NumPy terbukti konsisten dengan `scikit-learn` pada nilai inertia (`23.6910`), silhouette score (`0.6325`), explained variance ratio (`[0.4452, 0.3443]`), dan pembagian cluster.

---

## Cara Menjalankan Proyek

1. **Clone repositori via SSH:**
   ```bash
   git clone git@github.com:ilhamhaikalanwar321/uas-machine-learning-241011401661.git
   cd uas-machine-learning-241011401661
   ```

2. **Install dependensi Python:**
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter nbconvert
   ```

3. **Buka atau jalankan ulang seluruh notebook:**
   ```bash
   jupyter notebook tugas_UAS.ipynb
   ```
   Atau eksekusi langsung melalui terminal:
   ```bash
   python -m nbconvert --to notebook --execute --inplace tugas_UAS.ipynb
   ```

---

<div align="center">
  <a href="https://www.instagram.com/ilhamhaikal.a/">
    <img src="https://img.shields.io/badge/Instagram-@ilhamhaikal.a-E4405F?style=for-the-badge&logo=instagram&logoColor=white" alt="Instagram" />
  </a>
  <a href="mailto:84ilhamhaikalanwar@gmail.com">
    <img src="https://img.shields.io/badge/Email-84ilhamhaikalanwar%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" />
  </a>
  <br /><br />
  <sub>Disusun oleh <b>Ilham Haikal Anwar</b> (241011401661) • Kelas Reguler C • UAS Machine Learning 2026</sub>
</div>
