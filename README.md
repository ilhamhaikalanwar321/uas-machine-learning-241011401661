# Tugas UAS: K-Means, PCA, & Q-Learning

**Mata Kuliah:** Machine Learning  
**Nama:** Ilham Haikal Anwar  
**NIM:** 241011401661  
**Kelas:** Reg B / Reg C  
**Random State:** `61` (2 digit terakhir NIM)

---

## 📁 Struktur Repositori

```text
uas-machine-learning-241011401661/
├── README.md              # Dokumentasi, tahapan pengerjaan, penggunaan, dan ringkasan hasil
├── tugas_UAS.ipynb        # Notebook utama (sudah dijalankan lengkap dengan seluruh output & grafik)
├── Kopi_Data.csv          # Dataset pelanggan kedai kopi (120 baris, 2 fitur)
├── Smartphone_Data.csv    # Dataset spesifikasi smartphone (120 baris, 7 fitur)
└── Maze_Map.csv           # Peta labirin 7x9 untuk Q-Learning (dengan sel lumpur 'M')
```

---

## 📊 Ringkasan Hasil

### Bagian A – K-Means Clustering (`Kopi_Data.csv`)
- **Scaling:** `StandardScaler` (`mean_ = [13.125, 63.925]`, `std_ = [6.994, 35.101]`).
- **Sensitivitas Inisialisasi:** Pada $K=4$ dengan 10 `random_state` (61–70), 9 percobaan konvergen ke inertia `23.6910`, sementara `rs=63` terjebak di *local minimum* `45.7919`. Fungsi `kmeans_best` memilih model dengan inertia terkecil.
- **K Terpilih:** **$K = 4$** (didukung oleh Elbow Method dan Silhouette Score tertinggi = **`0.6325`**).
- **Segmen Pelanggan:**
  - Cluster 0: *Pelanggan Loyal Premium* (31 pelanggan)
  - Cluster 1: *Pelanggan Sesekali Royal* (24 pelanggan)
  - Cluster 2: *Pelanggan Rutin Hemat* (35 pelanggan)
  - Cluster 3: *Pelanggan Kasual / Jarang* (30 pelanggan)
- **Prediksi Pelanggan Baru:** P1→C2, P2→C3, P3→C1, P4→C0, P5→C1 (posisi P5 paling meragukan karena selisih jarak ke dua centroid terdekat hanya `0.1689`).

### Bagian B – PCA + K-Means (`Smartphone_Data.csv`)
- **Explained Variance PCA:**
  - `PC1 = 44.52%`, `PC2 = 34.43%` → **2 komponen = `78.95%`** informasi.
  - Dibutuhkan **3 komponen** (`85.81%`) untuk melampaui batas 80%.
- **K Terpilih pada Ruang PCA:** **$K = 4$** (Silhouette Score = **`0.7101`**, Inertia = `57.9624`).
- **Perbandingan PCA vs 7 Fitur Asli:** `118/120` smartphone (**98.33%**) dikelompokkan sama; hanya **2 data (1.67%)** yang berbeda.
- **Segmen Smartphone:**
  - Cluster 0: *Mid-Range Kamera / Ringan* (32 HP)
  - Cluster 1: *Powerhouse / Baterai Jumbo* (30 HP)
  - Cluster 2: *Flagship* (28 HP)
  - Cluster 3: *Entry-Level* (30 HP)

### Bagian C – Q-Learning (`Maze_Map.csv`)
- **Labirin:** Ukuran $7 \times 9$, `S` di `(0, 0)`, `G` di `(6, 0)`, `M` (lumpur, reward `-10`) di `(3, 1)`.
- **Random Agent (1000 episode):** 54 `goal`, 918 `hole`, 28 `time out`.
- **Q-Learning Training (500 episode, `alpha=0.1`, `gamma=0.9`, `epsilon_decay=0.99`):**
  - Rata-rata reward 50 episode pertama: **`-40.92`** → 50 episode terakhir: **`+7.92`**.
  - Mulai konsisten mencapai `G` (≥ 90%) pada episode **151–200**.
- **Jalur Optimal yang Dipelajari (`mud_reward=-10`):**
  - **10 langkah**, **Total Reward = `+11`**, **tidak melewati lumpur** (`(0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (3,2) → (4,2) → (4,1) → (4,0) → (5,0) → (6,0)`).
- **Eksperimen Reward Lumpur:**
  - `-1` & `-2` → melewati lumpur (8 langkah, reward `+13` dan `+12`).
  - `-5` & `-10` → memutar menghindari lumpur (10 langkah, reward `+11`).
  - Titik impas kedua jalur (total reward sama `+11`): `mud_reward = -3`.

### Bagian D & Bonus
- Jawaban konsep (*supervised/unsupervised/RL*, *inertia vs silhouette*, *PCA*, *exploration vs exploitation*, *reward hacking*) tersedia lengkap di notebook.
- **Bonus (`scikit-learn`):** Implementasi NumPy buatan sendiri menghasilkan inertia, silhouette score, dan *explained variance ratio* yang konsisten dengan `scikit-learn`.

---

## 🛠️ Tahapan Pengerjaan

1. **Implementasi Mandiri (NumPy):** Menulis class `StandardScaler`, `KMeans`, `silhouette_score`, `PCA`, `GridWorld`, `QLearning`, dan fungsi `draw_grid`.
2. **Bagian A (K-Means):** Eksplorasi `Kopi_Data.csv`, scaling, uji sensitivitas inisialisasi (`kmeans_best`), evaluasi Elbow & Silhouette, profiling segmen, dan prediksi pelanggan baru.
3. **Bagian B (PCA + K-Means):** Analisis korelasi `Smartphone_Data.csv`, perhitungan *explained variance* & *scree plot*, reduksi dimensi ke 2D, evaluasi clustering di ruang PCA vs 7D, profiling z-score, biplot, dan prediksi HP baru.
4. **Bagian C (Q-Learning):** Modifikasi `GridWorld` untuk sel lumpur `M`, simulasi random agent, training Q-Learning, visualisasi policy & jalur, eksperimen reward lumpur (`-1, -2, -5, -10, -3`), serta eksperimen hyperparameter (`alpha` & `epsilon_decay`).
5. **Bagian D & Bonus:** Menjawab pertanyaan konseptual dan membandingkan implementasi NumPy dengan `scikit-learn`.

---

## 🚀 Cara Penggunaan

1. **Clone repositori:**
   ```bash
   git clone git@github.com:ilhamhaikalanwar321/uas-machine-learning-241011401661.git
   cd uas-machine-learning-241011401661
   ```
2. **Install dependensi:**
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter nbconvert
   ```
3. **Buka atau jalankan notebook:**
   ```bash
   jupyter notebook tugas_UAS.ipynb
   ```
   Atau jalankan ulang seluruh sel dari terminal:
   ```bash
   python -m nbconvert --to notebook --execute --inplace tugas_UAS.ipynb
   ```
