# Dinomaly-Lite: Multi-Class Unsupervised Anomaly Detection (Baseline Awal)

Kode pendukung awal untuk topik:
**Pengembangan Model Multi-Class Unsupervised Anomaly Detection Ringan Berbasis Reconstruction Vision Transformer (Dinomaly) untuk Deteksi Cacat Produk Industri pada Dataset MVTec AD dan VisA.**

Penulis: Adine Alwafiena (NIM 242410102023)
Prodi Teknologi Informasi, Fakultas Ilmu Komputer, Universitas Jember

> **Status:** kode awal, mendukung sekitar 35-40% topik. Ini implementasi baseline yang **disederhanakan**, bukan replikasi penuh Dinomaly.

## Gambaran Singkat

Satu model dilatih hanya dengan citra normal dari beberapa kategori produk sekaligus (multi-class), lalu mendeteksi dan melokalisasi cacat.

| Komponen | Implementasi di repo ini |
|---|---|
| Encoder | DINOv2 ViT-S/14 (`dinov2_vits14`), dibekukan, tanpa register |
| Bottleneck | MLP dengan dropout 0,2 |
| Decoder | Transformer, attention standar (default 4 lapis) |
| Loss | 1 - cosine similarity dengan hard mining |
| Skor anomali | Jarak cosine encoder-decoder, dihaluskan Gaussian filter |

Hasil model dihitung per kelas, lalu skor citra diambil dari nilai `max` (dan sebagai pembanding, rata-rata 1% piksel tertinggi).

## Perbedaan dengan Paper Asli

- Decoder memakai attention standar, bukan linear attention.
- Encoder DINOv2 tanpa register (paper memakai DINOv2 dengan register).
- Belum ada contextual recentering (komponen tambahan Dinomaly2).
- Hard mining disederhanakan: kode ini menyimpan 90% titik dengan error tertinggi di tiap batch. Pada paper, gradien titik yang sudah direkonstruksi dengan baik dikurangi secara bertahap.
- Belum ada dataset VisA dan pengukuran FLOPs.

## Cara Menjalankan (Google Colab)

1. Buka `dinomaly_lite.ipynb` di Google Colab.
2. Pilih **Runtime > Change runtime type > T4 GPU**.
3. Siapkan dataset (bagian berikut), lalu sesuaikan path di sel 2.
4. Jalankan sel dari atas ke bawah. Pengaturan (`IMG`, `EPOCHS`, `DEC_DEPTH`) ada di sel training.

## Dataset

Dataset **MVTec AD** dapat diunduh dari situs resminya:
https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads

Atau gunakan salinan 3 kelas yang dipakai pada demo ini (Google Drive):
https://drive.google.com/drive/folders/1TXadE6kmS3upG_6PwhCqhyFjnZ6yEtQy?usp=drive_link

Untuk memakai salinan Drive di Colab, buat salinan folder ke My Drive masing-masing
(klik kanan > Make a copy), lalu sesuaikan path di sel 2 notebook.

Demo memakai 3 kelas: `bottle`, `cable`, `screw`. Susun folder seperti ini:

```
mvtec_mini/
  bottle/
    train/good/
    test/good/, test/<jenis_cacat>/
    ground_truth/<jenis_cacat>/
  cable/ ...
  screw/ ...
```

Path Google Drive di sel 2 perlu disesuaikan dengan lokasi dataset masing-masing.

## Hasil Awal

Subset 3 kelas MVTec AD, 20 epoch, resolusi 224 x 224, decoder 4 lapis (konfigurasi di notebook ini):

| Kelas | I-AUROC (max) | I-AUROC (top-k) | P-AUROC |
|---|---|---|---|
| bottle | 1,0000 | 1,0000 | 0,9874 |
| cable | 0,9799 | 0,9888 | 0,9860 |
| screw | 0,8313 | 0,8192 | 0,9841 |
| Rata-rata per kelas | 0,937 | 0,936 | 0,986 |

- Parameter terlatih: 8,28M dari total 30,34M.
- Kecepatan model murni (tanpa baca data dan Gaussian filter): 144,1 gambar/detik pada GPU Colab.
- Angka "GABUNGAN" di notebook (skor kelas dicampur) lebih rendah karena skala skor antar kelas berbeda. Untuk pelaporan dipakai rata-rata per kelas.

### Perbandingan Konfigurasi (dijalankan dengan mengubah `DEC_DEPTH` dan `IMG`)

| Konfigurasi | Parameter terlatih / total | I-AUROC | P-AUROC | Kecepatan |
|---|---|---|---|---|
| Decoder 2, 224 | 4,73M / 26,79M | 0,927 | 0,984 | 143,0 img/s |
| Decoder 4, 224 | 8,28M / 30,34M | 0,937 | 0,986 | 144,1 img/s |
| Decoder 8, 336 | 15,38M / 37,43M | 0,942 | 0,988 | 59,2 img/s |

## Catatan dan Keterbatasan

- Hanya 3 dari 15 kelas MVTec AD, jadi **tidak boleh dibandingkan langsung** dengan angka di paper.
- Tiap konfigurasi dijalankan sekali tanpa seed tetap. Hasil antar run bergeser sedikit (mis. kecepatan decoder 2 dan 4 hampir sama), jadi selisih kecil belum tentu bermakna.
- Konfigurasi decoder 8 mengubah dua faktor sekaligus (jumlah decoder dan resolusi), sehingga pengaruhnya belum terpisah.
- Kecepatan bergantung pada GPU yang dialokasikan Colab.

## Rencana Lanjutan

- Dukungan VisA dan seluruh 15 kelas MVTec AD
- Pengukuran FLOPs dan latensi dengan beberapa seed
- Memisahkan pengaruh resolusi dan kedalaman decoder
- Mendekati implementasi paper (linear attention, hard mining, DINOv2 dengan register)

## Referensi

- Guo, J., dkk. (2025a). Dinomaly: The less is more philosophy in multi-class unsupervised anomaly detection. CVPR. https://arxiv.org/abs/2405.14325
- Guo, J., dkk. (2025b). One Dinomaly2 detect them all: A unified framework for full-spectrum unsupervised anomaly detection. https://arxiv.org/abs/2510.17611
- He, H., dkk. (2024a). DiAD: A diffusion-based framework for multi-class anomaly detection. AAAI. https://arxiv.org/abs/2312.06607
- He, H., dkk. (2024b). MambaAD: Exploring state space models for multi-class unsupervised anomaly detection. NeurIPS. https://arxiv.org/abs/2404.06564
- Zhang, J., dkk. (2025). Exploring plain ViT features for multi-class unsupervised visual anomaly detection. Computer Vision and Image Understanding. https://arxiv.org/abs/2312.07495
