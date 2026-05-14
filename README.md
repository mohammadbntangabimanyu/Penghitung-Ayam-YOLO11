# 🐔 Sistem Penghitung Ayam Otomatis (YOLO11 & BoT-SORT)

Sistem *Computer Vision* berbasis Python untuk mendeteksi dan menghitung jumlah ternak (ayam) di dalam kandang secara otomatis. Proyek ini dirancang untuk mengatasi tantangan umum dalam pelacakan objek yang berdesakan (*occlusion*) dan *ID-Switching* menggunakan arsitektur *state-of-the-art* YOLO11 dan algoritma pelacak BoT-SORT.

## ✨ Fitur Utama

* **Deteksi Presisi Tinggi:** Menggunakan model **YOLO11** yang dilatih secara spesifik (*custom trained*) pada dataset kandang ayam.
* **Sistem Anti-Glitch (Filter ID Palsu):** Mengimplementasikan ambang batas kemunculan (`MIN_FRAME_TAMPIL = 6`) untuk mengeleminasi halusinasi AI dan KTP ganda (*False Positives*).
* **Pelacakan Pintar:** Menggunakan algoritma **BoT-SORT** dengan *confidence threshold* yang telah disesuaikan (`conf=0.375`) untuk mempertahankan ID ayam meskipun objek bergerak cepat atau saling menutupi.
* **Dashboard Live:** Menampilkan visualisasi *bounding box*, status validasi tiap ID (SAH/Belum Sah), dan total hitungan aktual secara *real-time*.
* **Perekam Otomatis:** Sistem otomatis merender dan menyimpan hasil pemrosesan visual ke dalam folder `output/` dalam format `.mp4`.

## 🛠️ Teknologi yang Digunakan

* **Bahasa Pemrograman:** Python 3.x
* **AI / Deep Learning:** Ultralytics (YOLO11 Nano)
* **Computer Vision:** OpenCV (`cv2`)
* **Tracking Algorithm:** BoT-SORT

## 📂 Struktur Direktori Dasar

Untuk menjaga agar ukuran repositori GitHub tetap ringan, file model dan video input diabaikan melalui `.gitignore`. Anda perlu menyiapkan struktur folder berikut secara lokal setelah melakukan *clone*:

```text
YOLO_PENGHITUNG_AYAM/
│
├── data/                   # (Buat folder ini) Masukkan video sumber (misal: video_kandang_2.mp4)
├── models/                 # (Buat folder ini) Masukkan file model AI (best_v4.pt)
├── output/                 # Folder tempat sistem menyimpan video hasil eksekusi
├── main.py                 # Script utama pendeteksi
├── .gitignore              # Konfigurasi file yang diabaikan Git
└── README.md               # Dokumentasi proyek