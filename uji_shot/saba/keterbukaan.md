# Uji keterbukaan permainan SABA

Enam pertandingan yang dikenali sebagai SABA dalam catatan pelatihan model bola
dipakai untuk meninjau permainan. Sesi dibatasi berdasarkan nomor rekaman dan
laga karena beberapa folder pada tanggal yang sama berisi pertandingan lain.
Sumber 27 Desember belum terverifikasi langsung sehingga tidak digabungkan.

Gambar ditinjau tiap sekitar lima detik dan lebih rapat pada beberapa serangan.
[Label visual](keterbukaan.csv) menandai apakah kedua tim terlihat mengancam
kotak lawan dalam 60 detik sebelum waktu akhir. Label nol berarti bukti dua arah
tidak terlihat pada sampel. Tidak semua detik tersedia, terutama saat jeda.
Setiap baris memakai waktu lokal. Cuplikan berlabel dalam satu laga tidak tumpang tindih.

| Kelompok | Pertandingan | Cocok sebelum | Cocok sesudah |
|---|---|---:|---:|
| Kalibrasi | POL–NOR, NZL–CZE, BEL–ESP | 7/13 | 13/13 |
| Uji | PSG–VAL, MEX–SWE, MAR–CZE | 5/6 | 6/6 |

PSG–VAL pada 22.51.36 berubah dari 59 menjadi 65. Serangan terlihat di kanan
pada 22.50.56 dan di kiri pada 22.51.25. BEL–ESP pada 20.07.18 turun dari
72 menjadi 64 karena hanya satu sisi yang mengancam.

Jalankan `.venv\Scripts\python.exe kalibrasi_saba.py` dari akar proyek dengan
arsip CSV 15 detik tersedia. Skrip menilai ulang skor yang tersimpan, bukan
menjalankan pelacakan ulang seluruh video. Dari 16 pasangan ambang yang diuji
pada bagian kalibrasi, 12 sama baiknya. Dipilih dua kejadian pemain masuk
kotak dan dua pergantian gerak sebagai aturan awal. Hasil enam cuplikan uji
belum mengukur akurasi siaran live atau peluang gol.
