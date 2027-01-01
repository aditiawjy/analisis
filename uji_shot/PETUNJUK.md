# Uji Shot dan Shot on Target

Pasangkan satu kumpulan label dengan satu berkas analisis_*_tembakan.csv.
Waktu label dan interval memakai jam yang sama dengan kolom waktu dalam
prediksi, bukan menit pertandingan. Tonton interval secara penuh, termasuk
tembakan yang tidak ditemukan aplikasi, sebelum menambah interval.

Di interval.csv, isi laga, mulai dan selesai dalam format HH:MM:SS.
Pisahkan interval yang melewati tengah malam. Interval satu laga tidak boleh
bertumpang tindih.

Di label.csv, catat setiap tembakan yang terlihat dalam interval tersebut.
Isi laga, waktu, kode tim sesuai prediksi, sot dengan ya, tidak, atau
tidak diketahui, dan catatan jika perlu. Satu baris satu kejadian, bukan
tayangan ulang. Jangan masukkan tembakan yang hanya diduga.

Jalankan di PowerShell:

    .venv\Scripts\python.exe uji_shot.py uji_shot\label.csv rekaman\analisis_NAMA_tembakan.csv uji_shot\interval.csv

Pencocokan memakai laga, tim dan waktu dengan toleransi lima detik. Gunakan
--toleransi 10 untuk mengubahnya. Hasil mental dan tak_jelas tidak dianggap
SOT ataupun bukan SOT. Selaraskan waktu rekaman dengan jam catatan aplikasi
terlebih dahulu, karena keduanya belum tentu direkam bersama.
