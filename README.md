# Analisis pertandingan (EA FC)

Membaca video pertandingan dari layar, URL stream, atau file, lalu memperkirakan tempo,
pola serangan, dan skor. Semua hasil adalah estimasi.

### Rating dan permainan terbuka khusus SABA

Centang **Pemain → Laga ini dari SABA** hanya pada pertandingan SABA.
Setelah satu menit dengan data gerak dan arah yang cukup, dashboard menampilkan
alasan penilaian dan jumlah tembakan per tim dalam 30 detik terakhir.
Tren membandingkan dua menit berturut-turut bila durasi bermain mencukupi.

Dalam mode ini, skor minimal 65 berarti kedua tim mengancam. Masing-masing
harus mencatat tembakan atau serangan yang membawa bola ke kotak lawan.
Jika salah satu sisi hanya terlihat dari pergerakan pemain, perlu setidaknya
dua kejadian pemain masuk kotak di sisi tersebut dan dua pergantian gerak maju
dalam semenit. Kamera yang tidak memperlihatkan kotak dapat membuat tekanan
luput. Saat cakupan kotak terbatas, keyakinan diturunkan.
Kalau gerak pemain kurang terbaca tetapi tembakan atau bola masuk kotak sudah
terlihat di kedua sisi, tulisannya tetap **TERBUKA (belum yakin)**, tanpa skor.
Kalau baru satu sisi, yang ditulis hanya tim yang terlihat mengancam; aplikasi
tidak menyebutnya tertutup karena serangan lawan mungkin luput.
Di luar mode ini aturan lama tetap berlaku.

Lihat [hasil kalibrasi arsip](uji_shot/saba/keterbukaan.md).

Untuk merekam, buka **Rekam SABA.cmd** (setara dengan
`monitor_video.py --rekam-saba` dalam mode layar). Penyimpanan JPG dimulai
setelah mode SABA dicentang dan berhenti saat dinonaktifkan. Tanpa audio.
Targetnya 10 FPS di tengah, 15 FPS dalam jarak 10 m dari batas kotak
dan 25 FPS di dalam kotak atau selama tiga detik setelah tembakan terdeteksi.
Saat bola tertutup pemain, zona terakhir dipertahankan hingga setengah detik.
FPS aktual mengikuti sumber video dan kemampuan komputer.

Jika jendela video dikenali, perekam mengambil gambar di sela analisis.
Di `rekaman/latihan/*/daftar.csv`, baris **Tambahan SABA** adalah gambar
yang disimpan sebelum hasil pelacakan tambahan tersedia. Koordinatnya tetap
kosong di CSV. Dekat gawang, aplikasi memeriksa pantulan bola pada gambar
tambahan di latar belakang. Rating diperbarui setelah tembakan, arah permainan,
posisi bek dan nama pemain dapat dicocokkan. Gambar tambahan tidak menambah
jumlah tembakan. Rekaman lebih rapat memakai ruang disk
lebih cepat dan tetap mengikuti batas penyimpanan perekam.

Di **Pemain**, centang **Laga ini dari SABA** saat mulai memantau SABA.
Pilihan ini kembali mati setiap ganti laga. Biarkan mati untuk V-Soccer.
Dashboard menampilkan perubahan nilai, alasannya, MOTM sementara dan peringatan
pertahanan beserta sisi yang sering ditembus bila datanya tersedia.
Blok bek diperkirakan dari lintasan bola, posisi pemain dan nama yang terbaca.
Blok biasa bernilai +0,3 dan blok di garis gawang +0,6, tanpa dijumlahkan.

**Riwayat SABA** membandingkan nilai terakhir berdasarkan tim, nama dan nomor
pemain. Setelah nama dan urutan tim diketahui, data disimpan di subfolder
`rating_saba` dalam folder catatan. Opsi `--tanpa-log` mematikan penyimpanan.

## Pemasangan

```powershell
uv venv --clear --seed --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

OCR memerlukan Tesseract (UB-Mannheim). Model YOLO11n ada di `models/`. Saat dibuka, aplikasi membuat versi ringannya di memori (`flat_model.py`, 640x384 tanpa bingkai kosong); kalau gagal, yang dipakai model aslinya.

## Menjalankan

Mode layar: pilih area video dan papan skor, lalu jalankan monitor.

```powershell
.venv\Scripts\python.exe pilih_area_video.py
.venv\Scripts\python.exe pilih_area_video.py --papan lengkap
.venv\Scripts\python.exe monitor_video.py
```

Catatan, ringkasan, dan rekap laga disimpan otomatis di folder `rekaman`. Tambahkan `--tanpa-log` kalau tidak mau menyimpan apa pun, atau `--log <file>.csv` untuk memilih tempatnya.

Mode stream atau file:

```powershell
.venv\Scripts\python.exe monitor_video.py --sumber https://twitch.tv/ai_rivals_1
```

Kalau skor atau menit kosong, kalibrasi dulu (`--papan lengkap` untuk mode layar,
`--area-skor` / `--area-menit` untuk mode stream; `--debug-ocr` menyimpan hasil crop).

Kalau banyak laporan berstatus `JEDA`, lihat kolom `alasan_jeda` di CSV `_15s`.

## Tes

```powershell
.venv\Scripts\python.exe -m unittest discover -p "test_*.py"
```

## Bola masuk kotak

- `bola_masuk_a/b/total_*`: semua bola yang masuk kotak (`a` = ke kotak tim B).
- `bola_masuk_serangan_*`: tim penyerang terlihat memegang bola sebelum atau sesudahnya.
- `bola_masuk_sendiri_*`: tim yang menjaga kotak memainkan bola di kotaknya sendiri.
- `bola_masuk_tak_pasti_*`: asal bola belum terbaca.
- Hanya `serangan` di kedua kotak yang ikut menambah skor keterbukaan. Serangan yang bergantian juga menaikkannya, lihat Saling serang.
- Kalau bola tertutup pemain saat melewati garis, tetap dihitung asal terlihat di luar kotak lalu dua kali di dalam, paling lama 3 detik kemudian.

## Jendela video

- Aplikasi mencari sendiri jendela yang menampilkan lapangan di area video, lalu membacanya langsung walau tertutup jendela lain atau dipindah.
- Letak dan ukuran video di halaman juga dicari sendiri, jadi area tidak perlu dipilih ulang saat jendela diubah atau halaman digulir. Penyesuaiannya butuh beberapa detik sampai sekitar setengah menit.
- Paling andal: buka SABA dengan `python buka_saba.py [alamat]`. Chrome khusus ini tetap menggambar video saat tertutup atau diperkecil.
- Kalau jendela video diperkecil (minimize), aplikasi membukanya lagi di belakang jendela lain. Di Chrome biasa atau aplikasi lain, gambarnya bisa hitam sesudah itu. Tab SABA harus tetap aktif di jendelanya.
- Kalau letak video tetap salah, pilih ulang area dengan `python pilih_area_video.py`.
- Baju dua warna (misalnya Monaco, merah dan putih) tidak dikira dua tim: kalau warna ketiga sama seringnya terlihat, penguncian ditunda dulu.
- Warna tim otomatis dikenali ulang kalau salah satu warna terkunci hilang dan warna lain terus muncul. Warna dari "Atur tim" tidak pernah diubah.
- Baju bergaris (misalnya Real Sociedad, biru dan putih) dihitung sebagai satu tim, begitu juga baju merah tua yang kadang tampak gelap (Torino, Milan).
- Baju biru tua yang kadang tampak biru dan kadang gelap dihitung sebagai satu tim, kecuali kalau memang tim biru melawan tim gelap.

## Pemeriksa bola

Setiap bercak terang diperiksa `ball_check.py` sebelum dianggap bola, supaya sepatu, kaus kaki, garis, jaring, dan papan iklan tidak ikut terhitung. Modelnya kecil (`models/bola.npz`), dibuat dari sekitar 1.700 contoh dari tiga rekaman yang ditandai lewat pemeriksaan foto. Kalau file itu tidak ada, aplikasi tetap jalan dengan cara lama.

Bola yang tertutup pemain masih sering tidak terbaca.

- Dilatih juga dengan cuplikan SABA (Ghana lawan Rumania), termasuk bola yang menempel di kaki.
- Dilatih juga dengan tiga video EA FC yang punya radar kecil. Radar itu menunjukkan letak bola yang benar, jadi contohnya dikumpulkan otomatis.
- Bola yang bentuknya sudah jelas tidak lagi ditolak hanya karena diam atau tidak punya bayangan.
- Kalau belum ada bola yang jelas, aplikasi mencari di sekitar kaki pemain, lalu di seluruh lapangan.
- Titik yang meragukan dinilai lagi 1 piksel di sekelilingnya, karena titik paling terang sering bukan tengah bola. Di dekat kaki, tampilan yang lebih dekat juga harus setuju supaya sepatu tidak ikut. Di 97 gambar dari laga BIH-NGA, bola yang ditemukan naik dari 59 menjadi 68.
- Pengenalnya dilatih lagi dengan 1.416 contoh bola dari BIH-NGA dan MEX-ITA (30 Desember 2026), banyak di antaranya di kaki pemain, ditambah titik penalti dan sepatu sebagai contoh bukan bola. Diuji pada laga yang tidak ikut dilatih, bola yang terbaca naik dari 74% menjadi 81% (BIH-NGA) dan dari 89% menjadi 90% serta 92% menjadi 94% (dua potongan MEX-ITA). Sepatu pemain yang jatuh kadang masih dikira bola.
- Bola yang samar (menempel di sepatu atau kena bayangan) hanya diterima di dekat tempat bola barusan terlihat, dan hanya kalau di situ tidak ada yang lebih jelas. Di tempat lain batasnya tetap ketat, karena melonggarkan semuanya membuat salah baca naik lebih dari dua kali lipat.
- Dilatih ulang dengan sekitar 800 contoh dari dua laga SABA (POL-NOR dan PSG-VAL), termasuk titik penalti, bendera sudut, dan sepatu sebagai contoh bukan bola. Diuji silang antar laga, tebakan salah turun lebih dari separuh.
- Dilatih lagi dengan sekitar 1.500 contoh dari empat laga SABA (NZL-CZE, MEX-SWE, BEL-ESP, MAR-CZE), termasuk mikrofon di pinggir lapangan, botol, dan sepatu terang sebagai contoh bukan bola. Batas nilai bola di kaki turun ke 0,30 karena bola yang menempel di kaki sering dinilai terlalu rendah.

## Posisi di lapangan

- Posisi bola dan pemain dihitung dari garis tengah beserta lingkarannya, atau dari garis kotak penalti. Salah satunya cukup.
- Garis tengah hanya diterima kalau lingkarannya berada di atas rumput. Kalau jatuh di papan iklan, itu garis gawang.

## Gerakan pemain

- Kecepatan pemain diukur dalam meter per detik di atas peta lapangan, bukan piksel. Pemain di sisi jauh dan dekat kamera dinilai sama.
- **Lari** berarti minimal 2 meter per detik ke arah gawang lawan (maju) atau gawang sendiri (mundur), dirata-ratakan selama 0,45 detik. Berjalan tidak dihitung.
- Pemain yang baru terlihat kurang dari 0,25 detik belum dinilai, jadi panahnya belum muncul.
- Sebuah tim disebut maju kalau minimal 2 pemainnya lari maju, lebih banyak daripada lawan, dan ada lawan yang mundur.
- Tayangan ulang tidak lagi membuang satu menit penuh. Kalau minimal 25 detik dan separuh waktu mainnya terbaca, skornya dihitung dari waktu mainnya saja dan ditandai, misalnya `(dari 35 detik permainan)`. Skor seperti ini bisa meleset sekitar 10 poin. Lamanya ada di kolom CSV `detik_dinilai_60s`.
- Skor terbuka/tertutup dari versi sebelum 28 Desember 2026 cenderung terlalu tinggi, jadi jangan dibandingkan langsung dengan yang baru.

## Membaca tampilan

Tulisan besar di atas menjelaskan keadaan sekarang (`situasi.py`):

- `X MENYERANG` (hijau): bola baru masuk kotak lawan, atau X pegang bola di daerah lawan.
- `KEMUNGKINAN X MENYERANG` (kuning): baru terlihat dari gerak pemain, atau arah serangan masih perkiraan.
- `X PEGANG BOLA DI BELAKANG / DI TENGAH`: menguasai bola, belum menyerang.
- `PERKIRAAN X PEGANG BOLA` (kuning): baru satu sentuhan terlihat, atau bola tertutup kurang dari 1 detik sesudah disentuh X. Hanya untuk tulisan ini, tidak masuk hitungan penguasaan.
- `PERMAINAN TIDAK TERLIHAT` / `JEDA`: kamera dekat, tayangan ulang, atau di luar lapangan.

Di bawahnya ada kesimpulan 1 menit terakhir (terbuka, sedang, atau tertutup) dan laporan 15 detik.

**Saling serang** (`exchange.py`) dibaca dari urutan serangan, bola masuk kotak, dan tembakan kedua tim, jadi tetap muncul walau gerak pemain kurang terbaca saat kamera berpindah cepat:

- `SALING SERANG`: dalam 1 menit serangan berganti tim minimal 2 kali (A, B, lalu A lagi). Skor keterbukaan paling rendah 50.
- `SALING SERANG CEPAT`: berganti minimal 3 kali, atau jarak antar serangan (dari awal serangan terakhir sebuah tim ke awal serangan lawan) biasanya paling lama 12 detik. Skor keterbukaan paling rendah 65 (Terbuka).
- Kalau hanya satu tim yang tercatat menyerang (minimal 2 serangan) dan bola tidak masuk kotak satunya, tulisannya "X lebih banyak menyerang" dan skor keterbukaan paling tinggi 64, walau kedua tim sama-sama maju. Kalau belum ada serangan yang berbalas, tulisannya "kedua tim bergantian maju, belum saling serang".
- Kalau gerak pemain kurang terbaca, tulisan saling serang tetap muncul tetapi tanpa skor keterbukaan.
- `POIN x/5` menjawab lima pertanyaan ya/tidak dari panduan pengamatan untuk 1 menit terakhir. Skor 0-100 dihitung terpisah dan tidak berubah karenanya.
  - *Bergantian*: serangan berganti tim minimal 2 kali.
  - *Tengah bebas*: minimal 2 kali bola dibawa atau dioper melewati lini tengah dalam 8 detik tanpa lawan dalam 2,5 meter.
  - *3+ maju*: minimal 2 serangan dengan 3 orang atau lebih di depan.
  - *Bek mengejar*: minimal 2 kejadian BEK KETINGGALAN atau KALAH LARI.
  - *Dua kotak*: minimal 3 serangan masuk kotak, dan kedua tim kebagian.
  - 0-1 Tertutup, 2 Cenderung tertutup, 3 Sedang, 4 Terbuka, 5 Sangat terbuka. Kalau hanya satu tim yang menyerang dan poinnya minimal 2, tulisannya `TEKANAN SATU ARAH`.
  - Tanda `?` berarti belum cukup terbaca untuk menjawab tidak; selama ada `?`, poinnya tidak diberi nama. Poin ini alat mengamati, bukan ramalan gol. Kolomnya `poin_..._60s` di `*_15s.csv` dan `poin_...` di `*_60s.csv`.
- Hanya dinilai untuk 1 menit, bukan untuk kotak 15, 30, dan 120 detik.
- Tayangan ulang tidak ikut dihitung dalam jarak antar serangan. Tidak dinilai kalau arah serangan belum pasti atau lebih dari setengah menitnya jeda.
- Judul serangan ditambah "Langsung membalas serangan X" kalau serangan dimulai paling lama 8 detik sesudah serangan lawan. Tulisan itu hilang 12 detik sesudah serangan dimulai.
- Kolom CSV: `saling_serang_60s` (CEPAT, YA, TIDAK, atau kosong), `ganti_serangan_60s`, `jarak_serangan_60s`, `menyerang_sendiri_60s` (a atau b).

Baris kuning bertanda ⚠ muncul kalau pembacaan buruk, beserta cara mengatasinya (`peringatan.py`): video membeku, lapangan tidak terlihat, pemain atau salah satu tim jarang terbaca, atau arah serangan meragukan. Di terminal, peringatan yang sama ditulis paling sering sekali dalam 2 menit.

## Tembus ke kotak lawan

- Baris **Tembus ke kotak lawan** menghitung tiap serangan sejak awal pertandingan: berapa yang sampai ke kotak lawan, berapa detik dari tengah lapangan, lalu MUDAH, SEDANG, atau SULIT.
- Satu serangan dimulai saat bola masuk sepertiga akhir lapangan (30 m dari garis gawang lawan). Berhasil kalau bola masuk kotak, gagal kalau bola kembali ke tengah atau direbut lawan.
- MUDAH: paling sedikit 60% serangan sampai ke kotak dan biasanya dalam 9 detik. SULIT: paling banyak sekitar sepertiga. Penilaian baru muncul setelah 3 serangan.
- Sepak pojok, tendangan gawang, dan tayangan ulang tidak dihitung, karena bolanya tidak datang dari tengah lapangan.
- Serangan yang terpotong tayangan ulang tidak dihitung berhasil atau gagal, hanya dicatat di CSV (`serangan_putus_a/b`). Kolom lain: `serangan_dicoba`, `serangan_masuk`, `detik_ke_kotak`, `bek_menghadang`, `daya_tembus`.
- **Bek dilewati** hanya melihat pemain yang menggiring bola melewati bek, jadi angka 0 bukan berarti tidak ada serangan.

## Tembakan

- Dicatat kalau bola melaju kencang (sekitar 20 meter per detik atau lebih) ke arah gawang, atau bola terlihat di gawang setelah berada di sekitar kotak.
- **Tendangan bebas** dikenali dari bola yang diam di rumput lalu melaju ke gawang, juga dari sudut sempit dekat garis gawang. Umpan yang tidak mengarah ke gawang dan sepak pojok tidak dihitung.
- **TENDANGAN BEBAS di dekat gawang** (paling jauh 40 meter) dihitung sendiri, juga kalau tidak menjadi tembakan. Cirinya: permainan lanjut setelah jeda minimal 3 detik, bola diam, seorang penyerang di dekatnya, dan bek terdekat minimal 7 meter.
  - Gol dan tembakan darinya ditulis `tendangan bebas langsung` atau `umpan tendangan bebas` (dalam 10 detik sesudahnya), bukan lagi tembakan jauh.
  - Dalam 32 meter muncul sinyal `TENDANGAN BEBAS!` di layar dan terminal. Jumlahnya ada di bawah tabel dan di CSV (`tendangan_bebas_a_laga`).
  - Diuji pada satu laga (LIV-ASM, 30 Desember 2026): 3 dikenali, termasuk gol 1-1, tanpa salah tebak. Tendangan bebas cepat tanpa jeda dan penalti belum dikenali.
- **SATU LAWAN SATU DENGAN KIPER** adalah peluang besar: tidak ada bek lagi antara bola dan gawang, jarak paling jauh 22 meter dan paling melebar 12 meter dari tengah gawang. Umpan silang, sepak pojok, bola pantul, tendangan bebas, tusukan dari sayap, dan tembakan jauh tidak dihitung.
  - Di bawah tabel tertulis jumlahnya, berapa yang jadi gol, berapa yang digagalkan kiper, nama kipernya, dan siapa yang gagal. Saat kiper menang, muncul `PELUANG BESAR GAGAL!` selama 10 detik.
  - Di CSV: `satu_lawan_satu_a_laga`, `satu_lawan_satu_gol_a_laga`, `satu_lawan_satu_digagalkan_a_laga`. Di `analisis_..._tembakan.csv` ada `satu_lawan_satu`, `hasil`, `jarak`, dan `samping`.
  - Dari catatan 29-30 Desember 2026, 31 peluang seperti ini yang hasilnya jelas: 18 digagalkan kiper, 12 gol, 1 melenceng (batas jarak belum dipakai, karena belum tercatat waktu itu). Contohnya masih sedikit, jadi bukan ramalan.
- **Nama pencetak gol** kalau tembakannya tidak terlihat: hanya ditulis kalau pemain terakhir yang terbaca memegang bola di depan gawang (paling jauh 25 meter dari garis gawang dan 16 meter dari tengah). Kalau bola terakhir terlihat di sayap, atau ada nama lain sesudahnya, golnya tetap dihitung untuk tim tetapi tanpa nama pemain. Begitu juga gol dalam 12 detik setelah sepak pojok, karena penyundulnya tidak diberi nama sebelumnya.
- **Kiper jatuh**: kalau bola baru saja di depan gawang lalu kiper tergeletak, itu dicatat sebagai tembakan walau tendangannya tidak terlihat. Bek yang menekel di depan kipernya dan umpan silang yang ditangkap kiper tidak dihitung.
- "Dari dekat" berarti jaraknya 16,5 meter atau kurang dari tengah gawang.
- **Kerumunan di depan gawang**: kalau bola terakhir terlihat bergerak kurang dari 11 meter di depan gawang, lalu hilang dan tayangan berpindah, itu dicatat sebagai tembakan tim yang menyerang. Bola yang diam untuk tendangan gawang tidak dihitung.
- Angkanya jumlah minimal. Tembakan dari jarak sangat dekat sering tertutup badan kiper sehingga tidak tercatat.

## Bahaya dan tembakan

- **BAHAYA** muncul saat penyerang memegang bola di depan gawang (paling jauh 18 m, tidak di sayap).
- **TEMBAKAN** muncul saat tembakan terbaca. Kalau bola hilang saat ditendang, tembakan disimpulkan dari bola yang
  muncul lagi di dekat gawang (juga dari jarak jauh) atau tayangan yang langsung berpindah. Kolom `tembakan_dugaan_*` mencatat jumlahnya.
- Bola tendangan yang melayang ikut dibaca dari tiga gambar berturut-turut, walau siapa penendangnya tidak terlihat.
- Kiper berbaju hijau muda tidak dihitung sebagai pemain Putih, juga saat ia maju di dalam kotaknya.
- Gol di papan skor dihitung sebagai tembakan kalau tembakannya tidak terlihat.
- `gambar_per_detik` di CSV 15 detik: gambar yang dianalisis per detik. Di komputer Ryzen 5 3400G satu gambar butuh sekitar 0,14 detik, jadi paling banyak sekitar 7. Di bawah 5 muncul peringatan ⚠ "Pembacaan lambat".

## Hasil tembakan

- Setelah tembakan, bola diikuti sampai 10 detik. Hasilnya: gol, ditangkap kiper, ditepis kiper, mental, melenceng, atau belum jelas.
- **Gol** hanya dari papan skor. **Mental** berarti bola berbalik di depan gawang, tetapi tidak terlihat menyentuh kiper (bisa bek atau tiang).
- **Belum jelas** sering muncul karena bola mudah hilang di dekat gawang. Bola yang hilang lalu muncul lagi di depan gawang tidak dianggap ditepis, karena bola yang melenceng juga mental dari dinding di belakang gawang.
- **Permainan dimulai lagi:** kalau hasil tembakan belum jelas sampai ada jeda (minimal 3 detik), cara permainan dimulai lagi ikut dibaca. Bola yang diletakkan diam di kotak gawang berarti tendangan gawang, jadi tembakannya **melenceng**. Sepak pojok untuk tim yang menembak berarti **mental**, atau **ditepis** kalau kiper terlihat menjatuhkan diri dalam 2,5 detik setelah tembakan, di dua gambar atau di satu gambar dan bolanya sempat terlihat di badannya, atau kalau bola terakhir terlihat di dekat kiper dan mengarah ke dalam gawang. Bola yang melambat dan membelok di badan kiper langsung dihitung **ditepis**, tanpa menunggu sepak pojok. Ini juga jalan kalau nama pemain tidak terbaca.
  - Tepat setelah jeda, bola di titik tendangan gawang (sekitar 5 meter dari garis) cukup diam setengah detik, karena gim langsung menendangnya.
- **Bola terlihat di samping gawang:** kalau tidak ada petunjuk lain, tembakan dihitung **melenceng** bila bola terlihat di garis gawang di luar tiang dan permainan berhenti dalam 6 detik tanpa sepak pojok.
- **Permainan jalan terus:** kalau hasil tembakan belum jelas dan sesudahnya tidak ada jeda sama sekali selama kira-kira 22 detik, bola pasti tidak gol dan tidak keluar, jadi dihitung **mental** (ditahan kiper, bek, atau tiang).
- **Permainan berjalan terus:** kalau bola terlihat di badan kiper sesudah tembakan, lalu 10 detik tidak ada jeda dan bola terlihat lagi jauh dari gawang, itu dihitung penyelamatan (**ditangkap** atau **ditepis**).
- **Ditangkap:** bola di tangan kiper tidak terlihat, jadi tangkapan baru terbaca saat kiper melemparnya keluar, biasanya 2 sampai 5 detik setelah tembakan.
- **Tepat sasaran** adalah gol, ditangkap, dan ditepis. **Melenceng** adalah tembakan yang keluar. Mental dan belum jelas tidak masuk keduanya.
- Terlihat 10 detik di bawah video, lalu di **Detail**, halaman ringkasan, dan CSV (`tembakan_ditepis_a_laga`, `tembakan_tepat_a_laga`, dan seterusnya).

## Nama pemain dan kiper

- Permainan menampilkan nomor dan nama pemain di kiri dan kanan bawah video. Aplikasi membacanya dengan Tesseract; tiap nama cukup dibaca beberapa kali, lalu dikenali dari gambarnya.
- Saat bola datang ke gawang, nama di sisi tim bertahan berganti menjadi nama kiper. Bertahan sekitar 1,5 detik atau lebih berarti **ditangkap**; cepat berganti ke teman satu tim berarti **ditepis**.
- Nama kiper yang muncul tepat setelah jeda, dengan bola di depan gawangnya, berarti tendangan gawang: tembakan sebelumnya **melenceng**. Sepak pojok setelah nama kiper muncul berarti **ditepis**.
- Tembakan yang bolanya tidak terlihat ikut tercatat kalau nama kiper muncul saat bola di depan gawang. Umpan balik ke kiper tidak dihitung. Bola lepas yang menggelinding pelan ke kiper (paling cepat 10 m/detik, tidak disentuh penyerang) juga tidak dihitung, begitu juga umpan silang yang hanya lewat di garis gawang dan bola panjang bek ke kipernya sendiri.
- Kiper dikenali dari nomor 1. Kiper bernomor lain dikenali dari daftar kecil di `player_form.py` (`KEEPERS`), dari tendangan gawang, atau karena namanya berkali-kali muncul hanya di depan gawang sendiri. Tembakan dan penyelamatan sebelum ia dikenali ikut dihitung sesudahnya. Dua pemain bernama sama di satu tim dibedakan dari nomornya.
- Kalau nama di bawah video tidak tampil atau Tesseract tidak ada, hasil tembakan dibaca dari bola saja seperti sebelumnya.

## Rekap laga

- Setiap laga selesai (papan skor berganti) atau aplikasi ditutup, `rekaman/rekap_laga.html` dan `rekaman/rekap_laga.csv` diperbarui: satu baris per laga berisi skor, menit yang ditonton, tembakan, tembakan tepat, penyelamatan, pojok, dan keterbukaan.
- Laga yang terpotong karena aplikasi dijalankan ulang, atau ditonton bergantian dengan laga lain, digabung menjadi satu baris. Tanda * berarti laga tidak ditonton sampai akhir, jadi skornya belum tentu skor akhir.
- Hitungan hanya mencakup menit yang ditonton. Buka laga sejak awal supaya barisnya lengkap.
- Bagian "Tanda mana yang diikuti banyak gol?" membagi laga menjadi dua: tanda dihitung di paruh awal, gol dihitung sesudahnya. Baru diisi setelah 20 laga yang ditonton paling sedikit 30 menit permainan dan sampai akhir. Tanda hanya disebut kalau kemungkinan kebetulannya di bawah 1%.
- Menyusun ulang semuanya dan membuka halamannya: `python rekap.py`. Tutup dulu CSV-nya di Excel.

## Sepak pojok

- **Sisi dekat**: gim memakai kamera khusus, sudut lapangan terlihat jauh dari tepi gambar. Kalau ada pemain di sudut itu (boleh di luar garis) dan ada yang menunggu di depan gawang, pojoknya dihitung, juga tanpa jeda sebelumnya.
- **Sisi jauh**: dihitung setelah jeda atau saat jam pertandingan berhenti, kalau kamera diam, kedua tim menunggu di depan gawang, dan ada pemain bertahan di garis gawang di samping kiper. Bola yang diam di tempat lain berarti bukan pojok.
- Tendangan bebas di dekat bendera, lemparan ke dalam, tendangan gawang, dan bola yang masih dimainkan di sudut tidak dihitung.
- Ada di tabel, halaman ringkasan, dan CSV (`pojok_a_laga`). Pojok yang adegannya terpotong tayangan ulang bisa terlewat.

## Interception

- Dihitung untuk tim yang memotong operan lawan: bola lepas dari satu tim, bergerak bebas, lalu dikuasai tim lain. Tekel, tembakan yang ditahan, bola muntah di depan gawang, dan operan yang sempat sampai ke kawan tidak dihitung.
- Adu lari di samping bola juga tidak dihitung. Begitu juga kalau sesaat kemudian bola terlihat jauh dari tempat itu, karena berarti yang terbaca tadi bukan bola.
- Hanya yang terlihat jelas yang masuk, jadi angkanya lebih kecil daripada jumlah sebenarnya.
- Ada di tabel, halaman ringkasan, rekap laga, dan CSV (`potong_operan_a_laga`).
- Bek yang menyerobot tepat di depan penerima operan juga dihitung, asalkan ia lalu menguasai bola.
- **Bola hilang** di tabel adalah semua bola yang berpindah ke lawan: salah oper, direbut, atau sapuan yang jatuh ke lawan. Syaratnya lawan benar-benar menguasainya (minimal 3 sentuhan dalam 0,8 detik). Tembakan dan bola keluar yang diikuti pergantian kamera tidak masuk. CSV: `hilang_bola_a_laga`.
- `*_bola_hilang.csv` mencatat tiap kejadian dengan jamnya, dan alasan kalau tidak dihitung sebagai interception.
- `*_gerak.jsonl.gz` menyimpan posisi bola dan pemain berupa angka saja, tanpa gambar layar, untuk 20 kali buka terakhir. `python jejak.py` memutar ulang yang terbaru dengan aturan sekarang dan menulis tiap bola hilang beserta alasannya.

- Operan satu sentuhan sengaja tidak dihitung. Kandidatnya di empat video rekaman ternyata operan tim itu sendiri, lemparan kiper ke bek, atau sapuan bola.
- **Kecepatan baca menentukan.** Data rekaman yang sama kehilangan sebagian interception dan sundulan kalau dibaca 7 gambar per detik atau kurang, bukan 10. Karena itu aplikasi meminta Windows memakai inti prosesor yang cepat. Periksa kolom `gambar_per_detik` di CSV 15 detik; idealnya mendekati 10.

## Angka resmi gim

- Gim sesekali menampilkan panel statistik di dekat papan skor: penguasaan bola, tembakan, tembakan tepat sasaran, sepak pojok, jumlah dan ketepatan operan, serta pelanggaran. Aplikasi membacanya sendiri (`official_stats.py`), untuk EA FC dan PES. Tulisan PES seperti `6 (5)` berarti 6 tembakan, 5 di antaranya tepat sasaran. Panel yang membandingkan dua pemain tidak dibaca.
- Muncul sebagai baris "Angka resmi gim" di bawah tabel, dengan menitnya. Baris itu hanya ada kalau panelnya pernah muncul selama ditonton. Yang lengkap ada di jendela Detail.
- Tembakan, tembakan tepat, dan pojok di tabel memakai angka resmi, ditambah yang terlihat sesudah panel itu. Dengan begitu yang terjadi sebelum aplikasi dibuka juga ikut terhitung. Panel pojok PES muncul saat pojok berikutnya akan diambil dan belum memasukkannya; di tabel pojok itu sudah ditambahkan.
- EA FC kadang menampilkan angka beberapa menit terakhir saja (Belanda lawan Maroko menit 88: tembakan 5-0, padahal Maroko sudah berkali-kali menembak). Kalau tembakan di panel kurang 2 atau lebih dari yang sudah terlihat, panel itu tidak dipakai, termasuk penguasaan bolanya.
- Angka yang kurang jelas dibiarkan kosong, tidak ditebak. Angka operan EA FC paling sering kosong karena hurufnya kecil sekali. Panel yang muncul tepat saat pindah laga dicatat untuk laga yang baru.
- Di CSV ada di kolom `resmi_..._1` dan `resmi_..._2` (urutan nama di papan skor) serta `resmi_..._menit`. Kolom hitungan aplikasi sendiri (`tembakan_a_laga`, `pojok_a_laga`) tidak diubah, jadi keduanya bisa dibandingkan. Halaman ringkasan dan rekap laga juga memuatnya.
- `model_panel.npz` berisi bentuk angka dan judul panelnya. Tanpa berkas itu aplikasi tetap jalan, hanya tanpa angka resmi.

## Pemain bagus dan kurang

- Tiap pemain mulai dari nilai 6. Naik karena gol, tembakan tepat, rebut bola, dan operan sampai; turun karena kehilangan bola. Gol bernilai 1,5 dan tembakan tepat 0,4, jadi satu gol lebih tinggi daripada tiga tembakan tepat. Kiper naik karena penyelamatan dan turun karena kebobolan.
  - Tiap kehilangan bola mengurangi 0,25 dan tiap rebut bola menambah 0,25. Hitungannya sama dengan **Bola hilang** di tabel tim: lawan harus benar-benar menguasai bola. Kalau nama pemainnya tidak terbaca, bola hilang itu hanya dihitung untuk tim, jadi jumlah pemain bisa lebih kecil daripada jumlah tim.
  - Tembakan yang melenceng, diblok, atau hasilnya tidak terbaca juga ditulis di samping nama, misalnya `1 tembakan`. Angkanya adalah semua tembakan pemain itu.
- **Bek yang sering gagal memotong operan nilainya turun:** 0,2 untuk tiap kegagalan, mulai dari 2 kali dalam satu laga. Gagal berarti operan lawan lewat paling jauh 2 meter dari dia tetapi tetap sampai ke kawannya. Umpan lebih dari 25 meter tidak dihitung karena sering melambung di atasnya, begitu juga operan di daerah lawan. Pemainnya diambil dari nama yang tampil saat bola lewat; kiper tidak ikut. Gim tidak menampilkan posisi, jadi gelandang yang ikut bertahan juga bisa kena. Jumlahnya ada di **Detail** dan CSV (`gagal_potong_a_laga`, `pemain_gagal_a`).
- **Pemain yang melewati lawan nilainya naik:** 0,2 tiap lawan, ditambah 0,2 kalau sekali lari melewati 2 lawan atau lebih (melewati 3 orang = 0,8). Lawannya harus berdiri di jalur ke gawang, lalu tertinggal di belakang pemain itu, dan nama di papan harus tetap satu orang; kalau namanya berganti, itu operan. Di catatan 12 laga (30 Desember 2026–1 Januari 2027) ini jarang: 6 lari, 2 di antaranya melewati 2 orang. Jumlahnya ada di **Detail**, baris **JAGO LEWATI LAWAN**, dan CSV (`pemain_melewati_a`).
- **Bek yang dilewati nilainya turun:** 0,3 tiap kali. Dihitung kalau ia menghadang penyerang, lalu penyerang itu maju minimal 4 meter dengan bola di kakinya, bek itu tertinggal paling jauh 5 meter dari bola, dan tidak ada bek lain di depannya. Di catatan 29–31 Desember 2026, 15 dari 35 kejadian ini berlanjut jadi tembakan, dibanding 18 dari 169 saat bek menang. Jumlahnya ada di **Detail** dan CSV (`bek_dilewati_a_laga`, `pemain_dilewati_a`).
- **Hadangan bek menambah nilai:** 0,2 tiap kali ia mematikan penyerang (lihat bagian berikutnya). Kalau bolanya juga ia rebut, yang dihitung hanya rebutannya.
- **Umpan sebelum tembakan:** pengoper yang bolanya langsung ditembak penerimanya dalam 6 detik mendapat 0,8 kalau jadi gol (`assist`) dan 0,2 kalau tidak (`umpan jadi tembakan`). Hanya dihitung kalau nama keduanya terbaca.
- **Operan yang dikira tembakan:** kalau bolanya jelas tidak ke gawang (lebih dari 20 meter dari tengah gawang) dan nama teman setimnya muncul dalam 1 detik, temannya itulah yang dicatat sebagai penembak, dan pengopernya mendapat umpannya. Pola golnya juga tidak lagi ditulis tembakan jauh, dan jaraknya dikosongkan karena letak tembakan sebenarnya tidak terlihat.
- **Peluang bagus yang dibuang:** tembakan melenceng dari paling jauh 11 meter mengurangi 0,4.
- **Nilai bek turun kalau timnya kebobolan:** 0,3 untuk tiap gol lawan di papan skor (juga yang tembakannya tidak terlihat; gol yang sudah ada saat laganya mulai ditonton tidak dihitung), dan 0,3 lagi untuk pemain yang namanya tampil paling dekat dengan bola saat gol itu ditembak (`gol di dekatnya`; ini juga bisa kena gelandang atau penyerang yang ikut bertahan). Gim tidak menampilkan posisi, jadi bek dikenali dari `posisi.txt` atau, kalau namanya tidak ada di sana, dari cara mainnya.
- **Bagus** mulai 7,0 dan **kurang** mulai 5,5 ke bawah. Hanya pemain yang cukup lama terlihat memegang bola atau berperan di depan gawang yang bisa disebut bagus atau kurang.
  - Nilai di daftar **Pemain** keluar lebih cepat: begitu namanya tampil minimal 3 kali dan 30 gambar, atau begitu ada satu hal yang ia lakukan (operan, rebut, tembakan, kehilangan bola, mematikan penyerang). Kalau belum ada yang dihitung, nilainya 6,0 dengan tulisan `belum menonjol`.
- Ini perkiraan dari yang terlihat di layar, bukan nilai resmi dari permainan. Permainan ini tidak menampilkan nilai pemain di layar.
- **Posisi** ditulis di samping nama: **(K)** kiper, **(b)** belakang, **(t)** tengah, **(d)** depan. Gim tidak menampilkannya, jadi diambil dari `posisi.txt` (lebih dari 1.600 nama; boleh ditambah atau dipindah). Kalau dua pemain bernama sama, tulis nomornya di depan, misalnya `9 ALVAREZ`. Nama yang tidak ada di sana ditebak dari cara mainnya dan diberi tanda tanya, misalnya **(t?)**: sering memegang bola di depan berarti depan, sering menjaga di dekat gawang sendiri berarti belakang, campuran berarti tengah. Yang sering naik tetapi menjaga di pinggir lapangan dianggap bek sayap.
  - Kalau penyerang di `posisi.txt` hari ini hanya terlihat bertahan (minimal 5 kali, tidak pernah di depan), ia ditulis **(b?)**; bek yang hanya terlihat di depan ditulis **(d?)**. Gelandang yang minimal 40% kemunculannya kurang dari 20 meter dari gawang sendiri dan tidak pernah terlihat di depan juga ditulis **(b?)**.
  - **Posisi keliru? Klik tandanya** di daftar Pemain: berganti ke (b), (t), (d), lalu kembali ke tebakan aplikasi. Pilihan itu berlaku untuk laga ini saja dan tetap tersimpan kalau aplikasi dibuka ulang. Untuk seterusnya, pindahkan namanya di `posisi.txt` lalu buka ulang aplikasi.
  - Kosong berarti belum cukup terlihat.
- **NAIK / TURUN / SERING SALAH 15 MENIT TERAKHIR** (menit laga): siapa yang nilainya berubah belakangan ini, karena apa, dan siapa yang minimal 2 kali kehilangan bola, gagal memotong operan, dilewati, atau kasih ruang. Gol tidak dihitung sebagai bonus, hanya sebagai tembakan tepat, supaya terlihat siapa yang berbahaya sebelum golnya. Perlu menit laga yang terbaca; tersimpan di kolom `pemain_naik_15m_*`, `pemain_turun_15m_*`, dan `pemain_salah_15m_*`. Belum terbukti menandakan gol.
- Bola yang sedang meninggalkan gawang saat nama kiper muncul (kiper membuang bola, atau bola disapu) bukan tembakan. Nilai kiper naik penuh untuk 3 penyelamatan pertama (+0,6), lalu +0,2 per penyelamatan.
- Kalau aplikasi sendiri mengenali ulang tim karena satu warna salah (misalnya baju merah-putih terbaca putih, lalu merah), hitungan dan nilai pemain laga itu tetap dipakai.
- **Kasih ruang**: tembakan dari dalam 20 meter tanpa lawan dalam 5 meter, dan tanpa orang lain dalam 3 meter selama 2 detik sebelumnya, dihitung sebagai kesalahan pemain bertahan yang terdekat (nilai -0,2). Belum terbukti menandakan gol.
- **NILAI PEMAIN** dan **SERING SALAH SELAMA LAGA** ditulis di bawah video dan tiap menit di terminal: rata-rata nilai tiap tim dengan dua pemain terbaiknya, lalu pemain yang paling sering kehilangan bola, gagal memotong operan, dilewati, atau kasih ruang (mulai 2 kali). Muncul setelah minimal 4 pemain tiap tim punya nilai.
- Tombol **Pemain** (atau tekan N) membuka daftar semua pemain yang namanya pernah tampil: nomor, nama, nilai, dan alasannya, dari yang terbaik. Tanda ▸ berarti namanya sedang tampil di layar, dan — berarti belum cukup terlihat untuk dinilai. Pemain yang belum pernah memegang bola tidak ada di daftar, karena gim hanya menampilkan nama pemain di dekat bola.
- Nilai semua pemain disimpan di CSV 15 detik (`pemain_nilai_a`, `pemain_nilai_b`) dan di halaman ringkasan.
- Di bawah video hanya satu pemain per tim; daftar lengkap di **Detail**, CSV (`pemain_bagus_a`, `pemain_kurang_a`), dan halaman ringkasan.

## Bek yang mematikan penyerang

- Dihitung saat penyerang membawa bola di separuh lapangan lawan, seorang bek berdiri di depannya (paling jauh 3,5 meter dari bola dan lebih dekat ke gawang), lalu salah satu ini terjadi: bola **direbut**, penyerang **tertahan** (dalam 1,8 detik maju paling banyak 1,5 meter), atau ia terpaksa **mundur** (bola dimainkan balik minimal 3 meter).
- Penyerang yang tetap maju, bek yang hanya sekilas di depannya, dan operan yang dipotong tidak masuk hitungan ini. Operan yang dipotong ada di Interception.
- **BEK JAGO** muncul di bawah video dan di terminal: pemain tiap tim yang paling sering melakukannya, setelah minimal 2 kali. Pemain tengah dan depan yang melakukannya ditulis di baris **RAJIN BERTAHAN**. Pemain yang posisinya belum diketahui tetap masuk **BEK JAGO**.
- **BEK IKUT NAIK** menyebut bek yang memegang bola di depan (paling jauh 35 meter dari gawang lawan), setelah minimal 2 kali. Satu serangan dihitung sekali, dan 12 detik setelah sepak pojok tidak dihitung karena saat itu bek jangkung memang maju.
  - Siapa yang bek dibaca dari `posisi.txt`, atau ditebak dari cara mainnya kalau namanya tidak ada di sana.
  - **Bek belum terlihat naik** ada di **Detail**. Itu bukan bukti dia diam: kamera mengikuti bola, dan bek yang maju tanpa menerima bola tidak ketahuan. Di CSV 15 detik: `bek_naik_a`, `bek_belum_naik_a`.
- Daftar semua pemain ada di **Detail**, halaman ringkasan, rekap laga, dan CSV (`pemain_mematikan_a`); jumlah per tim di `bek_mematikan_a_laga`.
- Namanya dari papan nama selama bek itu mengadang. Begitu bola dioper, papan berganti ke bek lain. Kalau dua bek menjaga bersama, hanya yang tertulis di papan yang dicatat.
- **Direbut** hanya dihitung kalau penyerang yang kehilangan bola masih ada dalam 4 meter dari bola. Tanpa itu, pemain Real Sociedad (depan putih, punggung biru) yang berbalik badan dikira pemain Barcelona yang merebut bola. Loncatan letak bola yang mustahil juga menghentikan hitungan.
- Dicocokkan dengan gambar di sekitar 10 menit rekaman tiga laga (30 Desember 2026): 7 dihitung dan ketujuhnya benar, tetapi aturannya disetel pada rekaman yang sama. Hadangan yang tidak terhitung masih ada, terutama kalau kaus terbaca salah atau bola tidak terlihat, jadi angkanya lebih kecil daripada sebenarnya.

## Siapa yang sering menembak dan sering dipotong

- Tiap tembakan dan interception dicocokkan dengan nama pemain di layar: siapa yang menembak, operan siapa yang dipotong, dan siapa yang memotong.
- **PENYERANG TAJAM** muncul di bawah video dan di terminal: pemain tiap tim dengan gol terbanyak, lalu tembakan tepat terbanyak, setelah minimal 2 tembakannya tepat. Di CSV: `pemain_tajam_a` dan `pemain_tajam_b`. Permainan tidak menulis posisi, jadi bisa juga gelandang. Ini mencatat yang sudah terjadi, bukan menebak pencetak gol berikutnya.
- Di bawah video muncul `SERING MENEMBAK` dan `SERING DIPOTONG`, satu pemain per tim, setelah ia melakukannya minimal 2 kali. Daftar semua pemain ada di **Detail**, halaman ringkasan, dan CSV (`pemain_tembakan_a`, `pemain_dipotong_a`, `pemain_memotong_a`).
- Begitu bola ditendang, gim langsung mengganti nama pengoper dengan nama calon penerima. Karena itu pengoper diambil dari nama 0,3 detik sebelumnya. Kalau namanya belum jelas, atau kiper yang mengoper, tidak ada yang dicatat.
- Tembakan atau interception yang namanya belum terbaca dicoba lagi sampai 90 detik. Selama papan nama yang tampil belum terbaca, tidak ada yang dicatat atas nama pemain sebelumnya.
- Ejaan nama dibetulkan dari daftar `nama_pemain.txt` (nomor lalu nama), hanya kalau nomornya sama dan tulisannya hampir sama. Nama yang tidak ada di daftar tampil seperti yang terbaca; tambahkan sendiri satu baris per pemain, lalu buka ulang aplikasi. Baris tanpa nomor berlaku untuk nomor berapa pun, asalkan nama belakangnya sangat mirip dan huruf depannya sama; isinya pemain dari puluhan negara dan klub.
- Bacaan yang terlalu rusak untuk ditebak bisa ditulis sendiri di daftar itu: `19 D. SIDIBE = O. SWWIBE`. Nomor dan namanya diganti dengan yang di depan tanda sama dengan.
- **Tim tiap pemain:** dua nama yang tampil bersamaan di papan kiri dan kanan pasti dari tim yang berbeda. Kalau ada nama yang tercatat di kedua tim (misalnya karena aplikasi dibuka tepat sebelum turun minum), semua pemain dipisah ulang dari situ.
- **Satu pemain, satu baris:** nomor di papan nama kecil sering salah terbaca (27 jadi 1 atau 79), dan dulu itu membuat satu orang tercatat beberapa kali. Sekarang nama yang sama di tim yang sama digabung, dan nomor serta ejaan yang paling sering terbaca yang dipakai. Dua pemain yang memang bernama sama, misalnya TORRES 4 dan TORRES 11, tetap dua.
- **Semua laga dijumlahkan** di `rekaman/rekap_laga.html` (bagian "Pemain, dari semua laga") dan `rekaman/rekap_pemain.csv`, lengkap dengan angka per 90 menit. Diperbarui setiap laga selesai, atau dengan `python rekap.py`. Pemain yang sama dikenali dari tim, nomor, dan nama yang mirip, jadi salah baca satu dua huruf tidak memecah hitungannya.
- Tanda * berarti timnya baru tercatat kurang dari 5 laga, terlalu sedikit untuk menyebutnya kebiasaan.
- Hanya interception yang terlihat jelas yang dihitung, jadi angkanya lebih kecil daripada sebenarnya. Satu laga terlalu sedikit untuk menilai kebiasaan pemain.
- Posisi pemain (penyerang, bek) tidak ditampilkan gim, dan letaknya di lapangan tidak cukup untuk menebaknya: bek sayap sering terlihat sedepan penyerang.

## Nilai serangan

- **TAJAM / BIASA / TUMPUL** untuk tiap tim di bawah tabel, misalnya "GER TAJAM (cepat, lewat sayap kanan)". Alasannya ada di **Detail**, terminal menulisnya tiap menit, dan CSV menyimpannya di `serangan_a_laga` dan `pola_serangan_a`.
- Gol dibaca dari papan skor, jadi gol sebelum aplikasi mulai menonton ikut dihitung. Serangan dan tembakan tetap hanya yang terlihat.
- **TAJAM** kalau golnya 3 atau lebih, 2 sebelum menit 60, atau banyak dibanding serangan yang terlihat (minimal 2), atau minimal dua tanda ini ada: 75% serangan masuk kotak, sering menembak, sering tepat sasaran, atau sudah mencetak gol.
- **TUMPUL** kalau paling banyak 45% serangan masuk kotak, jarang menembak, dan belum ada tembakan tepat atau gol.
- **Pola:** "cepat" kalau biasanya paling lama 5,5 detik dari tengah lapangan ke kotak, "sabar" kalau minimal 8,5 detik. Sisi (sayap kiri, tengah, sayap kanan) dilihat dari tim yang menyerang, dan baru disebut kalau minimal 4 serangan terbaca dan 55% lewat sisi itu.

## Nilai pertahanan

- **KUAT / BIASA / RAPUH** untuk tiap tim di bawah tabel, dengan alasannya di **Detail**, juga di halaman ringkasan dan CSV (`pertahanan_a_laga`). Baru dinilai setelah 4 serangan lawan, 3 tembakan lawan, atau 2 kali kebobolan.
- **RAPUH** kalau kebobolan 3 gol atau lebih, 2 sebelum menit 60, atau banyak dibanding serangan lawan yang terlihat (minimal 2), atau minimal dua tanda ini ada: 75% serangan lawan masuk kotak, sering ditembak, sering kehilangan bola di belakang, sering membiarkan lawan bebas di kotak, bek sering dilewati, atau sudah kebobolan 2 gol.
- **KUAT** kalau paling banyak 45% serangan lawan masuk kotak, belum kebobolan, dan tidak ada tanda di atas.
- Sesudah menit 60, tim yang belum kebobolan tidak disebut RAPUH dan tim yang belum mencetak gol tidak disebut TAJAM. Beberapa serangan yang sempat terlihat tidak membantah hasil satu laga.
- "Sering ditembus dari kiri" dilihat dari tim yang bertahan, dan perlu minimal 3 serangan yang masuk kotak.
- Serangan yang hanya terlihat saat bolanya masuk kotak, misalnya sesudah pojok, ikut dihitung. Itu sebabnya angkanya bisa lebih besar daripada baris "Tembus ke kotak lawan".
- Nilai yang sudah muncul baru berganti kalau angkanya berubah cukup jelas, supaya tidak bolak-balik.
- **Kehilangan bola di belakang:** tim memegang bola minimal 1 detik di sepertiga lapangan sendiri, lalu lawan merebutnya di sana.
- **Lawan bebas:** tidak ada orang lain dalam jarak 4 meter dari penyerang di kotak, minimal 0,6 detik.
- Nilai serangan dan pertahanan menggambarkan yang sudah terjadi, untuk seluruh tim. Itu bukan ramalan gol: di catatan laga, tidak ada satu angka pun yang bisa menebak siapa yang mencetak gol berikutnya.

## Pola gol

Untuk tiap gol dan tembakan, gerakan bola, penyerang, dan bek selama 12 detik sebelumnya dibaca dalam meter.

- Saat gol, terminal menulis polanya, misalnya `Pola: umpan terobosan dari kanan, 3 detik dari tengah lapangan, bek BRA semua sudah terlewati`.
- **Cara**: umpan silang, umpan terobosan, bola panjang, tusukan dari sayap, sepak pojok, bola pantul, tembakan jauh, lari sendiri, lolos dari semua bek, serangan cepat, lewat tengah, atau lewat sayap. Kiri dan kanan dilihat dari tim yang menyerang.
- **Lari sendiri**: nama yang sama tetap di papan nama bawah selama bola dibawa maju minimal 18 meter. Papan kiri milik tim yang menyerang ke kanan. Tanpa Tesseract papan nama tidak dibaca, jadi pola ini tidak muncul.
- **Umpan terobosan** juga dikenali dari umpan pendek yang melewati minimal 2 bek sekaligus. Umpan tidak dihitung lagi kalau sesudahnya bola mundur lebih dari 5 meter.
- **Tembakan jauh** juga dikenali dari titik bola mulai melesat ke gawang, karena gambar pertama tembakan sering sudah beberapa meter di depan penendang.
- Kalau waktu tembakan jatuh saat umpan silang masih melayang, polanya dibaca saat bola sampai. Arah serangan yang ragu sesudah tayangan ulang memakai arah terakhir yang pasti.
- Kalau tembakannya tidak terbaca, waktunya diambil dari saat terakhir bola terlihat sebelum masuk gawang, bukan dari awal selebrasi.
- **Penyerang lawan bek**: jumlah di kotak, bek yang masih di depan bola, jarak lawan terdekat ke penembak, dan kecepatan lari kedua tim. Yang tidak terlihat tidak ditulis. Jarak ke penembak hanya diukur selebar kotak penalti, supaya pengumpan di sayap tidak dikira penembak.
- `POLA GOL` dan `POLA TEMBAKAN` di terminal menghitung cara tiap tim selama laga. Di CSV: `pola_gol_a`, `pola_tembakan_a`. Tiap gol disimpan di `analisis_..._gol.csv` (`cara_gol` dan kolom `gol_...`) dan ditulis di halaman ringkasan.
- Tiap tembakan, gol atau bukan, disimpan di `analisis_..._tembakan.csv` bersama perilaku beknya: `garis_bek_3d` dan `garis_bek` (rata-rata jarak empat bek terakhir ke garis gawang sendiri, 3 detik sebelum dan saat tembakan), bek di depan bola, bek di kotak, jarak ke penembak, dan kecepatan lari bek. `jadi_gol` diisi seperti pada catatan sinyal. `cek_peluang.py` membandingkan gol dengan tembakan lain; perlu paling sedikit 30 gol sebelum bisa disimpulkan.
- Batasnya disetel dengan melihat gambar 31 gol di rekaman, lalu dibandingkan dengan 13 tembakan lain. Lari sendiri kadang terlewat dan disebut umpan terobosan, dan serangan yang bolanya jarang terlihat tetap hanya disebut lewat tengah atau lewat sayap.

## Prediksi akan ada gol

- Keadaan **SINYAL GOL** tampil besar di atas video dan di jendela **Pemain dan nilainya**, diperbarui tiap 15 detik: terpenuhi atau belum, dan berapa dari 4 tandanya. Di jendela pemain, keempat tandanya ditulis dengan ✓ atau ✗. Peluang masih ada gol sampai akhir laga tetap ada di baris PELUANG dan hanya dihitung dari sisa waktu. Peluang tiap tim tidak ditampilkan lagi, hanya dicatat di CSV.
  - Totalnya dari sisa waktu. Pembagian ke tim dari jumlah tembakan yang terbaca: di catatan sampai 29 Desember 2026, tim dengan tembakan lebih banyak mencetak gol berikutnya 16 dari 23 kali (70%). Sepak pojok dan bola masuk kotak tidak membantu menebak, jadi tidak dipakai.
  - Ini peluang, bukan kepastian. Datanya baru 30 gol. Di CSV 15 detik: `peluang_gol_1` dan `peluang_gol_2`, urutannya sesuai nama di papan skor.
  - Apakah awal babak yang ramai pertanda akan ada gol, dihitung oleh `python cek_peluang.py` di bagian "Awal babak". Belum ada jawabannya sampai cukup banyak laga dipantau mulai menit 0 atau 45.
- `PELUANG` muncul di bawah video dan tiap menit di terminal: peluang masih ada minimal satu gol lagi (tim mana pun) sampai akhir laga, dan dalam 15 menit ke depan. Akhir laga dihitung menit 93, karena laga di catatan biasanya berjalan sampai sekitar situ. Di CSV 15 detik: `peluang_gol_lagi`.
- Dasarnya hanya sisa waktu: 79 gol dalam 3.030 menit yang ditonton, kira-kira 2,35 gol per 90 menit. Tembakan, keterbukaan, tempo, dan jumlah gol sebelumnya sudah diuji dan tidak membuat tebakannya lebih tepat, jadi tidak dipakai.
- Kekuatan tim (109 laga, 82 tim) dan selisih skor (130 laga) juga sudah diuji pada 29 Desember 2026 dan belum terbukti membantu. Kebanyakan tim baru tercatat 1 sampai 3 laga. Gol per 90 menit: 2,9 saat seri, 2,4 saat beda satu, 1,8 saat beda dua atau lebih. Layak diuji ulang kalau catatannya sudah jauh lebih banyak.
- **Sinyal pemain** ada di jendela **Pemain**, di sebelah nilainya: `GOL 8%` = peluang dia mencetak gol sampai akhir laga (kuning = 3 teratas di timnya), `SALAH 3x` = kesalahan dalam 15 menit terakhir, `NAIK +0,5` atau `TURUN -0,4` = perubahan nilai dalam 15 menit terakhir, dan `TAHAN 3/4` = tembakan yang diselamatkan kiper. Tiga teratas tiap tim juga tampil di jendela utama dan terminal (SINYAL GOL PEMAIN).
  - Peluang timnya dibagi ke pemain menurut posisi dan jumlah tembakannya. Di 17 gol yang pencetaknya jelas, 12 dicetak penyerang, 5 gelandang, tidak ada bek, dan pencetaknya ada di 3 teratas 11 kali (asal tebak: 5). Datanya masih sedikit. `cek_peluang.py` menghitungnya lagi di laga baru dari kolom `sinyal_gol_a/b` dan `pemain_gol_a/b`. Pemain yang sudah diganti masih ikut terhitung.
- Mulai menit 60, tulisan **SINYAL GOL TERPENUHI** muncul paling atas di jendela utama, di jendela **Pemain dan nilainya**, dan di terminal kalau 3 dari 4 tanda ada: skor imbang atau selisih 1 gol, satu tim sudah menembak 6 kali atau lebih (4 kali kalau laganya baru dibuka setelah menit 40, supaya babak pertama yang tidak terbaca tidak merugikan), ada pertahanan RAPUH, tempo tidak lambat. Golnya bisa dari tim mana pun. Kalau tandanya kurang, kedua jendela menulis SINYAL GOL BELUM ADA dan terminal diam. Tanda ini masih diuji dan tidak mengubah persentasenya: di catatan lama, gol 5 menit laga kemudian hampir sama seringnya dengan atau tanpa tanda. Jumlahnya dicatat di kolom `tanda_menit_60`, menit pertama yang terbaca di `dibaca_sejak_menit`, dan `cek_peluang.py` menghitung hasilnya di laga baru.
- Angkanya sama untuk semua laga pada menit yang sama. Ini peluang, bukan kepastian. `cek_peluang.py` membandingkannya dengan kenyataan.

- **IKUT MENYERANG** menghitung berapa pemain sebuah tim yang ada di depan (paling jauh 40 meter dari garis gawang lawan) saat timnya memegang bola di sana, rata-rata per serangan, setelah minimal 3 serangan. Permainan tidak menulis posisi, jadi bek tidak dikenali satu per satu; 7 orang atau lebih hampir pasti ada bek yang ikut. Di dua rekaman hitungannya sama atau kurang 1 sampai 2 orang dari yang terlihat. Di CSV: `ikut_naik_a_laga`, `ikut_naik_a_60s`, `naik_ramai_a_laga` (serangan dengan 7 orang atau lebih), `serangan_dihitung_a_laga`, sama untuk b, dan `ikut_naik` di catatan tembakan. Hubungannya dengan gol belum diuji.
- **TIM UNGGUL KENDUR** muncul kalau tim yang unggul tidak menembak selama 15 menit laga, sementara lawannya menembak atau lebih sering memotong operan (selisih minimal 2). Di CSV 15 detik: `kendur` (keterangannya, TIDAK, atau kosong kalau belum bisa dinilai). Ini keterangan, bukan prediksi, dan tidak mengubah `PELUANG`: baru dilihat di dua laga pada 29 Desember 2026.
- **BELUM GOL** menjelaskan kenapa sebuah tim belum mencetak gol: kiper lawan menahan (minimal 3 penyelamatan dan separuh tembakan), tembakannya melenceng (minimal separuh), atau jarang menembak (paling banyak 2 tembakan setelah 20 menit laga ditonton). Kalau alasannya tidak jelas, tidak ditulis. Hilang begitu tim itu mencetak gol. Di CSV 15 detik: `belum_gol`. Ini menjelaskan yang sudah terjadi, bukan ramalan, dan hanya menghitung tembakan yang terbaca.
- **PERMAINAN MANDEK** muncul kalau dalam 1 menit bola tidak masuk kotak dan tidak ada tembakan, sementara temponya lambat atau bola lama di tengah. Di CSV 15 detik: `mandek_60s` (YA, TIDAK, atau kosong kalau kurang terbaca). Ini keterangan, dan tidak mengubah `PELUANG`: di catatan lama tempo lambat cenderung lebih jarang diikuti gol (5% dibanding 8% dalam semenit, belum pasti), sedangkan bola yang lama di tengah tidak ada bedanya.

## Tanda sebelum gol

Tidak ada tanda yang memastikan gol. Yang ada hanya tanda yang membuat gol lebih mungkin, dan munculnya hanya beberapa detik sebelum tendangan.

- **BAHAYA! (tim) MENGANCAM** berkedip merah di kotak atas, dengan nama tim yang menyerang, saat salah satu dari tiga sinyal ini muncul: BEK KALAH LARI, BEK KETINGGALAN, atau RUANG KOSONG. Kedipan berhenti sekitar 4 sampai 6 detik setelah bahayanya lewat, dan langsung berhenti saat jeda atau tayangan ulang. Kebanyakan tidak berujung gol: di catatan 29 Desember 2026, 4 dari 38 ancaman jadi gol (sekitar 1 dari 10).
- **BEK KALAH LARI**: bola melaju lebih dari 5 meter per detik ke gawang, 8 sampai 45 meter dari garis gawang, dan paling banyak 1 orang di depannya. Ini muncul saat garis bek terlalu maju atau bek kalah cepat.
- **BEK KETINGGALAN**: penyerang sudah lolos dan yang tersisa kiper dan paling banyak 1 bek. Ini lebih dekat ke tendangan.
- **Bek yang memegang bola bukan bahaya:** operan mundur ke kiper juga melaju ke gawang tanpa penghadang. Karena itu sinyal tidak muncul kalau tim bertahan yang terakhir memainkan bola (3 detik terakhir, terlihat dua kali), dan kedipan berhenti begitu mereka merebutnya. Kolom `pemegang_bola` di `*_sinyal.csv` mencatat siapa yang terakhir memainkan bola saat sinyal muncul (penyerang / tidak terlihat), untuk memeriksa sinyal yang salah.
- **Jendela memanjang sendiri** kalau baris tulisan bertambah, supaya video tidak mengecil. Setelah ukurannya diubah dengan tangan, jendela dibiarkan.
- Semenit sebelumnya gol tidak bisa ditebak: di 57 laga yang tercatat tidak ada angka yang lebih baik daripada kebetulan, juga kalau semuanya digabung.
- Kedua sinyal itu bersama-sama mendahului 13 dari 27 gol, dan kira-kira 1 dari 5 atau 6 berujung gol (18%, perkiraan 13 sampai 26%). Aturannya disetel dari gol yang sama, jadi di laga baru bisa lebih rendah.
- Tiap sinyal (juga RUANG KOSONG) dicatat di `analisis_..._sinyal.csv`: waktu, tim, orang di depan bola, teman yang ikut maju, dan `jadi_gol`. Isinya `ya` kalau tim itu mencetak gol dalam 12 detik, `tidak` kalau tidak ada gol 150 detik kemudian, dan `tidak diketahui` kalau papan skor tidak terbaca atau laga berganti. Kosong berarti belum diputuskan. `.\.venv\Scripts\python.exe cek_peluang.py` menghitung persentasenya dari semua laga.
- Pola lain yang diuji tidak terbukti lebih baik: serangan cepat dari tengah, membawa bola sendiri, teman ikut maju, menang jumlah, masuk dari sayap, dan gabungan 18 ukuran.
- Saling serang belum terbukti: sesudah kedua tim menembak dalam semenit, gol lebih sering terjadi, tetapi itu baru 3 gol.

## Nilai kiper

- **BAGUS / BIASA / JELEK** untuk kiper tiap tim di bawah tabel, di terminal, di **Detail**, di halaman ringkasan (hanya BAGUS dan JELEK), dan di CSV (`kiper_nilai_a`, `kiper_alasan_a`). Baru dinilai setelah 3 tembakan ke kiper, 2 gol, atau 2 penyelamatan.
- **BAGUS** kalau minimal 3 penyelamatan jelas dan minimal 3 penyelamatan untuk tiap gol.
- **JELEK** kalau kebobolan minimal 2 gol dan golnya tidak kurang dari tembakan yang gagal. Gol yang terjadi tepat sesudah bek dilewati tidak dibebankan ke kiper.
- Gol di papan skor yang tidak sempat ditonton mencegah nilai BAGUS, tetapi tidak membuat kiper JELEK, karena penyelamatannya saat itu juga tidak terlihat.
- Tembakan yang hasilnya belum jelas bukan gol, jadi mencegah nilai JELEK, tetapi tidak pernah dipakai untuk memberi nilai BAGUS.
- Kalau gim sempat menampilkan jumlah tembakan tepat, angka itu yang dipakai: penyelamatan = tembakan tepat lawan dikurangi gol di papan skor.
- Tanda `kiper` di titik lemah memakai nilai yang sama.

## Tabel di bawah video

- Hanya total satu laga: bola masuk kotak lawan, tembakan, interception, tangkapan dan tepisan kiper, serta pojok. Pemain tanpa bola di kotak lawan ada di jendela rincian.
- **Tembakan (tepat)**: "7 (4)" berarti 7 tembakan, 4 di antaranya tepat sasaran.
- **Tangkap / tepis**: berapa kali kiper tim itu menangkap dan menepis tembakan lawan. Hanya untuk tembakan yang tercatat, jadi angkanya jumlah minimal.
- **Pojok**: jumlah sepak pojok tim itu.
- Tanda "—" berarti belum terbaca, bukan nol.
- Klik **Detail** untuk angka lain: 30 detik dan 1 menit, bek dilewati, lari pemain, laporan lama, dan arti penanda.

## Pemegang bola

- Kalau bola tidak terlihat sebentar (paling lama 1,5 detik) dan tim yang sama menyentuhnya sebelum dan sesudahnya, waktu itu dihitung milik tim tersebut. Operan ke teman satu tim juga ikut.
- Tidak disambung kalau ada perebutan bola, sentuhan lawan, jeda, atau arah serangan berubah.
- Di catatan, `kontrol_pct` sudah termasuk waktu yang disambung. `kontrol_terlihat_pct` hanya yang benar-benar terlihat.

## Sundulan

- Dicatat kalau bola yang melaju kencang berubah arah di dekat kepala pemain dan tidak ada kaki di dekatnya.
- Pemain yang melompat ikut dihitung: bola boleh berbelok sampai satu tinggi badan di atas atau di samping kepalanya, asal tidak ada kaki siapa pun di dekatnya. Di 18 catatan laga (30-31 Desember 2026) belokan seperti ini sama seringnya didahului bola panjang (50-56%) seperti sundulan yang sudah dihitung (53%); sentuhan kaki hanya 22%.
- Bola yang hanya lewat di belakang kepala pemain tidak dihitung, begitu juga bola yang sesaat sebelum atau sesudahnya terlihat di kaki pemain yang sama (operan sekali sentuh).
- Kalau kepala pemain kedua tim sama dekatnya, dicatat sebagai "duel udara" tanpa nama tim.
- Sundulan ke arah gawang juga dihitung sebagai tembakan.
- Sundulan pelan yang memantul naik juga dihitung. Kalau bolanya jatuh ke kaki pemain itu sendiri, itu kontrol dada dan tidak dihitung.
- Sundulan yang bolanya lalu bergerak pelan dihitung kalau bolanya mendatar atau naik dan tidak ada kaki di dekatnya.
- Bola boleh hilang paling lama 0,8 detik sebelum atau sesudah kepala, asal kedua jalurnya bertemu di sana.
- Sundulan yang hanya membelokkan bola sedikit (kurang dari 50 derajat), atau yang bolanya hilang lebih lama, tidak tercatat.

## Peluang gol (uji coba)

Tanda RENDAH, SEDANG, atau TINGGI untuk tiap tim, dari kejadian 90 detik terakhir. Kejadian lama makin kecil nilainya.

| Kejadian | Nilai |
|---|---|
| Serangan sampai ke kotak lawan | 1, atau 1,5 kalau bek yang menghadang paling banyak 3 |
| Tembakan | 1, atau 1,5 kalau dari dekat |
| Serangan yang gagal sampai kotak | 0,4 |
| Tiga serangan atau lebih | tambah 1 |

SEDANG mulai dari 1,2 dan TINGGI mulai dari 2,5. Setelah gol, nilainya mulai dari nol lagi.

**Tanda ini belum terbukti.** Nilainya ditentukan dengan perkiraan, bukan dipelajari dari gol. Setiap gol disimpan di `analisis_..._gol.csv` bersama tanda 15, 30, dan 60 detik sebelumnya. Untuk memeriksa apakah tandanya benar:

```
.\.venv\Scripts\python.exe cek_peluang.py
```

Perlu paling sedikit 30 gol, sebaiknya 100, sebelum hasilnya bisa disimpulkan.

### Uji empat tanda

Empat tanda ditetapkan 31 Desember 2026 dan diuji hanya di laga yang dipantau sesudahnya. Selama pengujian, tandanya jangan diubah.

| Tanda | Muncul saat |
|---|---|
| A | satu pemain sudah 3 tembakan tepat (gol ikut dihitung) |
| B | satu pemain lawan sudah 3 kali kehilangan bola atau gagal memotong operan |
| C | A dan B bersamaan |
| D | tim itu sudah 6 tembakan |

- Tiap tanda dihitung sekali per tim per laga, lalu dilihat apakah tim itu mencetak gol dalam 15 menit laga berikutnya. Gol yang tampil di papan dalam 45 detik pertama (waktu asli) tidak dihitung, karena bisa jadi itu tembakan yang memunculkan tandanya.
- Tanda yang baru muncul setelah menit 80, atau yang 15 menit sesudahnya tidak terlihat semua, tidak dihitung.
- Pembandingnya tim tanpa tanda itu di menit yang mirip (selisih paling jauh 5 menit) dan sama-sama unggul, seri, atau tertinggal.
- Hasilnya ada di bagian akhir `cek_peluang.py`, dan daftar tiap tanda disimpan di `rekaman/uji_tanda.csv`. Bandingannya baru dinilai setelah 30 gol baru.

Lama tiap tim memegang bola dalam 15 detik terakhir (`pegang_bola_a`, `pegang_bola_b`) ikut dicatat dan dibandingkan dengan gol oleh perintah yang sama. Tanda ini belum ditampilkan di layar karena buktinya baru 8 gol.

## Arah serangan

- Selama menit di papan skor masih di babak yang sama, arahnya ditentukan dari bukti seluruh babak itu. Tayangan ulang yang panjang tidak lagi dianggap turun minum.
- Kalau buktinya campur aduk, misalnya kedua kaus sama-sama gelap, arahnya disebut ragu dan tembakan belum diberi ke tim mana pun. Klik "Atur tim" lalu pilih warna dan sisi gawang supaya tetap dihitung.
- Ditentukan dari posisi rata-rata kedua tim selama permainan: tim yang menjaga gawang kiri rata-rata berdiri lebih ke kiri. Butuh sekitar 12 detik permainan yang terbaca.
- Setelah pasti, arah baru dibalik kalau posisi kedua tim menunjukkan sebaliknya sekitar 24 detik. Setelah jeda lebih dari 20 detik, misalnya turun minum, cukup 12 detik.
- Pilihan di **Atur tim** selalu menang.

## Laporan 15 detik

- Tim yang menyerang ditentukan dari serangan yang tercatat dan bola yang masuk kotak, misalnya "Putih menyerang, bola masuk kotak 2 kali". Pemegang bola tidak harus terlihat terus.
- "Belum ada serangan. Bola lebih banyak di tengah." berarti bolanya terbaca, tetapi tidak ada tim yang sampai ke daerah lawan.
- Tanda "(belum yakin)" muncul kalau buktinya baru sedikit, atau arah serangan belum pasti.
- Kalau jeda berlangsung lama, misalnya videonya berhenti, baris yang sama ditulis dua kali lalu cukup sekali "Masih jeda" sampai ada perubahan. CSV tetap mencatat semuanya.

## Tayangan ulang

- Aplikasi mempelajari sendiri letak papan skor dalam sekitar 6 detik. Kalau papan itu hilang setelah kamera berpindah, tayangan dianggap ulangan dan semua hitungan berhenti sampai papan muncul lagi.
- Tayangan ulang yang tetap menampilkan papan skor yang sama tidak bisa dikenali dengan cara ini.
- Setelah tayangan ulang yang panjang, menit yang sudah jauh maju langsung dianggap wajar sesuai lamanya jeda. Dulu menitnya bisa hilang satu menit lebih.
- Setelah tayangan ulang, bentuk papan yang benar selalu dicoba lagi. Dulu ia bisa terus dilewati, sehingga menit dan skor tidak terbaca walaupun papannya sudah tampil.
- Kalau letak video bergeser, papan skor langsung dicari dan dipelajari ulang. Kalau jam pertandingan ternyata terus berjalan, status "Dugaan replay" dibatalkan.

## Rekam pertandingan sebagai video

```powershell
.venv\Scripts\python.exe rekam_pertandingan.py --fps 15
```

- Yang direkam hanya jendela videonya. Jendela lain boleh menutupinya, tapi jangan perkecil jendela itu dan jangan pindah tab di dalamnya. Selama jendelanya tidak terbaca, gambar terakhir diulang.
- Tekan Ctrl+C untuk berhenti. Hasilnya `rekaman/pertandingan_....mp4`, tanpa suara. `--durasi 600` berhenti sendiri setelah 10 menit.
- `--layar` merekam kotak di layar seperti dulu, termasuk apa pun yang menutupinya.
- Untuk menganalisisnya, seret filenya ke Chrome dari `buka_saba.py`, putar, lalu jalankan `monitor_video.py`.

## Rekam bahan latihan bola

```powershell
.venv\Scripts\python.exe monitor_video.py --rekam
```

- Menyimpan setiap gambar yang dianalisis selama permainan ke `rekaman/latihan/<waktu>_laga<nomor>/`. Jeda, tayangan ulang, video yang membeku, dan gambar yang tertutup menu situs tidak disimpan. Tidak ada yang dikirim ke luar komputer.
- `daftar.csv` di folder yang sama mencatat waktu, menit, skor, dan perkiraan letak bola. Perkiraan itu belum tentu benar dan harus diperiksa sebelum dipakai melatih.
- Suara pertandingan ikut disimpan sebagai `suara_1.wav` (`rekam_suara.py`), sekitar 2 MB per menit. Hanya suara jendela videonya yang direkam; musik, telepon, dan notifikasi dari program lain tidak ikut. Tab lain di Chrome yang sama ikut terekam, jadi pakai Chrome khusus dari `buka_saba.py`.
- `suara.csv` mencatat kapan tiap berkas suara mulai, dengan jam yang sama seperti kolom `detik` di `daftar.csv`. Kalau video dibisukan di halamannya, monitor memberi tahu setelah 1 menit.
- Sekitar 100 MB per laga. Berhenti sendiri kalau folder `latihan` mencapai 6 GB atau sisa disk kurang dari 10 GB; analisis tetap jalan.

## Ringkasan pertandingan

- Dibuat otomatis di folder `rekaman` (`analisis_..._ringkasan.html`) saat aplikasi ditutup, dan diperbarui tiap menit.
- Tombol **Ringkasan** di aplikasi membukanya kapan saja.
- Dari catatan terbaru: `python ringkasan.py`. Untuk catatan tertentu: `python ringkasan.py rekaman\analisis_..._15s.csv`.
- Catatan dari versi lama yang kolomnya belum lengkap tidak bisa diringkas.
- Perhatikan bagian **Kepercayaan data**. Kalau rendah, hasilnya hanya perkiraan kasar.

## Ganti pertandingan

- Pindah ke pertandingan lain dikenali otomatis dari nama tim dan jam di papan skor. Hitungan mulai dari nol dan terminal menulis "Laga 2 terdeteksi".
- Biasanya perlu 8 sampai 16 detik setelah papan skor baru tampil. **Kenali ulang** tidak wajib ditekan. Kalau ditekan, laga baru tetap dikenali. Pada laga yang sama, hitungannya kembali begitu warna kedua tim dan nama di papan terbaca lagi. Kalau warna timnya ternyata lain, hitungan mulai dari nol.
- Kalau nama tim di papan tidak terbaca, laga baru tidak bisa dikenali.

## Menutup lalu membuka lagi aplikasi

- Hitungan laga disimpan tiap 5 detik di `rekaman/laga_terakhir.json`. Kalau aplikasi dibuka lagi pada laga yang sama, hitungannya diteruskan dan terminal menulis "Laga ... dilanjutkan". Kalau warna timnya kali ini terbaca berbeda, tiga pemain yang sama sudah cukup untuk mengenali timnya. Hanya untuk mode layar, dan tidak dengan `--tanpa-log`. Salinan yang sedikit lebih lama ada di `laga_terakhir_cadangan.json`, dipakai kalau komputer mati mendadak dan berkas utamanya rusak.
- Laga dianggap sama kalau nama kedua tim sama, skornya tidak berkurang, dan menitnya cocok dengan lama aplikasi ditutup (paling lama 30 menit). Kalau tidak cocok, hitungan mulai dari nol.
- Yang terjadi selama aplikasi tertutup tidak ikut terhitung.
- Tombol **Reset (R)** di Detail dan **Atur tim** tetap memulai hitungan dari nol.

## Papan skor

- Posisinya dicari otomatis, termasuk kalau area video sedikit bergeser. Posisi yang cocok diingat selama aplikasi berjalan.
- Ada 6 bentuk papan yang dikenal (`LAYOUTS` di `scoreboard_reader.py`). Kalau siaran memakai bentuk lain, skor, menit, dan nama tim tetap kosong.
- Menit dibaca dengan beberapa cara, dan yang dipakai adalah yang saling cocok. Lompatan menit yang tidak masuk akal diabaikan.
- Menit pertandingan dikenali dari bentuk angkanya memakai `model_jam.npz` (jangan dihapus), sekitar 0,03 detik per bacaan. Tesseract hanya dipakai untuk papan yang bentuk angkanya belum dikenal, dan untuk menit 100 ke atas.
- Angka skor dikenali dari bentuknya memakai `model_angka.npz` (jangan dihapus). Angka yang terpotong atau meragukan tidak dibaca, dan skor terakhir tetap dipakai.
- Angka yang meragukan dicocokkan dengan skor terakhir: skor hanya bisa tetap atau naik satu. Angka lain yang jelas tetap diterima.
- Setelah replay, papan dengan dua nama tim yang sama langsung dipercaya walaupun menitnya salah terbaca.
- Nama tim dicocokkan dengan warna bajunya dari arah serang (tim yang disebut pertama menyerang ke kanan di babak pertama), dari gol, dan dari garis warna di papan. Garis warna yang buram tidak dipercaya sendirian, karena bisa menampilkan warna kedua seragam. Biasanya nama muncul setelah 5 sampai 15 detik arah serang terbaca.
- Warna mana milik tim mana diketahui dari warna di papan skor, dari sisi lapangan yang diserang, atau dari pemainnya: tiga pemain yang pernah tercatat di salah satu tim itu di laga lain (`rekaman/rekap_pemain.csv`) sudah cukup. Di 80 laga lama, cara terakhir ini benar 65 kali dan tidak pernah salah; sisanya belum cukup nama.
- Menit 44 sampai 52 bisa berarti tambahan waktu atau babak kedua. Yang terlihat di menit itu baru dipakai setelah menitnya lewat 52 tanpa terputus.
- Kalau nama negara tidak muncul di samping warna tim, klik **Atur tim** dan pilih posisi tim di papan skor.
