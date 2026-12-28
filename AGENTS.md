# Catatan proyek

- `.venv` dibuat dengan uv (Python 3.12): `uv venv --clear --seed --python 3.12 .venv` lalu `uv pip install --python .venv/Scripts/python.exe -r requirements.txt`.
- Tes: `.venv/Scripts/python.exe -m unittest discover -p "test_*.py"`; logika OCR bisa diuji dengan subprocess.run Tesseract yang ditiru (mock).
- Tesseract 5.4 (UB-Mannheim, winget) terpasang per-user di `%LOCALAPPDATA%\Programs\Tesseract-OCR` (tidak di PATH); `find_tesseract()` juga mencari di sana.
- Verifikasi cepat: `py -m py_compile monitor_video.py pilih_area_video.py rekam_pertandingan.py`
- Uji asap mode stream: `python monitor_video.py --sumber rekaman\<file>.mp4 --debug-ocr` (catatan tersimpan otomatis; `--tanpa-log` untuk mematikannya)
- Kalibrasi scoreboard stream: `--area-skor` / `--area-menit` (pecahan x1,y1,x2,y2), cek crop di `rekaman/debug_ocr/`.
- Mode layar: pilih area skor/menit dengan `python pilih_area_video.py --papan skor` / `--papan menit`.
- Rekaman contoh (EA FC, 950x534): skor bertumpuk vertikal di sekitar `0.169,0.039,0.1875,0.108`, menit di `0.053,0.039,0.103,0.072`; pada 640x360 angkanya hanya 4-8 px sehingga OCR belum terbaca.
- Stream twitch.tv/ai_rivals_1 (EA FC, gaya Premier League, skor kiri-kanan): `--area-skor 0.109,0.092,0.161,0.128 --area-menit 0.109,0.131,0.161,0.164`.
- Panel statistik gim (`official_stats.py`, `model_panel.npz`): letak dalam satuan 950x534 yang berlaku untuk semua ukuran video; angka resmi disimpan di `ScoreTracker.official` menurut urutan nama di papan skor.
- Bentuk papan skor yang dikenal ada di `LAYOUTS` (`scoreboard_reader.py`, satuan 950x534). Siaran dengan bentuk baru: tambahkan kotaknya di sana, dan kode timnya di `TEAM_CODES` hanya kalau sudah pernah terlihat. Kiper yang tidak bernomor 1 ditambahkan ke `KEEPERS` (`player_form.py`).
- Skor dideteksi dari perubahan gambar (`ScoreChangeDetector`), bukan OCR; isi `--skor-awal` sesuai skor saat mulai.
