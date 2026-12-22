import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from radar import Pressure


COLUMNS = ("detik_sejak_mulai", "tempo", "indeks_tempo", "pola_visual",
           "pertandingan", "skor", "menit", "fase", "kejadian",
           "penanda_terang_xy", "penanda_gelap_xy", "bola_x", "bola_y", "zona_bola",
           *Pressure.columns)


def save_report(path, video, channel, row):
    with closing(sqlite3.connect(path, timeout=0.3)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS laporan (
                video TEXT NOT NULL, channel TEXT, waktu_utc TEXT DEFAULT CURRENT_TIMESTAMP,
                detik_sejak_mulai REAL NOT NULL, tempo TEXT, indeks_tempo REAL, pola_visual TEXT,
                pertandingan INTEGER NOT NULL, skor TEXT, menit TEXT, fase TEXT, kejadian TEXT,
                penanda_terang_xy TEXT, penanda_gelap_xy TEXT, bola_x REAL, bola_y REAL, zona_bola TEXT,
                radar_valid_detik REAL, tekanan_detik REAL, masuk_kotak_kiri INTEGER,
                masuk_kotak_kanan INTEGER, kembali_tengah INTEGER, tanpa_masuk_kotak INTEGER,
                penanda_sekitar_bola REAL, momentum TEXT, hasil_visual TEXT,
                PRIMARY KEY(video, pertandingan, detik_sejak_mulai)
            )
        """)
        fields = ("video", "channel", *COLUMNS)
        values = (video, channel, *(None if v == "" else v for v in row))
        db.execute(f"INSERT INTO laporan ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})", values)


def recent(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("""
            SELECT video, pertandingan, channel, count(*), sum(CASE WHEN kejadian='GOL' THEN 1 ELSE 0 END),
                   round(avg(indeks_tempo), 1)
            FROM laporan GROUP BY video, pertandingan
            ORDER BY max(waktu_utc) DESC, video DESC, pertandingan DESC LIMIT 20
        """).fetchall()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="20 pertandingan terakhir per segmen rekaman.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "rekaman")
    args = parser.parse_args()
    path = args.output_dir / "histori.sqlite3"
    if not path.is_file():
        raise SystemExit("Belum ada histori. Jalankan Auto Record hingga laporan live pertama.")
    for video, number, channel, count, goals, tempo in recent(path):
        print(f"{video} #{number} | {channel or '-'} | {count} laporan | Gol terdeteksi: {goals}"
              f" | Tempo rata-rata: {tempo if tempo is not None else '-'}")
