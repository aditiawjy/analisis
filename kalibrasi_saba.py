"""Compare visual labels with the recorded 60-second metrics, without retraining on test matches."""
import csv
from functools import lru_cache
from pathlib import Path

from exchange import saba_openness

ROOT = Path(__file__).parent
LABELS = ROOT/"uji_shot"/"saba"/"keterbukaan.csv"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


@lru_cache(None)
def recorded(session):
    return read(ROOT/"rekaman"/f"analisis_{session}_15s.csv")


def features(row):
    def pair(field):
        return tuple(int(value) if value else "" for value in
                     (row[f"{field}_{side}_60s"] for side in "ab"))
    return (int(row["skor_keterbukaan_60s"]),int(row["pergantian_gerak_60s"]),
            pair("pemain_masuk"),pair("bola_masuk_serangan"),pair("tembakan"))


def examples():
    for label in read(LABELS):
        row, = [r for r in recorded(label["sesi"])
                if r["waktu"]==label["akhir"] and r["laga"]==label["laga"]]
        if int(row["detik"])<60:
            raise ValueError(label)
        yield label,features(row),int(label["dua_kotak"])


def main():
    data = list(examples())
    train,test = ([r for r in data if r[0]["bagian"]==part] for part in ("latih","uji"))
    if {r[0]["tim"] for r in train} & {r[0]["tim"] for r in test}:
        raise ValueError("Laga kalibrasi dan uji harus terpisah")
    errors = {}
    for players in range(1,5):
        for turns in range(1,5):
            errors[players,turns] = sum((saba_openness(*x,players,turns)[0]>=65)!=y
                                       for _,x,y in train)
    print("Ambang dengan kesalahan minimum (pemain, pergantian)",
          [k for k,v in errors.items() if v==min(errors.values())])
    for session,match,teams in sorted({(l["sesi"],l["laga"],l["tim"]) for l,_,_ in data}):
        windows = [features(r) for r in recorded(session) if r["laga"]==match
                   and int(r["detik"])>=60 and r["skor_keterbukaan_60s"]]
        print(teams,len(windows),"interval, terbuka sebelum dan sesudah",
              sum(x[0]>=65 for x in windows),sum(saba_openness(*x)[0]>=65 for x in windows))
    for rows in train,test:
        old = new = 0
        for label,x,y in rows:
            score,why = saba_openness(*x)
            old += (x[0]>=65)==y
            new += (score>=65)==y
            print(label["tim"],label["akhir"],y,x[0],score,why)
        print(rows[0][0]["bagian"],"jumlah",len(rows),"cocok sebelumnya",old,"sekarang",new)


if __name__=="__main__":
    main()
