import argparse
import ctypes
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import mss

from scoreboard_reader import FIELDS, LAYOUTS, profile_path

AREA_PATH = Path(__file__).with_name("area_video.json")
STAT_PATHS = {
    "home": AREA_PATH.with_name("shot_home.json"),
    "away": AREA_PATH.with_name("shot_away.json"),
}
SCOREBOARD_PATHS = {
    "skor": AREA_PATH.with_name("area_skor.json"),
    "menit": AREA_PATH.with_name("area_menit.json"),
}


def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def main(area_path=AREA_PATH, area_name="video",board=False,layout=None):
    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    try:
        with mss.MSS() as capture:
            monitor = capture.monitors[0]
            if board:
                monitor = json.loads(AREA_PATH.read_text(encoding="utf-8"))
            screenshot = capture.grab(monitor)
    except Exception as error:
        messagebox.showerror("Tangkapan layar gagal", str(error), parent=root)
        root.destroy()
        return

    preview = tk.PhotoImage(
        data=f"P6\n{screenshot.width} {screenshot.height}\n255\n".encode()
        + screenshot.rgb,
        format="PPM",
    )
    avail_w = max(1, root.winfo_screenwidth() - 60)
    avail_h = max(1, root.winfo_screenheight() - 140)
    scale = max(
        1,
        (screenshot.width + avail_w - 1) // avail_w,
        (screenshot.height + avail_h - 1) // avail_h,
    )
    preview = preview.subsample(scale, scale)
    zoom = max(1,min(4,avail_w//preview.width())) if board else 1
    if zoom>1:
        preview = preview.zoom(zoom,zoom)
    regions = {}
    root.title(f"Pilih Area {area_name}")
    hint = tk.Label(root, text=f"Seret untuk memilih {area_name}. Enter untuk simpan, Esc untuk batal.")
    hint.pack()
    def prompt():
        field = FIELDS[len(regions)].replace("_"," ")
        hint.config(text=f"{len(regions)+1}/5: Pilih {field} saja. Tim 1 = atas/kiri. Enter lanjut, Esc batal.")
    if board:
        prompt()
    canvas = tk.Canvas(root, width=preview.width(), height=preview.height(),
                       highlightthickness=0, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, image=preview, anchor="nw")
    rectangle = canvas.create_rectangle(0, 0, 0, 0, outline="#ff453a", width=2)
    start = end = None

    def point(event):
        return (
            min(max(event.x, 0), preview.width()),
            min(max(event.y, 0), preview.height()),
        )

    def drag(event):
        nonlocal end
        if start is None:
            return
        end = point(event)
        canvas.coords(rectangle, *start, *end)

    def begin(event):
        nonlocal start
        start = point(event)
        drag(event)

    def save(_event):
        nonlocal start
        if start is None:
            return
        if board:
            x,u = sorted((start[0],end[0]))
            y,v = sorted((start[1],end[1]))
            if min(u-x,v-y)<4*zoom:
                return
            regions[FIELDS[len(regions)]] = (x/preview.width(),y/preview.height(),
                                             u/preview.width(),v/preview.height())
            if len(regions)<len(FIELDS):
                start = None
                canvas.coords(rectangle,0,0,0,0)
                prompt()
                return
            try:
                path = profile_path(layout)
                path.write_text(json.dumps(regions,indent=2)+"\n",encoding="utf-8")
                print(f"Profil papan skor: {path}")
            except OSError as error:
                messagebox.showerror("Gagal menyimpan profil",str(error),parent=root)
            root.destroy()
            return
        x1, x2 = sorted((start[0] * scale, min(end[0] * scale, screenshot.width)))
        y1, y2 = sorted((start[1] * scale, min(end[1] * scale, screenshot.height)))
        x1, x2 = min(x1, screenshot.width), min(x2, screenshot.width)
        y1, y2 = min(y1, screenshot.height), min(y2, screenshot.height)
        if x1 == x2 or y1 == y2:
            return
        area = {
            "left": monitor["left"] + x1,
            "top": monitor["top"] + y1,
            "width": x2 - x1,
            "height": y2 - y1,
        }
        try:
            area_path.write_text(json.dumps(area, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            messagebox.showerror("Gagal menyimpan area", str(error), parent=root)
            return
        print(area)
        root.destroy()

    canvas.bind("<ButtonPress-1>", begin)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", drag)
    root.bind("<Return>", save)
    root.bind("<space>", save)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.deiconify()
    canvas.focus_set()
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pilih area video atau angka statistik.")
    parser.add_argument("--statistik", choices=STAT_PATHS, help="Pilih angka Shots on Target untuk tim ini.")
    parser.add_argument("--papan", choices=[*SCOREBOARD_PATHS,"lengkap"], help="Pilih skor, menit, atau kelima area papan skor.")
    parser.add_argument("--format",choices=LAYOUTS,help="Simpan profil per format untuk pencarian otomatis.")
    args = parser.parse_args()
    if args.statistik:
        main(STAT_PATHS[args.statistik], f"angka Shots on Target {args.statistik.title()}")
    elif args.papan=="lengkap":
        main(area_name="papan skor",board=True,layout=args.format)
    elif args.papan:
        main(SCOREBOARD_PATHS[args.papan], f"{args.papan} pada scoreboard")
    else:
        main()
