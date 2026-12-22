"""Buka Chrome terpisah yang tetap menggambar video saat tertutup atau diperkecil."""
import argparse
import os
import subprocess
from pathlib import Path

PROFILE = Path(__file__).with_name(".chrome_saba")
OPTIONS = ("--disable-backgrounding-occluded-windows","--disable-renderer-backgrounding",
           "--disable-background-timer-throttling","--disable-features=CalculateNativeWinOcclusion",
           "--no-first-run","--no-default-browser-check","--new-window")


def find_chrome():
    for root in ("ProgramFiles","ProgramFiles(x86)","LOCALAPPDATA"):
        path = Path(os.environ.get(root,""))/"Google/Chrome/Application/chrome.exe"
        if path.is_file():
            return path


def command(chrome,url=None):
    # A separate profile is required: a running Chrome ignores new options.
    return [str(chrome),f"--user-data-dir={PROFILE}",*OPTIONS,*([url] if url else [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url",nargs="?",help="Alamat SABA. Kosongkan untuk mengetiknya sendiri di Chrome.")
    args = parser.parse_args()
    if args.url and not args.url.startswith(("http://","https://")):
        parser.error("Alamat harus diawali http:// atau https://")
    chrome = find_chrome()
    if not chrome:
        raise SystemExit("Google Chrome tidak ditemukan.")
    subprocess.Popen(command(chrome,args.url))
    print("Chrome khusus dibuka. Masuk ke SABA di sana, lalu pilih area dengan pilih_area_video.py.")


if __name__ == "__main__":
    main()
