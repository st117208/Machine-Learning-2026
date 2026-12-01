# -*- coding: utf-8 -*-
"""Скачивание 16 mat-файлов CWRU для варианта 21.

Нормальный подшипник: 97-100.mat (48 кГц, drive end).
Дефект 0,007": внутреннее кольцо 105-108, тело качения 118-121,
наружное кольцо @6:00 130-133 (12 кГц, drive end).

Файлы проверяются по размеру и SHA256; повторный запуск ничего не качает.
"""
import hashlib
import pathlib
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://engineering.case.edu/sites/default/files/"

# имя: (размер, sha256)
FILES = {
    "97.mat": (3903344, "16bf48babcf1c7ac224bc1a81cd9eafdb27e42d5cf559761907e067e8eeadf3c"),
    "98.mat": (7742720, "37e6612c05e65c415dcfa2ab27a3fda648a5863160fa898b884a14743044e045"),
    "99.mat": (15503928, "4b97e6b5361f45efb6951dc3b1aebcdb3b89cb69d0f96d6f5c297dd9f45eee75"),
    "100.mat": (7770624, "88a5990cb541320e91505a1d72139e1993500ffe6e292a451011667f4138ca78"),
    "105.mat": (2910768, "f80b0ea04fd06b372a0eaec7c056543ea37e4bb4727a5b173d2a5bacd2aa9cab"),
    "106.mat": (2928192, "e5cec7cdd138e6cd1deb9ed8634e5aaa9bc1bd7094ddc075bff606580eb6e883"),
    "107.mat": (2931672, "111ba8996a115684661a13c913bd74d8029a59294492f88aec7b03e175fdd388"),
    "108.mat": (2950416, "d415f0e65128bfa0b118c2051c988fb0dc6ce3e4c8aa45fdc5ad1d0967462e7d"),
    "118.mat": (2942112, "b00628f8dd8d1d930af77fa465d1e5cdb385fe259489053f91f3680bda7f640e"),
    "119.mat": (2914248, "bc72d9df7668219e004a0f711232b23ec0aed393eb9bd8f9f5483426f6b51330"),
    "120.mat": (2917752, "e0b7a584c49af52335ff0904a97d4afcf02d045625c582de63a7c85ce10b489c"),
    "121.mat": (2917752, "52f686e984ba8e9b04a047a57416271cdb322cee57ee105dce58926a24b966cb"),
    "130.mat": (2928192, "35a095307d0971477049b343a1b5981dde465a58fb7f233ad89b035068c1717d"),
    "131.mat": (2938632, "7883f7b83beadc54b2f301767f9145ce07055707182fb0278fdf0a6bb53ce3cb"),
    "132.mat": (2914248, "17a69ed5d2270b42532e678e35bbe2fa04a2cc413cf2bf9e88c7692de8662d18"),
    "133.mat": (2942112, "53f076cb0d905cf46bffaee7736abce8224ffed777deed03c0c863d762a90c71"),
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ok(path: pathlib.Path, size: int, digest: str) -> bool:
    return path.exists() and path.stat().st_size == size and sha256(path) == digest


def fetch(url: str, dst: pathlib.Path) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    part.replace(dst)


def main() -> None:
    for name, (size, digest) in FILES.items():
        dst = RAW / name
        if ok(dst, size, digest):
            print("ok     ", name, size)
            continue
        for attempt in range(1, 5):
            try:
                print("download", name, "attempt", attempt, flush=True)
                fetch(BASE + name, dst)
                if ok(dst, size, digest):
                    print("  ->", dst.stat().st_size, "sha256 ok", flush=True)
                    break
                raise ValueError("размер или SHA256 не совпали")
            except Exception as exc:
                print("  !!", type(exc).__name__, exc, flush=True)
                time.sleep(3)
        else:
            raise SystemExit(f"failed: {name}")

    print("\nSHA256 всех файлов:")
    for name, (size, digest) in FILES.items():
        path = RAW / name
        print(f"{name}  {path.stat().st_size:>9}  {sha256(path)}")


if __name__ == "__main__":
    main()
