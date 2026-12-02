"""Hämta de två testade OpenCV-modellerna. Kräver bara Pythons standardbibliotek."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

MODELLER = [
    {
        "fil": "face_detection_yunet_2023mar.onnx",
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "storlek": 232589,
    },
    {
        "fil": "face_recognition_sface_2021dec.onnx",
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/ba91a3b91d00d76e86540d4013f944bd6b514e39/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "storlek": 38696353,
    },
]


def kontrollera_fil(fil, modell):
    if not fil.is_file():
        raise ValueError(f"Saknas: {fil}")
    with fil.open("rb") as content:
        summa = hashlib.file_digest(content, "sha256").hexdigest()
    if fil.stat().st_size != modell["storlek"] or summa != modell["sha256"]:
        raise ValueError(f"Fel innehåll i {fil}. Flytta undan filen och försök igen. Ingen befintlig fil skrivs över.")


def fetch_model(modell, mapp, bara_kontrollera=False):
    fil = Path(mapp) / modell["fil"]
    if fil.exists() or bara_kontrollera:
        kontrollera_fil(fil, modell)
        return "Kontrollerad"

    fil.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=fil.parent, suffix=".part", delete=False) as ut:
            temp_path = Path(ut.name)
            with urlopen(modell["url"], timeout=60) as svar:
                totalt = 0
                while block := svar.read(1024 * 1024):
                    totalt += len(block)
                    if totalt > modell["storlek"]:
                        raise ValueError("Nedladdningen är större än den förväntade modellen.")
                    ut.write(block)
        # Kontrollera filens storlek och SHA-256 innan den får sitt riktiga namn.
        kontrollera_fil(temp_path, modell)
        temp_path.rename(fil)
        return "Hämtad och kontrollerad"
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapp", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--kontrollera", action="store_true", help="Kontrollera lokala filer utan nätverk.")
    args = parser.parse_args()
    try:
        for modell in MODELLER:
            status = fetch_model(modell, args.mapp, args.kontrollera)
            print(f"{status}: {modell['fil']}", flush=True)
    except (OSError, ValueError, URLError) as fel:
        parser.exit(1, f"Kunde inte förbereda modellerna: {fel}\n")


if __name__ == "__main__":
    main()
