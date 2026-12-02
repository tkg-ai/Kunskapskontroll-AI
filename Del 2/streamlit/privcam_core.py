import os
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DETEKTION = 0.70
LIKHET = 0.50  # Startgräns för jämförelsen. Behöver testas på nya personer.
MASKTYPER = ("Oskärpa", "Pixlar", "Svart")
FORMER = ("Oval", "Cirkel", "Ruta")
# Maskens storlek i förhållande till den normala ovalen. Mindre än 0,8 kan lämna delar av ett okänt ansikte
# synliga, och större än 1,3 tar onödigt mycket av bilden.
MIN_STORLEK, MAX_STORLEK = 0.8, 1.3
# En plats för modellerna i appen, testerna och notebooken. PRIVCAM_MODELS kan peka på en annan mapp.
MODELLMAPP = Path(os.environ.get("PRIVCAM_MODELS", Path(__file__).resolve().parent / "models"))


class PrivCam:
    def __init__(self, modellmapp=MODELLMAPP):
        modellmapp = Path(modellmapp)
        detektor = modellmapp / "face_detection_yunet_2023mar.onnx"
        recognizer = modellmapp / "face_recognition_sface_2021dec.onnx"
        for fil in (detektor, recognizer):
            # OpenCV ger ett svårläst fel när filen saknas. Säg vilken fil det gäller.
            if not fil.is_file():
                raise FileNotFoundError(f"Modellfilen saknas: {fil}")
        self.detektor = cv2.FaceDetectorYN.create(str(detektor), "", (320, 320), score_threshold=DETEKTION)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")
        # Maskens storlek, typ och form, och gränsen för igenkänning. Appen ändrar dem, notebooken använder standarden.
        self.maskering = {"storlek": 1.0, "typ": "Oskärpa", "form": "Oval"}
        self.likhet = LIKHET

    def hitta(self, bild, threshold=DETEKTION):
        # Notebooken provar olika trösklar. Sätt den vid varje anrop så ingen lägre gräns ligger kvar.
        self.detektor.setScoreThreshold(threshold)
        self.detektor.setInputSize((bild.shape[1], bild.shape[0]))
        _, ansikten = self.detektor.detect(bild)
        return [] if ansikten is None else ansikten

    def egenskaper(self, bild, ansikte):
        justerat = self.recognizer.alignCrop(bild, ansikte)
        vektor = self.recognizer.feature(justerat).ravel().copy()
        length = np.linalg.norm(vektor)
        if not np.isfinite(length) or length == 0:
            raise ValueError("Kunde inte beräkna ansiktets egenskaper.")
        # Ge vektorerna samma längd innan jag jämför hur lika ansiktena är.
        return vektor / length

    def registrera(self, bild, tidigare):
        ansikten = self.hitta(bild)
        if len(ansikten) != 1:
            raise ValueError("Bilden behöver innehålla exakt ett tydligt ansikte.")
        vektor = self.egenskaper(bild, ansikten[0])
        if tidigare and min(float(v @ vektor) for v in tidigare) < LIKHET:
            raise ValueError("Bilden skiljer sig för mycket. Prova samma person i bättre ljus.")
        return vektor

    def analysera(self, bild, profiler=None, extra_rutor=()):
        beslut = self.assess_faces(bild, profiler)
        return self.maskera(bild, beslut, extra_rutor), beslut

    def assess_faces(self, bild, profiler=None):
        # Hittar ansiktena och avgör vilka som får synas. Själva maskeringen görs i maskera.
        beslut = []
        for ansikte in self.hitta(bild):
            namn, likhet, marginal = None, None, None
            if profiler:
                try:
                    vektor = self.egenskaper(bild, ansikte)
                    matches = sorted(((float(vektor @ profil), person) for person, profil in profiler.items()), reverse=True)
                    likhet, kandidat = matches[0]
                    marginal = likhet - matches[1][0] if len(matches) > 1 else 1.0
                    # Ligger de två bästa träffarna för nära varandra får ansiktet vara censurerat.
                    if likhet >= self.likhet and marginal >= 0.05:
                        namn = kandidat
                except (ValueError, cv2.error):
                    pass
            beslut.append({"namn": namn, "likhet": likhet, "marginal": marginal,
                           "detektion": float(ansikte[-1]), "ruta": ansikte[:4].copy()})
        return beslut

    def maskera(self, bild, beslut, extra_rutor=()):
        resultat = bild.copy()
        for b in beslut:
            if b["namn"] is None:
                apply_face_mask(resultat, b["ruta"], **self.maskering)
        # Hittas inget ansikte visas bilden som den är. Extra rutor är ansikten som nyss
        # försvann, till exempel när någon tittar ner. De maskeras en kort stund till.
        # Ett ansikte som syns nu har redan sin mask, så då hoppas den gamla rutan över.
        for ruta in extra_rutor:
            if not any(samma_ansikte(ruta, b["ruta"]) for b in beslut):
                apply_face_mask(resultat, ruta, **self.maskering)
        return resultat


    def bearbeta(self, bild, profil=None):
        profiler = profil if isinstance(profil, dict) else ({"Profil 1": profil} if profil is not None else {})
        resultat, beslut = self.analysera(bild, profiler)
        return resultat, len(beslut), sum(b["namn"] is not None for b in beslut)


def samma_ansikte(gammal, ny):
    # Samma ansikte om mitten av den gamla rutan ligger inne i den nya.
    x, y, w, h = map(float, gammal)
    nx, ny_, nw, nh = map(float, ny)
    return nx <= x + w / 2 <= nx + nw and ny_ <= y + h / 2 <= ny_ + nh


def uppdatera_minne(minne, beslut, nu, max_age):
    # Ett ansikte som syns ersätter sin gamla ruta, så att det bara får en mask som följer med.
    # Ett ansikte som tappats behåller sin senaste ruta en kort stund.
    kvar = [(ruta, tid) for ruta, tid in minne
            if nu - tid < max_age and not any(samma_ansikte(ruta, b["ruta"]) for b in beslut)]
    return kvar + [(b["ruta"], nu) for b in beslut if b["namn"] is None]

def statusfont():
    for fil in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(fil, 16)
        except OSError:
            continue
    return ImageFont.load_default_imagefont()


STATUSFONT = statusfont()


def rita_status(bild, beslut):
    visning = Image.fromarray(cv2.cvtColor(bild, cv2.COLOR_BGR2RGB))
    penna = ImageDraw.Draw(visning)
    for ansikte in beslut:
        x, y, w, h = ansikte["ruta"].astype(int)
        color = (40, 200, 40) if ansikte["namn"] else (240, 70, 30)
        penna.rectangle((x, y, x + w, y + h), outline=color, width=2)
        namn = ansikte["namn"] or "Maskeras"
        score = "--" if ansikte["likhet"] is None else f'{ansikte["likhet"]:.2f}'
        penna.text((max(0, x), max(0, y - 22)), f"{namn} | likhet {score}",
                   fill=color, font=STATUSFONT)
    return cv2.cvtColor(np.asarray(visning), cv2.COLOR_RGB2BGR)


def apply_face_mask(bild, ruta, storlek=1.0, typ="Oskärpa", form="Oval"):
    # Anonymiserar ansiktet med en oval, cirkel eller ruta: oskärpa, grova rutor eller svart.
    x, y, w, h = map(float, ruta)
    storlek = min(MAX_STORLEK, max(MIN_STORLEK, float(storlek)))
    # Normal storlek: lite marginal runt ansiktsrutan så att panna, haka och sidor täcks.
    ax, ay = w * 0.60 * storlek, h * 0.70 * storlek
    if form == "Cirkel":
        # Cirkeln får den större radien, så att hela ansiktet fortfarande täcks.
        ax = ay = max(ax, ay)
    centrum = (int(x + w / 2), int(y + h / 2))
    axlar = (max(1, int(ax)), max(1, int(ay)))
    x0, x1 = max(0, centrum[0] - axlar[0]), min(bild.shape[1], centrum[0] + axlar[0] + 1)
    y0, y1 = max(0, centrum[1] - axlar[1]), min(bild.shape[0], centrum[1] + axlar[1] + 1)
    if x0 >= x1 or y0 >= y1:
        return
    utsnitt = bild[y0:y1, x0:x1]
    mask = np.zeros(utsnitt.shape[:2], dtype=np.uint8)
    if form == "Ruta":
        mask[:] = 255
    else:
        cv2.ellipse(mask, (centrum[0] - x0, centrum[1] - y0), axlar, 0, 0, 360, 255, -1)
    if typ == "Svart":
        utsnitt[mask > 0] = 0
        return
    if typ == "Pixlar":
        # Förminska till rutor på ungefär en åttondel av ansiktet och förstora utan utjämning.
        ruta = max(4, int(min(w, h) / 8))
        liten = cv2.resize(utsnitt, (max(1, utsnitt.shape[1] // ruta), max(1, utsnitt.shape[0] // ruta)),
                           interpolation=cv2.INTER_AREA)
        pixlar = cv2.resize(liten, (utsnitt.shape[1], utsnitt.shape[0]), interpolation=cv2.INTER_NEAREST)
        utsnitt[mask > 0] = pixlar[mask > 0]
        return
    # När ansiktet fyller bilden går det snabbare att lägga oskärpan på ett mindre utsnitt.
    # Skala sedan upp det igen så att masken täcker samma område.
    skala = min(1.0, 64 / max(utsnitt.shape[:2]))
    liten = cv2.resize(utsnitt, (max(1, round(utsnitt.shape[1] * skala)),
                                max(1, round(utsnitt.shape[0] * skala))), interpolation=cv2.INTER_AREA)
    suddigt = cv2.GaussianBlur(liten, (0, 0), max(0.5, max(5, min(w, h) / 5) * skala))
    suddigt = cv2.resize(suddigt, (utsnitt.shape[1], utsnitt.shape[0]), interpolation=cv2.INTER_LINEAR)
    utsnitt[mask > 0] = suddigt[mask > 0]


def vrid(bild, grader):
    # Mobilen sparar stående film liggande och anger vridningen separat. Vrid så att ansiktena står upp.
    if grader in (90, -270):
        return cv2.rotate(bild, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if grader in (-90, 270):
        return cv2.rotate(bild, cv2.ROTATE_90_CLOCKWISE)
    if grader in (180, -180):
        return cv2.rotate(bild, cv2.ROTATE_180)
    return bild


def read_frames(fil):
    # Filmen ruta för ruta, vriden rätt och med högst 1280 bildpunkter på längsta sidan.
    try:
        source = av.open(str(fil))
    except av.error.FFmpegError:
        # Felet från PyAV innehåller serverns sökväg. Visa ett eget meddelande i stället.
        raise ValueError("Filmen kunde inte läsas. Prova ett annat klipp, till exempel MP4 från mobilen.") from None
    with source:
        if not source.streams.video:
            raise ValueError("Filen saknar ett videospår.")
        video = source.streams.video[0]
        takt = video.average_rate or 25
        storlek = None
        for nr, frame in enumerate(source.decode(video)):
            if nr >= 4500:
                raise ValueError("Klippet är för långt. Börja med ett kortare klipp (högst 4500 bildrutor).")
            bild = vrid(frame.to_ndarray(format="bgr24"), frame.rotation)
            if storlek is None:
                # Mobilfilm i 1080p eller 4K tog för lång tid.
                skala = min(1.0, 1280 / max(bild.shape[:2]))
                storlek = (max(2, round(bild.shape[1] * skala) // 2 * 2), max(2, round(bild.shape[0] * skala) // 2 * 2))
            yield cv2.resize(bild, storlek, interpolation=cv2.INTER_AREA), takt, storlek


def rutor_runt(alla, nr, frame_radius):
    # Okända ansikten i bildrutorna runt nr, närmast först. Varje ansikte räknas en gång: en ruta som
    # ligger på samma ställe som en redan sedd ruta hör till samma ansikte, även när det rör sig lite.
    sedda = [b["ruta"] for b in alla[nr]]
    extra = []
    for distance in range(1, frame_radius + 1):
        for annan in (nr - distance, nr + distance):
            if not 0 <= annan < len(alla):
                continue
            for b in alla[annan]:
                ny = not any(samma_ansikte(b["ruta"], s) or samma_ansikte(s, b["ruta"]) for s in sedda)
                sedda.append(b["ruta"])
                if ny and b["namn"] is None:
                    extra.append(b["ruta"])
    return extra


def bearbeta_video(content, motor, profil, framsteg=None):
    # Ta bort de tillfälliga filerna även om något går fel.
    with TemporaryDirectory(prefix="privcam_") as mapp:
        original = Path(mapp) / "invideo"
        resultatfil = Path(mapp) / "resultat.mp4"
        original.write_bytes(content)
        # Första genomgången letar efter ansikten i varje bildruta.
        alla, takt, storlek = [], 25, None
        for bild, takt, storlek in read_frames(original):
            alla.append(motor.assess_faces(bild, profil))
            if framsteg and len(alla) % 10 == 0:
                framsteg("Letar efter ansikten", len(alla))
        if not alla:
            raise ValueError("Videon innehåller inga läsbara bildrutor.")
        # Andra genomgången maskerar. Ett okänt ansikte maskeras också upp till en sekund före och efter
        # att det hittades, så att det inte syns i rutor där detektorn tappade det, till exempel när
        # någon vände sig bort en stund.
        frame_radius = max(1, round(takt))
        with av.open(str(resultatfil), "w") as output:
            ut = output.add_stream("libx264", rate=takt)
            ut.width, ut.height = storlek
            ut.pix_fmt = "yuv420p"
            for nr, (bild, _, _) in enumerate(read_frames(original)):
                if nr >= len(alla):
                    break
                ny = av.VideoFrame.from_ndarray(motor.maskera(bild, alla[nr], rutor_runt(alla, nr, frame_radius)),
                                                format="bgr24")
                ny.pts = nr
                for paket in ut.encode(ny):
                    output.mux(paket)
                if framsteg and (nr + 1) % 10 == 0:
                    framsteg("Maskerar", nr + 1)
            for paket in ut.encode():
                output.mux(paket)
        # Antal bildrutor, rutor utan ansikte, godkända som visas och rutor med okända ansikten.
        namn = sorted({b["namn"] for beslut in alla for b in beslut if b["namn"]})
        unknown_faces = sum(any(b["namn"] is None for b in beslut) for beslut in alla)
        return resultatfil.read_bytes(), len(alla), sum(not beslut for beslut in alla), namn, unknown_faces
