from fractions import Fraction
from io import BytesIO
from threading import RLock
from time import monotonic

import av
import cv2
import numpy as np

from privcam_core import MODELLMAPP, PrivCam, rita_status, uppdatera_minne
from privcam_person import INSTRUKTION, bildprov, granska, add_sample, next_angle, rita_guide, riktning, vinkel

MINNE_S = 0.5  # Så länge masken ligger kvar där ett ansikte nyss fanns.
MAX_EFTER_S = 0.25  # Så mycket bilden får släpa efter innan gamla rutor hoppas över.


class LiveKamera:
    def __init__(self, modellmapp=MODELLMAPP):
        self.motor = PrivCam(modellmapp)
        # Låset gör att kameran och knapparna inte ändrar samma uppgifter samtidigt.
        self.lock = RLock()
        self.profiler = {}
        self.test_mode = False
        self.beslut = []
        # Rutor för maskerade ansikten och när de sågs.
        self.minne = []
        self.fel = ""
        self.inspelningsfel = ""
        self.senaste = 0.0
        self.senaste_bild = None
        self.ms = 0.0
        # För att se om rutorna släpar efter: minsta skillnad mellan klockan och rutans tid.
        self.minsta = None
        self.sista_tid = 0.0
        self.hoppade = 0
        self.senaste_ut = None
        self.inspelning = False
        self.buffert = None
        self.container = None
        self.stream = None
        self.film = None
        # Bildrutor i inspelningen och hur många av dem som saknade ansikte, som för en uppladdad film.
        self.inspelade = 0
        self.utan_ansikte = 0
        self.approved_names = set()
        self.unknown_faces = 0
        self.starttid = None
        self.sista_pts = -1
        # Lägg till person: "person" visar originalet med en guide, "mask" censurerar okända ansikten.
        self.mode = "mask"
        self.prover = []
        self.nya = []
        self.stabil = 0
        # Guidens text byts först när den nya har gällt en stund, så att den hinner läsas.
        self.visad_text = None
        self.kandidat, self.kandidat_tid, self.hold_until = None, 0.0, 0.0

    def configure(self, profiler, test_mode, mode="mask", prover=(), maskering=None, likhet=None):
        with self.lock:
            self.profiler = {namn: v.copy() for namn, v in profiler.items()}
            self.test_mode = test_mode
            if maskering:
                self.motor.maskering = dict(maskering)
            if likhet:
                self.motor.likhet = likhet
            if mode != self.mode:
                # Vid lägesbyte töms senaste bilden. Då följer bilden från registreringen inte med till Foto eller Video.
                self.senaste_ut = self.senaste_bild = self.minsta = self.visad_text = None
                self.mode = mode
            # Prover som tagits men inte hämtats än ska också räknas.
            self.prover = list(prover) + list(self.nya)

    def guidetext(self):
        with self.lock:
            return self.visad_text

    def take_samples(self):
        with self.lock:
            nya, self.nya = self.nya, []
            return nya

    def starta(self):
        with self.lock:
            if self.inspelning:
                return
            self.film = None
            self.inspelningsfel = ""
            self.buffert = BytesIO()
            self.container = None
            self.stream = None
            self.starttid = None
            self.sista_pts = -1
            self.inspelade = self.utan_ansikte = self.unknown_faces = 0
            self.approved_names = set()
            self.inspelning = True

    def stoppa(self):
        with self.lock:
            self.inspelning = False
            if self.container is not None:
                try:
                    for paket in self.stream.encode():
                        self.container.mux(paket)
                    self.container.close()
                    self.film = self.buffert.getvalue()
                except Exception:
                    self.cancel_recording()
                finally:
                    self.container = None
                    self.stream = None
                    self.buffert = None
            else:
                self.buffert = None

    def cancel_recording(self):
        # Om inspelningen misslyckas ska det inte gå att spara en trasig film.
        self.inspelning = False
        self.film = None
        self.inspelningsfel = "Inspelningen kunde inte sparas. Starta en ny inspelning."
        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
        self.container = self.stream = self.buffert = None

    def kamera_stoppad(self):
        with self.lock:
            self.stoppa()
            self.senaste = 0.0
            self.senaste_bild = None
            self.beslut = []
            self.minne = []
            self.minsta = self.senaste_ut = self.visad_text = None

    def stream_ended(self):
        # Strömmen tog slut, till exempel vid byte av kamera. En inspelning fortsätter med nästa ström.
        with self.lock:
            self.senaste_bild = None
            self.minne = []
            self.minsta = self.senaste_ut = None

    def foto(self):
        with self.lock:
            if self.senaste_bild is None or monotonic() - self.senaste > 2:
                raise ValueError("Vänta på kamerabilden och försök igen.")
            return self.senaste_bild.copy(), list(self.beslut)

    def status(self):
        with self.lock:
            return self.inspelning, self.film, list(self.beslut), self.inspelningsfel or self.fel, self.ms, self.senaste

    def take_recording(self):
        # Den färdiga inspelningen lämnas ut en gång och visas sedan i resultatrutan.
        with self.lock:
            if self.film is None:
                return None
            film, self.film = self.film, None
            return film, self.inspelade, self.utan_ansikte, sorted(self.approved_names), self.unknown_faces

    def spela_in(self, bild, tid):
        if self.starttid is None:
            self.starttid = tid
            self.container = av.open(self.buffert, "w", format="mp4")
            self.stream = self.container.add_stream("libx264", rate=15)
            self.stream.width = bild.shape[1] // 2 * 2
            self.stream.height = bild.shape[0] // 2 * 2
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = Fraction(1, 1000)
        if tid - self.starttid >= 60 or self.buffert.tell() > 30_000_000:
            self.stoppa()
            return
        bild = cv2.resize(bild, (self.stream.width, self.stream.height))
        ruta = av.VideoFrame.from_ndarray(bild, format="bgr24")
        # Filmen ska följa tiden mellan bilderna, även när kameran går lite långsamt.
        ruta.pts = max(self.sista_pts + 1, round((tid - self.starttid) * 1000))
        ruta.time_base = Fraction(1, 1000)
        self.sista_pts = ruta.pts
        for paket in self.stream.encode(ruta):
            self.container.mux(paket)
        self.inspelade += 1
        self.utan_ansikte += not self.beslut
        self.approved_names.update(b["namn"] for b in self.beslut if b["namn"])
        self.unknown_faces += any(b["namn"] is None for b in self.beslut)

    def efter(self, frame, start):
        # Hinner analysen inte med köas rutorna, och bilden släpar efter allt mer.
        # Jämför klockan med rutans tid. Den minsta skillnaden räknas som ingen fördröjning.
        tid = frame.time
        if tid is None or np.isnan(tid):
            # Utan tidsstämpel går fördröjningen inte att mäta. Analysera då varje ruta.
            return False
        skillnad = start - tid
        if self.minsta is None or tid < self.sista_tid or self.hoppade > 15:
            # Ny ström efter kamerabyte, eller en fördröjning som inte går över.
            self.minsta = skillnad
            self.hoppade = 0
        self.minsta = min(self.minsta, skillnad)
        self.sista_tid = tid
        return skillnad - self.minsta > MAX_EFTER_S

    def recv(self, frame):
        start = monotonic()
        with self.lock:
            if self.senaste_ut is not None and self.efter(frame, start):
                # Om analysen inte hinner med visas den senast bearbetade bilden en gång till.
                self.hoppade += 1
                ut = self.senaste_ut
            else:
                self.hoppade = 0
                bild = frame.to_ndarray(format="bgr24")
                ut = self.guida(bild, start) if self.mode == "person" else self.analysera(bild, start)
        ruta = av.VideoFrame.from_ndarray(ut, format="bgr24")
        ruta.pts = frame.pts
        if frame.time_base is not None:
            ruta.time_base = frame.time_base
        return ruta

    def guida(self, bild, start):
        # Lägg till person: originalbilden med en oval. Bilden tas av sig själv när ansiktet
        # har legat rätt i 6 rutor i rad.
        with self.lock:
            next_view = next_angle(self.prover)
            text, ansikte = granska(self.motor, bild)
            tagen = False
            if next_view is None:
                text, self.stabil = "Alla vinklar klara. Spara personen.", 0
            elif ansikte is None:
                self.stabil = 0
            else:
                try:
                    nu = riktning(ansikte)
                    correct = vinkel(nu, self.prover) == next_view and (self.prover or abs(nu[0]) <= 0.22)
                except ValueError:
                    correct = False
                self.stabil = self.stabil + 1 if correct else 0
                text = "Håll stilla" if correct else INSTRUKTION[next_view]
                if self.stabil >= 6:
                    self.stabil = 0
                    try:
                        self.prover = add_sample(self.prover, bildprov(self.motor, bild, from_camera=False))
                        self.nya.append(self.prover[-1])
                        text, tagen = "Bild tagen", True
                    except (ValueError, cv2.error) as problem:
                        text = str(problem)
            if text != self.kandidat:
                self.kandidat, self.kandidat_tid = text, start
            if tagen:
                self.visad_text, self.hold_until = text, start + 1.0
            elif start >= self.hold_until and (self.visad_text is None or start - self.kandidat_tid >= 0.6):
                self.visad_text = text
            # Bara ovalen ritas i bilden. Texten visas under bilden, där den inte skärs bort.
            ut = rita_guide(bild, None, green=self.stabil > 0 or tagen)
            # Foto ska aldrig kunna ta originalbilden.
            self.senaste_bild = None
            self.ms = (monotonic() - start) * 1000
            self.senaste = monotonic()
            self.senaste_ut = ut
            return ut

    def analysera(self, bild, start):
        with self.lock:
            try:
                # Tittar någon ner kan ansiktet tappas en stund. Masken ligger då kvar där det senast fanns.
                extra = [ruta for ruta, tid in self.minne if start - tid < MINNE_S]
                resultat, self.beslut = self.motor.analysera(bild, self.profiler, extra)
                self.minne = uppdatera_minne(self.minne, self.beslut, start, MINNE_S)
                self.fel = ""
            except Exception:
                resultat = np.full_like(bild, 96)
                self.beslut = []
                self.fel = "En bildruta kunde inte analyseras och doldes helt."
            if self.inspelning:
                try:
                    # Sparar den censurerade bildrutan i filmen innan testlägets ramar och namn läggs på.
                    self.spela_in(resultat, start)
                except Exception:
                    self.cancel_recording()
            # Foto tar den maskerade bilden, utan testlägets ramar.
            self.senaste_bild = resultat
            ut = rita_status(resultat, self.beslut) if self.test_mode else resultat
            self.ms = (monotonic() - start) * 1000
            self.senaste = monotonic()
            self.senaste_ut = ut
            return ut
