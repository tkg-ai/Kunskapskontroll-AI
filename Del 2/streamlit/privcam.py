"""PrivCam för datorn och Streamlit Community Cloud."""
import hashlib
from html import escape
import json
import sys
from io import BytesIO
from time import monotonic
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_webrtc import webrtc_streamer

# Efter en uppdatering i molnet kan en gammal modul ligga kvar i minnet. Läs in modulerna igen om importen misslyckas.
for _attempt in range(2):
    try:
        from hamta_modeller import MODELLER, fetch_model
        from privcam_core import (FORMER, MASKTYPER, MAX_STORLEK, MIN_STORLEK, MODELLMAPP, PrivCam,
                                  bearbeta_video, rita_status)
        from privcam_live import LiveKamera
        from privcam_person import (prepare_registration, person_ladda_upp, person_meny, registration_options,
                                    spara_person, visa_person_ruta, visa_ny_person, visa_vinklar)
        break
    except ImportError:
        if _attempt:
            raise
        for _namn in ("privcam_person", "privcam_live", "privcam_core", "hamta_modeller"):
            sys.modules.pop(_namn, None)

MODES = {"Foto": ":material/photo_camera: Foto", "Video": ":material/videocam: Video",
         "Lägg till person": ":material/person_add: Lägg till person"}

# Tillåt en kamerastart åt gången. När flera strömmar öppnades kunde bilden utebli
# och kameralampan fortsätta lysa efter att jag stängt av kameran.
# Nekas kameran eller används den av något annat, väntar appen på ett nytt tryck i stället för att
# försöka om och om igen. Stängs kameran av medan den startar, släpps den direkt.
KAMERAVAKT = """
if (!window.privcamKameror) {
  window.privcamKameror = [];
  document.addEventListener('click', e => {
    const knapp = e.target.closest && e.target.closest('.st-key-kameraknapp, .st-key-bytknapp');
    if (!knapp) return;
    const closing = knapp.matches('.st-key-bytknapp') || knapp.innerText.includes('videocam_off');
    window.privcamKameror.forEach(retry => retry(closing));
  }, true);
  setInterval(() => {
    document.querySelectorAll('iframe[title*="streamlit_webrtc"]').forEach(ram => {
      const md = ram.contentWindow && ram.contentWindow.navigator.mediaDevices;
      if (!md || md.privcamKamera) return;
      md.privcamKamera = true;
      const openCamera = md.getUserMedia.bind(md);
      let busy = false, stream = null, retries = 0, pending = [];
      window.privcamKameror.push(closing => {
        retries = 0;
        if (closing) pending.forEach(request => { request.cancelled = true; });
        if (!stream || stream.getTracks().every(track => track.readyState === 'ended')) busy = false;
      });
      md.getUserMedia = villkor => {
        if (busy) return new Promise(() => {});
        busy = true;
        const request = {cancelled: false};
        pending.push(request);
        return openCamera(villkor).then(ny => {
          pending = pending.filter(b => b !== request);
          if (request.cancelled) {
            // Kameran stängdes av medan den startade. Släpp den direkt och låt starten vänta.
            ny.getTracks().forEach(track => track.stop());
            if (!stream || stream.getTracks().every(track => track.readyState === 'ended')) busy = false;
            return new Promise(() => {});
          }
          stream = ny;
          retries = 0;
          ny.getTracks().forEach(track => {
            const stoppa = track.stop.bind(track);
            track.stop = () => { busy = false; stoppa(); };
            track.addEventListener('ended', () => { busy = false; });
          });
          return ny;
        }, fel => {
          pending = pending.filter(b => b !== request);
          // Ett sparat kamera-id som inte längre passar provar komponenten själv en gång till utan id.
          if (fel && fel.name === 'OverconstrainedError' && retries++ < 1) { busy = false; throw fel; }
          return new Promise(() => {});
        });
      };
    });
  }, 300);
}
"""


def read_image(content):
    try:
        with Image.open(BytesIO(content)) as foto:
            bild = np.array(ImageOps.exif_transpose(foto).convert("RGB"))
    except (UnidentifiedImageError, OSError):
        raise ValueError("Bilden kunde inte läsas.") from None
    return cv2.cvtColor(bild, cv2.COLOR_RGB2BGR)


def spara_png(bild):
    ok, png = cv2.imencode(".png", bild)
    if not ok:
        raise ValueError("Resultatet kunde inte sparas.")
    return png.tobytes()


def bearbeta_foto(motor, content, profiler):
    bild, beslut = motor.analysera(read_image(content), profiler)
    return bild, spara_png(bild), beslut


def visa_beslut(beslut):
    st.dataframe([
        {"Person": b["namn"] or "Okänd / osäker",
         "Beslut": "Visas" if b["namn"] else "Maskeras",
         "Likhet": b["likhet"], "Detektion": b["detektion"]}
        for b in beslut
    ], hide_index=True)


@st.fragment(run_every=1)
def live_status(live, kamera, enabled, mode):
    # Uppdateras varje sekund: kamerans läge, inspelningen och mätpunkterna.
    if st.session_state.get("byter_kamera") and monotonic() - st.session_state.byter_kamera > 1.5:
        # Andra steget i kamerabytet: slå på den nya kameran.
        st.session_state.byter_kamera = None
        st.session_state.video_camera_on = True
        st.rerun(scope="app")
    inspelning, film, beslut, fel, ms, senaste = live.status()
    aktiv = enabled and kamera.state.playing and monotonic() - senaste < 3
    vald = "framkameran" if st.session_state.videokamera_riktning == "user" else "bakkameran"
    if mode == "Lägg till person":
        # Bilder som kameran tagit av sig själv flyttas hit, så att vinklarna visas.
        st.session_state.personprover += live.take_samples()
        # Instruktionen står här under bilden. I bilden kunde den skäras bort när bilden fyller rutan.
        text = live.guidetext()
        st.markdown(f'<div class="guidetext">{escape(text) if text else "&nbsp;"}</div>', unsafe_allow_html=True)
        visa_vinklar()
    # När kameran går syns det i bilden, och när den är av syns den grå rutan. Text behövs bara
    # medan kameran startar eller byts.
    if aktiv:
        pass
    elif st.session_state.get("byter_kamera"):
        st.caption(f":material/cameraswitch: Byter till {vald}.")
    elif enabled:
        st.caption(":material/hourglass_top: Startar kameran … Första gången kan du behöva välja Tillåt. Vänta sedan en stund på bilden. "
                   "Fortfarande ingen bild? Kontrollera kamerabehörigheten och stäng andra appar eller flikar som använder kameran.")
    if inspelning:
        st.caption(":material/fiber_manual_record: Spelar in. Högst 60 sekunder, utan ljud.")
    if film and mode != "Lägg till person" and st.session_state.get("resultat") is None:
        # Inspelningen stoppades av sig själv efter 60 sekunder. Kör om hela sidan så att den visas i resultatrutan.
        st.rerun(scope="app")
    if fel:
        st.warning(fel)
    if aktiv and st.session_state.get("test_mode"):
        st.caption(f"Bildbearbetning: {ms:.0f} ms.")
        visa_beslut(beslut)


def knapprad(live, enabled, mode, motor):
    # Som i en kameraapp: av och på, avtryckaren i mitten, byte av kamera och en meny för resten.
    inspelning = live.status()[0]
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        # Under ett byte mellan fram och bak räknas kameran som på, så att ett tryck stänger av den.
        on_or_switching = bool(enabled or st.session_state.get("byter_kamera"))
        if st.button(":material/videocam_off:" if on_or_switching else ":material/videocam:", key="kameraknapp",
                     help="Stäng av kameran" if on_or_switching else "Slå på kameran"):
            st.session_state.video_camera_on = not on_or_switching
            st.session_state.byter_kamera = None
            st.rerun()
        # Ladda upp intill avtryckaren. Ny nyckel efter varje uppladdning, så att rutan stängs och resultatet syns.
        with st.popover(":material/upload:", help="Ladda upp en bild eller film",
                        key=f"upp_{st.session_state.fil_nr}_{st.session_state.personfoto_nr}"):
            if mode == "Lägg till person":
                person_ladda_upp(motor, read_image)
            else:
                ladda_upp(motor, mode)
        if mode == "Lägg till person":
            # Bilderna tas av sig själv. Namnet frågas efter när man sparar.
            if st.button("Spara personen", icon=":material/person_add:", type="primary", key="spara_personen"):
                st.session_state.spara_ruta = True
        elif mode == "Foto":
            if st.button("Ta bild", icon=":material/photo_camera:", type="primary", disabled=not enabled, key="ta_bild"):
                # Fotot tas ur den levande bilden, som redan är maskerad.
                try:
                    bild, ansikten = live.foto()
                except ValueError as problem:
                    st.toast(str(problem))
                else:
                    png = spara_png(bild)
                    st.session_state.resultat = ("foto", hashlib.sha256(png).hexdigest(), bild, png, ansikten)
                    st.rerun()
        elif st.button("Stoppa" if inspelning else "Spela in", type="primary", key="inspelning",
                       icon=":material/stop:" if inspelning else ":material/fiber_manual_record:",
                       disabled=not inspelning and not enabled):
            if inspelning:
                live.stoppa()
            else:
                live.starta()
            st.rerun()
        if st.button(":material/cameraswitch:", key="bytknapp", help="Byt mellan fram- och bakkamera"):
            # Kameran och en pågående inspelning fortsätter med den andra kameran. Den gamla stängs först
            # och den nya slås på strax efter, så att mobilen inte behöver ha två kameror öppna samtidigt.
            st.session_state.videokamera_riktning = "environment" if st.session_state.videokamera_riktning == "user" else "user"
            if enabled:
                st.session_state.byter_kamera = monotonic()
                st.session_state.video_camera_on = False
            st.rerun()
        with st.popover(":material/more_vert:", help="Fler val"):
            if mode == "Lägg till person":
                person_meny()
            else:
                st.markdown(":material/blur_on: **Maskering**")
                maskering_val()
                st.markdown(":material/science: **Testläge**")
                test_mode()


def ladda_upp(motor, mode):
    # I mobilen öppnar filväljaren bildbiblioteket. Resultatet visas i en egen ruta.
    if mode == "Foto":
        fil = st.file_uploader("Välj bild (JPG eller PNG)", type=["jpg", "jpeg", "png"], key=f"fil_{st.session_state.fil_nr}")
    else:
        fil = st.file_uploader("Välj video (MP4, MOV, AVI eller WEBM)", type=["mp4", "mov", "avi", "webm"],
                               key=f"fil_{st.session_state.fil_nr}",
                               help="Välj en film som redan finns i mobilen. Vill du filma nu, använd Spela in.")
    if fil is None:
        return
    # Ny nyckel: uppladdningen töms, så att samma fil inte bearbetas igen.
    st.session_state.fil_nr += 1
    content = fil.getvalue()
    try:
        if mode == "Foto":
            bild, png, beslut = bearbeta_foto(motor, content, st.session_state.profiler)
            st.session_state.resultat = ("foto", hashlib.sha256(content).hexdigest(), bild, png, beslut)
        else:
            rad = st.empty()
            with st.spinner("Bearbetar videon..."):
                video, antal, utan, namn, unknown_faces = bearbeta_video(content, motor, st.session_state.profiler,
                                                    lambda steg, n: rad.caption(f"{steg}: {n} bildrutor"))
            st.session_state.resultat = ("video", hashlib.sha256(content).hexdigest(), video, antal, utan, namn, unknown_faces)
    except ValueError as problem:
        # Visa felet efter nästa körning. Annars står uppladdningsrutan kvar med den gamla nyckeln,
        # och nästa fil som väljs där försvinner.
        st.session_state.uppladdningsfel = str(problem)
    st.rerun()


def maskering_val():
    # Maskens storlek, form och typ. Gäller levande kamera, foto och film.
    st.slider("Storlek", int(MIN_STORLEK * 100), int(MAX_STORLEK * 100), step=5, format="%d %%", key="mask_storlek",
              help="100 % är maskens vanliga storlek. Kontrollera att hela ansiktet täcks om du väljer en mindre mask.")
    st.segmented_control("Form", FORMER, key="mask_form", required=True, width="stretch")
    st.segmented_control("Typ", MASKTYPER, key="mask_typ", required=True, width="stretch")


def maskering():
    return {"storlek": st.session_state.mask_storlek / 100, "typ": st.session_state.mask_typ,
            "form": st.session_state.mask_form}


def test_mode():
    st.toggle("Visa ramar och poäng", key="test_mode")
    if st.session_state.test_mode:
        st.caption("Grön ram: igenkänd. Röd ram: anonymiserad.")
    # Gränsen kan bara göras strängare. En lägre gräns skulle släppa igenom fler okända ansikten.
    st.slider("Gräns för igenkänning", 0.50, 0.70, step=0.05, key="likhet",
              help="Högre gräns: färre ansikten räknas som godkända.")


@st.cache_resource
def prepare_models():
    # Bara modellfiler delas i cachen. Inga användarbilder eller personprofiler.
    for modell in MODELLER:
        fetch_model(modell, MODELLMAPP)
    return True


def resultattext(namn, unknown_faces, film=False):
    # Kort sammanfattning för foto och film: vilka godkända som syns och om okända ansikten maskerades.
    if not namn and not unknown_faces:
        return "Inga ansikten hittades."
    text = f"Godkända: {', '.join(namn)}." if namn else "Inga godkända ansikten hittades."
    if unknown_faces and film:
        text += " Okända ansikten maskerades."
    elif unknown_faces:
        text += " 1 okänt ansikte maskerades." if unknown_faces == 1 else f" {unknown_faces} okända ansikten maskerades."
    return text


def visa_fotoresultat():
    _, _, bild, png, beslut = st.session_state.resultat
    visning = rita_status(bild, beslut) if st.session_state.test_mode else bild
    st.image(cv2.cvtColor(visning, cv2.COLOR_BGR2RGB))
    st.write(resultattext(sorted({b["namn"] for b in beslut if b["namn"]}), sum(b["namn"] is None for b in beslut)))
    if st.session_state.test_mode:
        visa_beslut(beslut)
    st.download_button("Spara bilden", png, "privcam.png", "image/png", type="primary", icon=":material/download:",
                       on_click="ignore", width="stretch")


def kasta():
    st.session_state.resultat = None


# Resultatet visas i en ruta ovanpå kameran, så att inget behöver skrollas fram.
@st.dialog("Resultat", on_dismiss=kasta)
def visa_resultat():
    if st.session_state.resultat[0] == "foto":
        visa_fotoresultat()
    else:
        _, _, video, _, _, namn, unknown_faces = st.session_state.resultat
        st.video(video)
        st.write(resultattext(namn, unknown_faces, film=True))
        st.download_button("Spara videon", video, "privcam.mp4", "video/mp4", type="primary",
                           icon=":material/download:", on_click="ignore", width="stretch")
    if st.button("Kasta", icon=":material/delete:", width="stretch"):
        kasta()
        st.rerun()


def visa_foto(motor):
    # Utan levande kamera: Streamlits kamerawidget. Förhandsvisningen är då originalet.
    if st.session_state.photo_camera_on:
        foto = st.camera_input("Ta ett foto", key=f"foto_{st.session_state.foto_nr}")
        if foto is not None:
            content = foto.getvalue()
            bild, png, beslut = bearbeta_foto(motor, content, st.session_state.profiler)
            st.session_state.resultat = ("foto", hashlib.sha256(content).hexdigest(), bild, png, beslut)
            # Kameran stängs medan resultatet visas.
            st.session_state.photo_camera_on = False
            st.session_state.foto_nr += 1
            st.rerun()
    elif st.button("Starta kameran", icon=":material/photo_camera:", type="primary", width="stretch"):
        st.session_state.photo_camera_on = True
        st.rerun()


def visa_kamera(live, riktning, spelar, rtc_configuration):
    return webrtc_streamer(
        key="privcam-live-" + riktning,
        video_frame_callback=live.recv,
        on_video_ended=live.stream_ended,
        media_toggle_controls=False,
        desired_playing_state=spelar,
        video_html_attrs={"autoPlay": True, "playsInline": True, "controls": False,
                          # Videon fyller kamerans ram exakt, utan sidans marginal och utan svarta kanter.
                          # I en stående mobil beskärs sidorna i visningen. Foto och film får hela bilden.
                          "style": {"position": "fixed", "inset": 0, "width": "100%", "height": "100%",
                                    "objectFit": "cover", "background": "#000", "display": "block" if spelar else "none"}},
        translations={"start": "Slå på kameran", "stop": "Slå av kameran",
                      "select_device": "Välj kamera", "select_camera": "Välj kamera",
                      "device_access_denied": "Tillåt kameran för PrivCam i webbläsaren. På mobilen kan du också behöva ge webbläsaren tillgång till kameran i telefonens inställningar.",
                      "device_not_available": "Ingen tillgänglig kamera hittades."},
        # Bearbeta bilden innan den visas. Originalrutor ska inte skickas förbi censuren.
        async_processing=False,
        # En mindre bild räcker för maskeringen och gör att molnservern hinner med.
        # Med ideal kan en dator med bara en kamera använda den som finns.
        media_stream_constraints={"video": {"facingMode": {"ideal": riktning}, "width": {"ideal": 320, "max": 480},
                                            "height": {"ideal": 240, "max": 360},
                                            "frameRate": {"ideal": 10, "max": 12}}, "audio": False},
        rtc_configuration=rtc_configuration if rtc_configuration is not None else {"iceServers": []},
    )


def visa_levande_kamera(rtc_configuration, mode, motor):
    if "live" not in st.session_state:
        st.session_state.live = LiveKamera(MODELLMAPP)
    live = st.session_state.live
    # I Lägg till person visar kameran originalbilden med en guide. Annars anonymiseras ansiktena.
    person = mode == "Lägg till person"
    if person:
        st.session_state.personprover += live.take_samples()
    elif st.session_state.resultat is None and (inspelad := live.take_recording()):
        # En färdig inspelning visas i samma resultatruta som foton och uppladdade filmer.
        film, antal, utan, namn, unknown_faces = inspelad
        st.session_state.resultat = ("video", hashlib.sha256(film).hexdigest(), film, antal, utan, namn, unknown_faces)
    live.configure(st.session_state.profiler, st.session_state.test_mode, mode="person" if person else "mask",
                       prover=st.session_state.personprover, maskering=maskering(), likhet=st.session_state.likhet)
    enabled = st.session_state.video_camera_on
    vald = st.session_state.videokamera_riktning
    byter = st.session_state.get("byter_kamera")
    if not enabled and not byter:
        live.kamera_stoppad()
    # Allt före kamerorna ritas varje gång, så att de står kvar på samma plats och inte skapas om.
    # Skriptet glömmer sparade kamera-id när sidan laddas, så att fram eller bak avgör.
    st.html("<script>Object.keys(localStorage).filter(k => k.startsWith('streamlit-webrtc:device-ids'))"
            ".forEach(k => localStorage.removeItem(k));" + KAMERAVAKT + "</script>", unsafe_allow_javascript=True)
    # Båda kamerorna finns kvar i sidan, så att ett byte inte laddar om något. Bara den valda visas.
    hidden_selectors = [f".st-key-kamera_{r}" for r in ("user", "environment") if r != vald or not (enabled or byter)]
    if enabled or byter:
        hidden_selectors.append(".viewfinder")
    st.markdown("<style>" + " ".join(f"{g} {{display: none;}}" for g in hidden_selectors) + "</style>", unsafe_allow_html=True)
    st.markdown('<div class="viewfinder"></div>', unsafe_allow_html=True)
    kameror = {}
    try:
        for riktning in ("user", "environment"):
            with st.container(key=f"kamera_{riktning}"):
                kameror[riktning] = visa_kamera(live, riktning, enabled and riktning == vald, rtc_configuration)
    except Exception:
        # Utan kamera fungerar ändå uppladdade bilder och filmklipp.
        st.error("Kameran kunde inte startas. Ladda upp en bild eller film i stället.")
        return False
    knapprad(live, enabled, mode, motor)
    live_status(live, kameror[vald], enabled, mode)
    return True


def main(realtid=True, fetch_missing_models=False, rtc_configuration=None):
    st.set_page_config(page_title="PrivCam", layout="centered")
    st.markdown("""<style>
    .block-container {padding-top: 1rem; padding-bottom: 1rem;}
    /* Streamlits rubrikrad täckte halva rubriken i mobilen. Appen behöver den inte. */
    [data-testid="stHeader"] {display: none;}
    /* Kamerabilden tar större delen av skärmen, som i en kameraapp. Grå ruta när kameran är av. */
    .viewfinder {height: 55dvh; background: #eceef1; border-radius: 0.75rem;}
    .guidetext {text-align: center; font-weight: 600; font-size: 1.1rem; min-height: 1.7rem;}
    iframe[title*="streamlit_webrtc"] {height: 55dvh !important; background: #000; border-radius: 0.75rem;}
    /* Lägesvalet ligger kvar längst ner. Sticky måste sitta på ramen runt behållaren. */
    div:has(> .st-key-lagen) {position: sticky; bottom: 0; z-index: 10;}
    /* Luft under lägesvalet, så att Streamlits logga i hörnet inte täcker knapparna. */
    .st-key-lagen {background: white; padding: 0.5rem 0 3rem;}
    /* Streamlits uppladdning skriver på engelska. Byt till svenska. Formaten står i rubriken. */
    [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {display: none;}
    [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"]::after {content: "Välj fil";}
    [data-testid="stFileUploaderDropzoneInstructions"] span {display: none;}
    [data-testid="stFileUploaderDropzoneInstructions"] > div::after {content: "Högst 100 MB"; font-size: 0.875rem;}
    </style>""", unsafe_allow_html=True)
    st.subheader("PrivCam")

    # Valen i menyn ritas inte i Lägg till person, och då skulle Streamlit radera dem. Spara dem i varje körning.
    st.session_state.test_mode = st.session_state.get("test_mode", False)
    st.session_state.mask_storlek = st.session_state.get("mask_storlek", 85)
    st.session_state.mask_form = st.session_state.get("mask_form", "Oval")
    st.session_state.mask_typ = st.session_state.get("mask_typ", "Oskärpa")
    st.session_state.likhet = st.session_state.get("likhet", 0.50)
    for namn, standard in (("profiler", {}), ("profilunderlag", {}), ("resultat", None),
                           ("photo_camera_on", False), ("foto_nr", 0), ("fil_nr", 0), ("video_camera_on", False),
                           ("videokamera_riktning", "user")):
        if namn not in st.session_state:
            st.session_state[namn] = standard

    try:
        if fetch_missing_models:
            with st.spinner("Förbereder ansiktsmodellerna..."):
                prepare_models()
        # En modell för foto, test och videofil. Levande video har en egen i sin tråd.
        if "motor" not in st.session_state:
            st.session_state.motor = PrivCam(MODELLMAPP)
        motor = st.session_state.motor
        motor.maskering = maskering()
        motor.likhet = st.session_state.likhet
    except (cv2.error, OSError, ValueError):
        st.error("Modellfiler saknas eller kunde inte laddas. Följ README för YuNet och SFace.")
        st.stop()

    prepare_registration()

    def switch_mode():
        # Den levande kameran fortsätter i alla lägen. Andra kameror stängs och resultatet rensas.
        st.session_state.photo_camera_on = False
        st.session_state.registration_camera_on = False
        st.session_state.test_camera_on = False
        st.session_state.resultat = None
        if "live" in st.session_state:
            # En inspelning avslutas när man lämnar Video.
            st.session_state.live.stoppa()

    # Lägesvalet ritas längst ner, men läget behövs redan här.
    mode = st.session_state.get("mode") or "Foto"
    try:
        # Samma kamera överst i alla lägen, så att den fortsätter när man byter.
        kamera = realtid and visa_levande_kamera(rtc_configuration, mode, motor)
        if fel := st.session_state.pop("uppladdningsfel", ""):
            st.warning(fel)
        if mode == "Lägg till person":
            if fel := st.session_state.pop("personfel", ""):
                st.warning(fel)
            if not kamera:
                visa_ny_person(motor, read_image)
            if kamera:
                # Med levande kamera ligger test och hantering i menyn ⋮, så att inget behöver skrollas.
                visa_person_ruta(motor, read_image)
            else:
                registration_options(motor, read_image)
            if st.session_state.get("spara_ruta"):
                spara_person()
        elif not kamera:
            # Utan levande kamera finns gott om plats, så valen visas direkt.
            antal = len(st.session_state.profiler)
            st.caption(f":material/info: Godkända personer: {antal}. Granska att alla okända ansikten har censurerats." if antal
                       else ":material/info: Inga godkända personer. Alla ansikten som hittas censureras.")
            if mode == "Foto":
                visa_foto(motor)
            with st.expander("Ladda upp", icon=":material/upload:", expanded=mode == "Video"):
                ladda_upp(motor, mode)
            with st.expander("Maskering", icon=":material/blur_on:"):
                maskering_val()
            with st.expander("Testläge", icon=":material/science:"):
                test_mode()
        if st.session_state.resultat is not None and mode != "Lägg till person":
            visa_resultat()
    except Exception as fel:
        st.session_state.resultat = None
        st.error(f"Kunde inte slutföra: {fel}")

    with st.container(key="lagen"):
        st.segmented_control("Läge", list(MODES), format_func=MODES.get, required=True, default="Foto",
                             key="mode", on_change=switch_mode, label_visibility="collapsed", width="stretch")


def kontrollera_servrar(servrar):
    # Bara stun- och turn-adresser, och minst ett TURN-relä med användarnamn och lösenord.
    if not isinstance(servrar, list) or not servrar:
        raise ValueError()
    has_relay = False
    for server in servrar:
        urls = server.get("urls", [])
        urls = [urls] if isinstance(urls, str) else urls
        if not isinstance(urls, list) or not urls or any(not isinstance(u, str) or not u.startswith(("stun:", "stuns:", "turn:", "turns:")) for u in urls):
            raise ValueError()
        if any(u.startswith(("turn:", "turns:")) for u in urls):
            if not server.get("username") or not server.get("credential"):
                raise ValueError()
            has_relay = True
    if not has_relay:
        raise ValueError()
    return {"iceServers": servrar}


def fetch_ice_servers(key_id, api_token):
    if not key_id or not api_token:
        raise ValueError("Videotjänstens inställningar saknas.")
    url = "https://rtc.live.cloudflare.com/v1/turn/keys/" + quote(key_id, safe="") + "/credentials/generate-ice-servers"
    request = Request(url, data=json.dumps({"ttl": 7200}).encode(),
                      headers={"Authorization": "Bearer " + api_token, "Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=10) as svar:
            return kontrollera_servrar(json.load(svar)["iceServers"])
    except (OSError, URLError, ValueError, KeyError, AttributeError, TypeError):
        # Visa inte svar eller nycklar i felmeddelandet.
        raise ValueError("Videoförbindelsen kunde inte förberedas. Försök igen senare.") from None


def fast_turn(turn):
    # En fast TURN-adress från en gratistjänst, till exempel ExpressTURN eller Metered.
    urls = turn["urls"]
    server = {"urls": [urls] if isinstance(urls, str) else list(urls),
              "username": turn["username"], "credential": turn["credential"]}
    try:
        return kontrollera_servrar([server])
    except (ValueError, AttributeError, TypeError):
        raise ValueError("TURN-adressen i secrets har fel form.") from None


def starta():
    if "--lokalt" in sys.argv[1:]:
        main()
        return

    try:
        if "cloudflare_turn" in st.secrets:
            secrets = st.secrets["cloudflare_turn"]
            # Varje webbsession får egna tillfälliga uppgifter. Förnya i god tid.
            if monotonic() >= st.session_state.get("turn_giltig_till", 0):
                st.session_state.turn_config = fetch_ice_servers(secrets["key_id"], secrets["api_token"])
                st.session_state.turn_giltig_till = monotonic() + 3300
        else:
            st.session_state.turn_config = fast_turn(st.secrets["turn"])
    except (StreamlitSecretNotFoundError, KeyError, ValueError):
        # Utan videotjänst fungerar foto, personer och filmklipp ändå. Levande video kräver TURN.
        main(realtid=False, fetch_missing_models=True)
        return
    main(realtid=True, fetch_missing_models=True, rtc_configuration=st.session_state.turn_config)


if __name__ == "__main__":
    starta()
