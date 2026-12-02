"""Insamling och jämförelse. Bildkvalitet är inte samma sak som träffsäkerhet."""
import csv
import hashlib
from datetime import datetime, timezone
from io import StringIO

import cv2
import numpy as np
import streamlit as st

from PIL import Image, ImageDraw

from privcam_core import LIKHET, STATUSFONT

# Guiden säger ”ena sidan” och ”andra sidan” eftersom framkameran visar en spegelvänd bild.
VINKLAR = ("Framifrån", "Ena sidan", "Andra sidan")
# Korta texter, så att de ryms i den lilla kamerabilden.
INSTRUKTION = {"Framifrån": "Titta rakt in i kameran", "Ena sidan": "Vrid huvudet åt sidan (profil)",
               "Andra sidan": "Vrid åt andra hållet"}
# Bilderna i en registrering får skilja sig lite mer än vid igenkänningen, så att sidorna går igenom.
REGISTRERING_LIKHET = 0.40


def profil(prover):
    medel = np.mean([p["vektor"] for p in prover], axis=0)
    return medel / np.linalg.norm(medel)


def riktning(ansikte):
    # Jämför näsans läge med ögonen. Det ger en ungefärlig riktning, inga exakta grader.
    eyes = ansikte[4:8].reshape(2, 2)
    eyes = eyes[np.argsort(eyes[:, 0])]
    axel = eyes[1] - eyes[0]
    distance = np.linalg.norm(axel)
    if distance < 10:
        raise ValueError("Ögonen är för små eller otydliga i bilden.")
    axel = axel / distance
    vertical = np.array([-axel[1], axel[0]])
    nose = ansikte[8:10] - eyes.mean(axis=0)
    return np.array([nose @ axel / distance, nose @ vertical / distance])


def sidled(nu, referens):
    # 1 eller -1 när huvudet är vridet åt en sida jämfört med bilden framifrån, annars 0.
    # Gränsen 0,14 är ett startvärde som behöver provas med riktig kamera.
    skillnad = nu[0] - referens[0]
    return 0 if abs(skillnad) < 0.14 else (1 if skillnad > 0 else -1)


def vinkel(nu, prover):
    if not prover:
        return VINKLAR[0]
    sida = sidled(nu, prover[0]["riktning"])
    if sida == 0:
        return VINKLAR[0]
    first = next((p["sida"] for p in prover if p.get("sida")), None)
    return VINKLAR[1] if first in (None, sida) else VINKLAR[2]


def next_angle(prover):
    return next((v for v in VINKLAR if v not in {p["vinkel"] for p in prover}), None)


def guide(form):
    # Ovalen där ansiktet ska vara: i mitten, lite ovanför bildens mitt.
    height, bredd = form[:2]
    sida = min(height, bredd)
    return (bredd // 2, int(height * 0.46)), (int(sida * 0.30), int(sida * 0.38))


def rita_guide(bild, text, green):
    ut = bild.copy()
    centrum, axlar = guide(ut.shape)
    color = (60, 200, 60) if green else (255, 255, 255)
    # Streckad oval: korta bågar med mellanrum.
    for start in range(0, 360, 20):
        cv2.ellipse(ut, centrum, axlar, 0, start, start + 10, color, 2, cv2.LINE_AA)
    if text:
        visning = Image.fromarray(cv2.cvtColor(ut, cv2.COLOR_BGR2RGB))
        penna = ImageDraw.Draw(visning)
        # Mobilen kan beskära bildens sidor. Håll texten i mittersta halvan.
        rader = radbryt(penna, text, int(ut.shape[1] * 0.55))
        height = penna.textbbox((0, 0), "Åg", font=STATUSFONT)[3] + 6
        y = ut.shape[0] - 12 - height * len(rader)
        for rad in rader:
            bredd = penna.textlength(rad, font=STATUSFONT)
            x = max(0, (ut.shape[1] - bredd) / 2)
            penna.rectangle((x - 6, y - 2, x + bredd + 6, y + height), fill=(0, 0, 0))
            penna.text((x, y), rad, fill=(255, 255, 255), font=STATUSFONT)
            y += height
        ut = cv2.cvtColor(np.asarray(visning), cv2.COLOR_RGB2BGR)
    return ut


def radbryt(penna, text, bredd):
    # Långa texter delas på flera rader så att de ryms i bilden.
    rader, rad = [], ""
    for ord in text.split():
        candidate_line = f"{rad} {ord}".strip()
        if rad and penna.textlength(candidate_line, font=STATUSFONT) > bredd:
            rader.append(rad)
            rad = ord
        else:
            rad = candidate_line
    return rader + [rad]


def granska(motor, bild):
    # Ger en instruktion, eller en tom text och ansiktet när det ligger rätt i ovalen.
    ansikten = motor.hitta(bild)
    if len(ansikten) == 0:
        return "Placera ansiktet i ovalen", None
    if len(ansikten) > 1:
        return "Bara en person i bilden", None
    ansikte = ansikten[0]
    x, y, w, h = ansikte[:4]
    (cx, cy), (ax, ay) = guide(bild.shape)
    if ((x + w / 2 - cx) / ax) ** 2 + ((y + h / 2 - cy) / ay) ** 2 > 0.25:
        return "Flytta ansiktet mot mitten av ovalen", None
    if w < max(60, ax * 0.6):
        return "Kom närmare", None
    if w > ax * 2.2:
        return "Backa lite", None
    return "", ansikte


def bildprov(motor, bild, compute_vector=True, from_camera=True):
    ansikten = motor.hitta(bild)
    if len(ansikten) != 1:
        raise ValueError("Stå ensam i bilden med ett tydligt synligt ansikte.")
    ansikte = ansikten[0]
    x, y, w, h = ansikte[:4]
    height, bredd = bild.shape[:2]
    utsnitt = motor.recognizer.alignCrop(bild, ansikte)
    gray = cv2.cvtColor(utsnitt, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    ljus = float(gray.mean())
    fel = []
    if from_camera:
        # Gränserna var för hårda i mobilen. Nu räcker det att ansiktet är tydligt och ungefär i mitten.
        if w < max(60, bredd * 0.12) or h < height * 0.18:
            fel.append("Kom närmare kameran.")
        if w > bredd * 0.70 or h > height * 0.90:
            fel.append("Backa lite från kameran.")
        if abs(x + w / 2 - bredd / 2) > bredd * 0.25 or abs(y + h / 2 - height * 0.46) > height * 0.25:
            fel.append("Flytta ansiktet mot mitten av bilden.")
    elif w < 60 or h < 60:
        # En sparad bild kan vara tagen på avstånd. Ansiktet behöver bara vara stort nog att jämföra.
        fel.append("Ansiktet är för litet i bilden. Välj en bild där ansiktet syns större.")
    if x < 0 or y < 0 or x + w > bredd or y + h > height:
        fel.append("Hela ansiktet behöver vara med.")
    if sharpness < 20:
        fel.append("Håll stilla och kontrollera fokus.")
    if not 35 <= ljus <= 225:
        fel.append("Justera ljuset framför ansiktet.")
    return {"vektor": motor.egenskaper(bild, ansikte) if compute_vector else None, "riktning": riktning(ansikte),
            "utsnitt": utsnitt, "skarpa": sharpness, "ljus": ljus, "fel": fel,
            "signatur": hashlib.sha256(bild.tobytes()).hexdigest()}


def add_sample(prover, nytt):
    if nytt["fel"]:
        raise ValueError(" ".join(nytt["fel"]))
    if len(prover) >= 10:
        raise ValueError("Tio bilder räcker för detta försök. Spara eller börja om.")
    if nytt["signatur"] in [p["signatur"] for p in prover]:
        raise ValueError("Den bilden finns redan. Ta en ny bild.")
    if not prover and abs(nytt["riktning"][0]) > 0.22:
        raise ValueError("Börja framifrån och titta rakt mot kameran.")
    if prover and min(float(p["vektor"] @ nytt["vektor"]) for p in prover) < REGISTRERING_LIKHET:
        raise ValueError("Bilden liknar inte tidigare prover tillräckligt. Vrid lite mindre och kontrollera ljuset.")
    nytt = dict(nytt)
    nytt["vinkel"] = vinkel(nytt["riktning"], prover)
    nytt["sida"] = sidled(nytt["riktning"], prover[0]["riktning"]) if prover else 0
    return [*prover, nytt]


def compare(motor, bild, underlag, same_person, tidigare):
    signatur = hashlib.sha256(bild.tobytes()).hexdigest()
    if signatur in {p["signatur"] for p in underlag} | {p["signatur"] for p in tidigare}:
        raise ValueError("Använd en ny testbild som inte redan ingår i registreringen eller testet.")
    ansikten = motor.hitta(bild)
    if len(ansikten) > 1:
        raise ValueError("Jämförelsen behöver en person i taget.")
    en, flera = None, None
    if len(ansikten) == 1:
        vektor = motor.egenskaper(bild, ansikten[0])
        en = float(vektor @ underlag[0]["vektor"])
        flera = float(vektor @ profil(underlag))
    return {"signatur": signatur, "ratt_person": same_person, "hittad": len(ansikten) == 1,
            "en": en, "flera": flera, "antal_prover": len(underlag)}


def sammanfatta(tester):
    resultat = []
    positiva = [t for t in tester if t["ratt_person"]]
    negativa = [t for t in tester if not t["ratt_person"] and t["hittad"]]
    for nyckel, namn in (("en", "1 bild framifrån"), ("flera", "Alla insamlade bilder")):
        correct = sum(t[nyckel] is not None and t[nyckel] >= LIKHET for t in positiva)
        fel = sum(t[nyckel] >= LIKHET for t in negativa)
        resultat.append({"Profil": namn, "Igenkända egna bilder": f"{correct}/{len(positiva)}",
                         "Träffandel (%)": round(100 * correct / len(positiva), 1) if positiva else None,
                         "Felaktigt godkända andra": f"{fel}/{len(negativa)}",
                         "Ingen detektion (alla)": sum(not t["hittad"] for t in tester)})
    return resultat



def sammanfatta_per_villkor(tester):
    # Räkna på samma sätt som i totalen, men dela upp efter vad som testades.
    grupper = {}
    for test in tester:
        villkor = test.get("villkor", "Inte angivet")
        grupper.setdefault(villkor, []).append(test)
    return [{"Testförhållande": villkor, **rad}
            for villkor, grupp in grupper.items() for rad in sammanfatta(grupp)]


def rapport_markdown(tester):
    if not tester:
        return "# PrivCam: kameratest\n\nInga testbilder har sparats.\n"

    def tabell(rader):
        def text(value):
            if value is None:
                return "Ej mätt"
            return str(value).replace("|", " / ").replace("\n", " ")
        rubriker = list(rader[0])
        rader_text = ["| " + " | ".join(rubriker) + " |",
                      "| " + " | ".join("---" for _ in rubriker) + " |"]
        rader_text += ["| " + " | ".join(text(rad[k]) for k in rubriker) + " |" for rad in rader]
        return "\n".join(rader_text)

    positiva = sum(t["ratt_person"] for t in tester)
    negativa = len(tester) - positiva
    saknade_egna = sum(t["ratt_person"] and not t["hittad"] for t in tester)
    saknade_andra = sum(not t["ratt_person"] and not t["hittad"] for t in tester)
    antal = ", ".join(str(n) for n in sorted({t["antal_prover"] for t in tester}))
    # Spara bara testresultaten i rapporten. Namn, bilder och ansiktsvektorer lämnas utanför.
    return f"""# PrivCam: kameratest

Här är resultaten från testerna av en vald profil. Egna observationer och analys fylls i längre ner.

## Underlag

- Sparade testbilder: {len(tester)}.
- Bilder märkta som vald person: {positiva}.
- Bilder märkta som annan person: {negativa}.
- Registrerade referensbilder i underlaget: {antal}.
- Likhetsgräns: {LIKHET:.2f}.
- Ingen detektion: {saknade_egna} bilder av vald person och {saknade_andra} bilder av annan person.

## Samlat resultat

{tabell(sammanfatta(tester))}

## Resultat per testförhållande

{tabell(sammanfatta_per_villkor(tester))}

## Hur resultatet ska läsas

Träffandelen visar hur många bilder av den valda personen som kändes igen. Hittas inget ansikte räknas det som en miss för den personen. Felaktiga godkännanden räknas bland bilder av andra personer där ett ansikte hittades. Står det 0 i nämnaren finns inga sådana testbilder att räkna på. Det betyder inte att modellen är felfri.

Båda profilerna får samma nya testbilder. Testförhållandet väljs av den som testar. Många bilder kan komma från samma person och samma tillfälle, så skriv hur testet gjordes. Ange också om kameran var riktig eller simulerad. Här jämförs en profil i taget. Foto och Video behöver testas separat med flera personer.

## Egna observationer och beslut

- Testdatum, kamera och ljus: Fyll i.
- Verklig eller simulerad kamera: Fyll i.
- Antal verkliga deltagare och fototillfällen: Fyll i.
- Utvecklingstest eller separat sluttest: Fyll i.
- När hjälpte flera referensbilder och när blev det sämre: Fyll i.
- Felaktiga godkännanden och missad detektion som behöver undersökas: Fyll i.
- Nästa beslut och varför: Fyll i.

Spara också CSV-filen så varje testbild går att följa i tabellen. Ändras modell, gräns eller referensbilder efter testet behövs ett nytt sluttest.
"""


NAMN_RIKTNING = {v: v for v in VINKLAR}


def evaluate_recognition(motor, read_image):
    namn = list(st.session_state.profilunderlag)
    if not namn:
        st.info("Registrera en ny person först. Äldre profiler saknar underlag för jämförelsen.")
        return
    person = st.selectbox("Person att testa", namn)
    underlag = st.session_state.profilunderlag[person]
    prover, tester = underlag["prover"], underlag["tester"]
    st.write(f"Jämför 1 bild framifrån med {len(prover)} insamlade bilder, på samma nya testbilder.")
    if len(prover) == 1:
        st.info("Med en enda bild blir varianterna lika. Lägg till en ny person med fler bilder om du vill jämföra.")
    st.caption("Flytta dig, ändra ljus eller vinkel och ta nya bilder. Testa också en annan person. Testbilderna ändrar inte profilen.")
    etikett = st.radio("Vem finns i testbilden?", ["Den valda personen", "En annan person"], horizontal=True)
    villkor = st.selectbox("Testförhållande", ["Inte angivet", "Framifrån", "Vänster i bilden",
                           "Höger i bilden", "Svagare ljus", "Annan bakgrund"])
    st.caption("Välj vad du testar och ändra helst en sak åt gången. Valet sparas som en anteckning och ändrar inte igenkänningen.")
    if fel := st.session_state.pop("testfel", ""):
        st.warning(fel)
    if st.session_state.test_camera_on:
        testfoto = st.camera_input("Ta en testbild", key=f"testfoto_{st.session_state.testfoto_nr}")
        if testfoto is not None:
            try:
                rad = compare(motor, read_image(testfoto.getvalue()), prover, etikett == "Den valda personen", tester)
                # Spara vad som testades vid bilden. Ett nytt val ska inte ändra gamla testresultat.
                rad.update(villkor=villkor, tid=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           riktningar=" | ".join(v for v in VINKLAR if any(p["vinkel"] == v for p in prover)))
                tester.append(rad)
            except (ValueError, cv2.error) as problem:
                st.session_state.testfel = str(problem)
            st.session_state.testfoto_nr += 1
            st.rerun()
    elif st.button("Starta testkameran", icon=":material/photo_camera:"):
        # Bara en kamera i taget.
        st.session_state.test_camera_on = True
        st.session_state.registration_camera_on = False
        st.rerun()
    if tester:
        st.caption(f"Sparade testbilder: {len(tester)}.")
        st.dataframe(sammanfatta(tester), hide_index=True)
        st.caption("Träffandel gäller bara dina testbilder, vid likhetsgräns 0,50. Bilder utan upptäckt ansikte räknas som missar för rätt person. Andra personer utan detektion redovisas separat och räknas inte som korrekt avvisade.")
        rader = [{"Test": i + 1, "Rätt person": t["ratt_person"], "Ansikte hittat": t["hittad"],
                  "Likhet 1 bild": t["en"], "Likhet alla bilder": t["flera"], "Registrerade bilder": t["antal_prover"], "Likhetsgräns": 0.50,
                  "Testförhållande": t.get("villkor", "Inte angivet"), "Tid (UTC)": t.get("tid", ""),
                  "Registrerade riktningar": t.get("riktningar", "Inte angivet")}
                 for i, t in enumerate(tester)]
        with st.expander("Jämför testförhållanden"):
            st.dataframe(sammanfatta_per_villkor(tester), hide_index=True)
            st.caption("Titta också på antal försök och om någon annan godkänns av misstag. Några lyckade bilder räcker inte för att säga att det alltid fungerar.")
        st.dataframe(rader, hide_index=True)
        csvfil = StringIO()
        skrivare = csv.DictWriter(csvfil, fieldnames=list(rader[0]), delimiter=";")
        skrivare.writeheader()
        skrivare.writerows(rader)
        st.download_button("Spara jämförelsen som CSV", csvfil.getvalue().encode("utf-8-sig"), "privcam_jamforelse.csv", "text/csv")
        st.download_button("Spara sammanfattning som Markdown", rapport_markdown(tester).encode("utf-8"),
                           "privcam_kameratest.md", "text/markdown")
        if st.button("Rensa testresultaten"):
            underlag["tester"] = []
            st.rerun()
    st.caption("Testa med nya bilder vid flera tillfällen. Fler vinklar ger ingen bestämd igenkänningsprocent. Här jämförs en vald person i taget.")
    val = st.radio("Profil att använda i Foto och Video", ["Alla bilder", "Bara första bilden"],
                   index=0 if underlag["anvand"] == "Alla bilder" else 1, key=f"profilval_{person}")
    vektor = profil(prover) if val == "Alla bilder" else prover[0]["vektor"]
    if not np.array_equal(st.session_state.profiler[person], vektor):
        st.session_state.profiler[person] = vektor.copy()
        st.session_state.resultat = None
    underlag["anvand"] = val


def ta_emot_bild(motor, bild, from_camera):
    try:
        prov = bildprov(motor, bild, from_camera=from_camera)
        st.session_state.personprover = add_sample(st.session_state.personprover, prov)
    except (ValueError, cv2.error) as problem:
        st.session_state.personfel = str(problem)
    # Ny nyckel så att kameran och uppladdningen är tomma inför nästa bild.
    st.session_state.personfoto_nr += 1
    st.rerun()


def prepare_registration():
    for namn, standard in (("personprover", []), ("profilunderlag", {}), ("registration_camera_on", False),
                           ("personfoto_nr", 0), ("test_camera_on", False), ("testfoto_nr", 0)):
        if namn not in st.session_state:
            st.session_state[namn] = standard


def visa_vinklar():
    prover = st.session_state.personprover
    st.caption("  ".join(f"{'✅' if any(p['vinkel'] == v for p in prover) else '⬜'} {v}" for v in VINKLAR))


def spara_ny(namn, prover):
    if namn.casefold() in [n.casefold() for n in st.session_state.profiler]:
        raise ValueError("Namnet finns redan. Välj personen under Spara som för att lägga till bilder.")
    st.session_state.profiler[namn] = profil(prover)
    st.session_state.profilunderlag[namn] = {"prover": list(prover), "tester": [], "anvand": "Alla bilder"}
    return f"{namn} är sparad."


def add_to_profile(namn, prover):
    # Nya bilder måste likna personen, så att ingen annan sparas på fel profil.
    if min(float(p["vektor"] @ st.session_state.profiler[namn]) for p in prover) < REGISTRERING_LIKHET:
        raise ValueError(f"Bilderna liknar inte {namn} tillräckligt. Inget sparades.")
    underlag = st.session_state.profilunderlag.setdefault(namn, {"prover": [], "tester": [], "anvand": "Alla bilder"})
    underlag["prover"] += prover
    alla = underlag["prover"]
    st.session_state.profiler[namn] = profil(alla) if underlag["anvand"] == "Alla bilder" else alla[0]["vektor"]
    return f"{len(prover)} bilder till för {namn}."


def close_save_dialog():
    st.session_state.spara_ruta = False


# Rutan har ett eget läge i sessionen, så att den står kvar medan man väljer och skriver.
@st.dialog("Spara personen", on_dismiss=close_save_dialog)
def spara_person():
    if "live" in st.session_state:
        # Bilder som kameran nyss tog ska också med.
        st.session_state.personprover += st.session_state.live.take_samples()
    prover = st.session_state.personprover
    if not any(p["vinkel"] == VINKLAR[0] for p in prover):
        st.info("Ta minst en bild framifrån först, eller välj Ladda upp.")
        return
    visa_vinklar()
    val = st.selectbox("Spara som", ["Ny person", *st.session_state.profiler], key="spara_som",
                       help="Välj en sparad person för att lägga till fler referensbilder.")
    namn = st.text_input("Namn", max_chars=40, key="spara_namn").strip() if val == "Ny person" else val
    # Knappen är alltid aktiv. I mobilen registreras namnet först när fältet lämnas, och en avstängd
    # knapp skulle då behöva två tryck.
    if st.button("Spara", type="primary", icon=":material/save:", width="stretch"):
        if not namn:
            st.warning("Skriv ett namn först.")
            return
        try:
            text = spara_ny(namn, prover) if val == "Ny person" else add_to_profile(namn, prover)
        except ValueError as problem:
            st.warning(str(problem))
            return
        st.session_state.personprover = []
        st.session_state.registration_camera_on = False
        st.session_state.resultat = None
        close_save_dialog()
        st.toast(text)
        st.rerun()


def person_ladda_upp(motor, read_image):
    # En godkänd person kan också läggas till från en sparad bild. Samma kontroll avgör om bilden duger.
    fil = st.file_uploader("Välj bild (JPG eller PNG)", type=["jpg", "jpeg", "png"], key=f"personfil_{st.session_state.personfoto_nr}")
    if fil is not None:
        ta_emot_bild(motor, read_image(fil.getvalue()), from_camera=False)


def person_meny():
    # Valen som inte behövs varje gång ligger i menyn ⋮. Test och hantering öppnas som rutor ovanpå sidan.
    # Alltid aktiv: kameran tar bilderna i bakgrunden, och menyn ritas inte om när en bild tas.
    if st.button("Börja om", icon=":material/restart_alt:"):
        if "live" in st.session_state:
            # Glöm också bilder som kameran tagit men som inte hämtats än.
            st.session_state.live.take_samples()
        st.session_state.personprover = []
        st.rerun()
    if st.button("Testa igenkänning", icon=":material/fact_check:"):
        st.session_state.person_ruta = "test"
        st.rerun()
    if st.button("Hantera personer", icon=":material/group:"):
        st.session_state.person_ruta = "hantera"
        st.rerun()


def close_person_dialog():
    st.session_state.person_ruta = None


# Rutorna har ett eget läge i sessionen, så att de står kvar när testkameran tar en bild.
@st.dialog("Testa igenkänning", width="large", on_dismiss=close_person_dialog)
def testa_ruta(motor, read_image):
    evaluate_recognition(motor, read_image)


@st.dialog("Hantera personer", on_dismiss=close_person_dialog)
def hantera_ruta():
    manage_profiles()


def visa_person_ruta(motor, read_image):
    if st.session_state.get("person_ruta") == "test":
        testa_ruta(motor, read_image)
    elif st.session_state.get("person_ruta") == "hantera":
        hantera_ruta()


def registration_options(motor, read_image):
    with st.expander("Testa igenkänning", icon=":material/fact_check:"):
        evaluate_recognition(motor, read_image)
    with st.expander("Hantera sparade personer"):
        manage_profiles()


def visa_ny_person(motor, read_image):
    # Utan levande kamera: Streamlits kamerawidget. Namnet frågas efter när man sparar.
    visa_vinklar()
    prover = st.session_state.personprover
    next_view = next_angle(prover)
    st.caption(f":material/arrow_forward: {INSTRUKTION[next_view]}. Här visas originalbilden." if next_view
               else "Alla vinklar klara. Spara personen.")
    if fel := st.session_state.pop("personfel", ""):
        st.warning(fel)
    if st.session_state.registration_camera_on:
        foto = st.camera_input("Ta en bild", key=f"personfoto_{st.session_state.personfoto_nr}")
        if foto is not None:
            ta_emot_bild(motor, read_image(foto.getvalue()), from_camera=True)
    elif st.button("Starta kameran", icon=":material/photo_camera:", type="primary", width="stretch"):
        st.session_state.registration_camera_on = True
        st.session_state.test_camera_on = False
        st.rerun()
    with st.expander("Ladda upp", icon=":material/upload:"):
        fil = st.file_uploader("Välj bild (JPG eller PNG)", type=["jpg", "jpeg", "png"], key=f"personfil_{st.session_state.personfoto_nr}")
    if fil is not None:
        ta_emot_bild(motor, read_image(fil.getvalue()), from_camera=False)
    with st.container(horizontal=True):
        if st.button("Spara personen", icon=":material/person_add:", type="primary", disabled=not prover):
            st.session_state.spara_ruta = True
        if st.button("Börja om", icon=":material/restart_alt:", disabled=not prover):
            st.session_state.personprover = []
            st.rerun()


def manage_profiles():
    if not st.session_state.profiler:
        st.write("Inga personer har sparats ännu.")
        return
    person = st.selectbox("Välj person", list(st.session_state.profiler))
    namn = st.text_input("Nytt namn", value=person, max_chars=40).strip()
    if st.button("Byt namn"):
        if not namn or any(n.casefold() == namn.casefold() and n != person for n in st.session_state.profiler):
            st.warning("Välj ett ledigt namn.")
        else:
            st.session_state.profiler[namn] = st.session_state.profiler.pop(person)
            st.toast(f"Namnet är ändrat till {namn}.")
            if person in st.session_state.profilunderlag:
                st.session_state.profilunderlag[namn] = st.session_state.profilunderlag.pop(person)
            st.session_state.resultat = None
            st.rerun()
    if st.button("Ta bort vald person"):
        del st.session_state.profiler[person]
        st.toast(f"{person} är borttagen.")
        st.session_state.profilunderlag.pop(person, None)
        st.session_state.resultat = None
        st.rerun()
