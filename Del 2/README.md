# PrivCam

PrivCam letar efter ansikten i foton och video. Tanken är att den som är inlagd som godkänd ska få synas, medan övriga ansikten censureras. Idén kom från skolavslutningar där andra barn lätt kommer med i bilden.

[Se presentationsfilmen (11 min 20 s)](Presentation.mp4)

## Prova appen

Öppna [PrivCam](https://privcam.streamlit.app) på datorn eller mobilen. Börja gärna med **Foto** och ladda upp en bild. Utan en registrerad person maskeras alla ansikten som appen hittar. Granska resultatet innan du delar det, eftersom ett missat ansikte kan synas.

Under **Lägg till person** räcker en bild framifrån. Du kan lägga till en bild från varje sida eller fylla på samma profil senare, till exempel med och utan glasögon. I **Foto** och **Video** kan du använda kameran eller ladda upp en fil. Tillåt kameran när webbläsaren frågar och vänta en stund på livebilden.

Under **⋮ Fler val** kan du ändra maskens storlek, form och typ. Appen börjar med oval oskärpa. I testläget kan du visa ramar och likhetspoäng. Gränsen för igenkänning börjar på 0,50. Höjer du den krävs större likhet för att ett ansikte ska få synas.

[Bildexempel med en godkänd och en okänd person](data/exempel_maskering.png) · [Skärmdump från appen i mobilbredd](data/privcam_mobilvy.png)

## Kod och resultat

I `privcam.ipynb` finns koden till försöken och de sparade resultaten. I `Utvärdering.md` beskriver jag vad jag testade, vad jag ändrade och varför.

## Kör lokalt på Windows

[Ladda ner projektet som ZIP](https://github.com/tkg-ai/Kunskapskontroll-AI/archive/refs/heads/main.zip) och packa upp hela mappen. Öppna PowerShell i `Del 2\streamlit`. Med Python 3.13 installerat kör du följande första gången för att skapa miljön och hämta bibliotek och modeller.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\..\requirements.txt
.\.venv\Scripts\python.exe hamta_modeller.py
```

Om du redan har en aktiv Python 3.13-miljö kan du använda `python -m venv .venv` på första raden. Starta sedan appen med kommandot nedan. Nästa gång räcker det att köra det från samma mapp.

```powershell
.\.venv\Scripts\python.exe -m streamlit run privcam.py -- --lokalt
```

Öppna adressen som visas i terminalen, vanligtvis `http://localhost:8501`. Avsluta med `Ctrl+C`.
