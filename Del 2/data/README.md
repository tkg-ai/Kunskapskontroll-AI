# Data och resultat

- De första bildtesterna använder astronauten, personen vid kameran och kaffekoppen från scikit-image. Bilderna läses in med Python i notebooken.
- I igenkänningsförsöken används Labeled Faces in the Wild (LFW). För att köra om träningen behövs lokala bilder i `data/lfw/<person>/`, eller miljövariabeln `PRIVCAM_LFW` som pekar på motsvarande mapp. Notebookens sparade resultat går att läsa direkt på GitHub. För att köra om alla försök behövs även biblioteken i `requirements-notebook.txt` och de två modellfiler som `streamlit/hamta_modeller.py` hämtar.
- I mappen `resultat` finns jämförelsen av referensbilder och tidsmätningen för maskeringen. Egna kamerabilder och privata personmappar ligger lokalt.
