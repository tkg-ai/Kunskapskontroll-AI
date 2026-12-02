# PrivCam: val, försök och utvärdering

## Tanken från början

Till slut bestämde jag mig för att köra på den här idén. Det hade redan gått en del tid åt att leta efter den ”perfekta” uppgiften. På skolavslutningar har jag själv varit med om att man ombeds att låta bli att fota eller filma eftersom andra barn kan komma med. Min tanke var att kunna spara en bild på sitt eget barn och låta appen censurera de andra ansiktena som kom med. Därför började jag med en stillbild. Missar jag ett ansikte redan där spelar det ingen roll hur bra igenkänningen är i nästa steg.

Sen var det också en utmaning att begränsa mig. Vad räcker för att kunna testa idén och vad hinner jag få klart? Jag ville hellre få ihop en version som gick att använda, även om vissa delar kunde fungera bättre. Därför fick jag släppa några av funktionerna jag hade tänkt mig.

## Först behövde jag hitta ansiktena

Jag bollade med ChatGPT hur jag kunde börja och vilka modeller som var värda att testa. Efter lite googling blev första försöket att jämföra Haar och YuNet på bilder från scikit-image. Astronauten har ett tydligt ansikte framifrån och personen vid kameran är lite vänd åt sidan. Kaffekoppen fick vara med eftersom rätt svar där är noll ansikten. Sedan ändrade jag ljus, filformat och storlek för att jämföra modellerna på samma motiv.

Jag ville hitta en modell som hittar ansikten även när man vrider lite på huvudet och som sen kan hinna med i video. Här tar jag hellre en ruta för mycket än att ett ansikte missas helt. Haar hittade astronauten men missade personen vid kameran. YuNet hittade alla åtta ansiktsförekomster vid gränsen 0,70. När jag sänkte till 0,50 blev resultatet likadant. Vid 0,30 fick även kaffekoppen en ruta. Jag gick vidare med 0,70. Åtta träffar räckte för att testa maskeringen, men försöket byggde bara på två olika personer.

## Från svart ruta till oval oskärpa

En svart ruta gjorde det lätt att se om rätt område täcktes. Sedan provade jag en oval med oskärpa för att få med panna och haka och låta mer av omgivningen synas. Ovalen följer mitten av den upptäckta ansiktsrutan. I första försöket var halvaxlarna 0,75 gånger rutans bredd och 0,80 gånger dess höjd, så masken går en bit utanför rutan.

När videon släpade behövde jag gå tillbaka till maskeringen. Det tog tid att lägga oskärpa över ett stort ansikte. Jag lät därför appen förminska utsnittet, lägga på oskärpan och skala upp det igen. I testet med astronautbilden gick bearbetningen snabbare efter ändringen när ingen person var registrerad. Med en registrerad person blev tiden ungefär densamma. Hur mycket snabbare videon kändes för den som använde kameran mättes inte i det testet. Under tidiga försök frös och kraschade datorn. Den exakta orsaken är fortfarande oklar.

## Från en tränad klassificerare till flera registrerade personer

Idén att prova ResNet50 kom från exemplet med tennisbollen och linjalen. Jag testade transfer learning med både ResNet50 och MobileNetV2. Med så få träningsbilder valde jag att bara träna det sista lagret på att känna igen den godkända personen. Med MobileNetV2 och gränsen 0,90 fick ingen av 24 okända synas på testbilderna. Samtidigt doldes 23 av 24 bilder av den godkända personen. Det var för många för att appen skulle vara särskilt användbar.

En sak jag kunde ändra var utsnittet. Under träningen använde jag först mitten av fotot. I appen fick modellen i stället rutan från YuNet. När jag använde YuNet-utsnitt också vid träningen minskade antalet felaktigt dolda från 19 till 15 på samma valideringsurval vid 0,90. I två bildpar fick jag också extra ansiktsrutor. Då behövde jag granska *var* rutorna hamnade för att förstå resultatet.

För att se vad modellbytet betyder jämförde jag den sparade MobileNetV2-modellen efter ändringen av utsnittet med SFace på samma testfoton. Av 24 foton på den godkända personen gick 17 att bedöma. Personen fick synas på 2 av dem med MobileNetV2 och på alla 17 med SFace. Båda dolde alla 19 bedömbara foton av okända. På de övriga 12 fotona hittade YuNet noll eller flera ansikten. Resultatet gäller en registrerad person och samma testdel från LFW som jag använt tidigare.

I appen behöll jag YuNet för att hitta ansikten och valde SFace för att känna igen dem. Det som avgjorde bytet var att den första modellen ofta dolde rätt person och att jag ville kunna lägga till fler personer. Den direkta jämförelsen ovan gjorde jag i efterhand för att kontrollera valet. Med mitt tränade klassificeringslager betydde godkänd alltid samma person. Med SFace får varje ny person en egen referens från sitt foto. Samma kod för att jämföra ansikten används i notebooken och i Streamlit.

## När får en person synas?

När ansiktet väl är hittat behöver appen avgöra om personen får synas. Är likheten med en godkänd person för låg får masken vara kvar. Jag vill hellre att ett godkänt ansikte censureras en gång för mycket än att en okänd person får synas. Det är det jag menar med hög recall för okända ansikten.

I ett separat test av gränsen för SFace fick en okänd person synas vid 0,30. Både 0,40 och 0,50 censurerade alla 23 bedömbara bilder av okända. Vid 0,40 fick alla 20 bilder av kända synas. Vid 0,50 censurerades en av dem. Jag behöll 0,50 för att vara försiktig, även om båda gränserna fångade lika många okända här. Elva bilder föll bort för att YuNet hittade noll eller flera ansikten. Ett okänt ansikte som YuNet missar kan alltså fortfarande synas.

När man fotar eller filmar tittar personen inte alltid rakt in i kameran. Tanken med sidbilderna är att appen ska kunna känna igen personen även när ansiktet syns i profil. Jag jämförde därför en, tre och fem referensbilder. För de åtta personer som gick att jämföra i alla tre varianterna kändes personen igen på 18 av 24 testbilder med en referens och på 19 av 24 med tre eller fem. Bilderna kom från LFW. Samtidigt gick antalet personer som kunde registreras från 20 till 11 och sedan 8. Därför räcker en bild framifrån för att börja. Sidbilder är frivilliga.

## Från notebook till app och nästa test

Jag började med Streamlit på datorn för att kunna ta ett foto och se resultatet direkt. Men när jag själv fotar eller filmar använder jag nästan alltid mobilen. Därför ville jag kunna öppna appen med en länk och testa den där jag faktiskt skulle använda den, med annat ljus och folk som rör på sig. I arbetet med webbappen tog jag hjälp av ChatGPT och Claude med kod, design och felsökning, bland annat för att få igång kameran på mobilen och ta bilder automatiskt i guiden.

På mobilen ville jag att det skulle kännas ungefär som att öppna den vanliga kameran. Bilden får ta mest plats och avtryckaren sitter under bilden där den går att nå med tummen när mobilen hålls stående. Zoom och fokus fick inga egna reglage. Det var viktigare att maskeringen hann med. Därför ber appen kameran om mindre bildrutor och ungefär tio bilder per sekund.

I testläget kan jag slå på ramarna och se vem appen tror att den känner igen. Då kan jag kolla varför ett ansikte får synas. Ramar och namn följer inte med i filmen jag sparar.

När man lägger till en person ska det gå att följa instruktionen och vrida huvudet utan att trycka på en knapp samtidigt. En streckad oval visar var ansiktet ska vara och kameran tar kortet när man håller still i rätt läge. En bild framifrån räcker för att spara personen. Vill man lägga till sidbilder visar guiden åt vilket håll man ska vrida sig.

På mobilen kunde jag välja kamera och se en provbild, men när jag startade video blev det ibland ingen bild i appen. En provbild visar att webbläsaren kommer åt kameran. För att få tillbaka bilden med censurerade ansikten behöver videon också nå Python på servern och sedan komma tillbaka till mobilen. Det gjorde att jag behövde testa själva anslutningen också.

För livevideo använder appen WebRTC. I molnversionen lades stöd för TURN till, så videon kan gå genom ett relä när en direktanslutning inte går fram. Appen läser uppgifterna från Streamlits Secrets och kan använda antingen en fast TURN-adress eller tillfälliga uppgifter från Cloudflare. Om reläuppgifterna saknas går det ändå att välja ett sparat filmklipp och prova samma maskering.

De 500 MB som ingick i Metereds provplan tog slut när jag testade livekameran. Jag bytte därför plan så att läraren, vänner och familj också skulle kunna prova appen.

En uppladdad film går att läsa två gånger. Först letar appen efter ansikten i hela klippet. Sen kan den använda rutorna både före och efter för att maskera området där ett okänt ansikte syntes. Tanken är att masken ska ligga kvar även om personen vänder sig bort en kort stund.

### Test i Chrome och Edge

Sidan öppnades på ungefär tre sekunder i båda webbläsarna. Det som tog längre tid var att få fram livebilden efter att kameran slagits på. Därför lade jag till en kort text om att vänta på bilden. Tiderna är ungefärliga och gäller det här testet.

| Kontroll | Chrome | Edge |
| --- | --- | --- |
| Sidan laddas | 3 s | 3 s |
| Livebilden visas via TURN | 5 s | 12 s |
| Ansiktet maskeras | Ja | Ja |
| Det går att byta kamera | Ja | Ja |
| Uppladdad bild fungerar | Ja | Ja |
| Uppladdad film | 3 s | 4 s |
| Kameran stängs av | Ja | Ja |

Nästa steg är att bedöma resultatet på nya personer, i annat ljus och när flera syns samtidigt. Jag vill särskilt räkna hur ofta en okänd syns och hur ofta ett godkänt ansikte ändå censureras. Om ett ansikte missas medan ett annat hittas kan det missade ansiktet fortfarande synas. Därför behöver det färdiga fotot eller klippet granskas.
