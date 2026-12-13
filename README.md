# Songerkennung: Convolutional Neural Network vs. Audio-Fingerprinting

Dieses Projekt untersucht die Erkennung von Songs anhand kurzer Audioausschnitte.
Ziel ist es, ein Convolutional Neural Network (CNN) mit einem Audio-Fingerprinting-Verfahren hinsichtlich Erkennungsrate zu verschiedenen Ausschnittslängen und Rauschstufen zu vergleichen.

## Aktueller Stand

Die Struktur des CNN ist vollständig implementiert. Das Training ist fast vollständig und einige nützliche Eigenschaften fehlen noch.<br>
Zum Testen des implementierten CNNs wurde das Erzeugen der Audio-Ausschnitte mit KI erstellt (Prompt: Erstelle eine Bibliothek an Klassen unter Songerkennung_CNN_vs_Fingerprinting.CNN.Audio zur Erstellung von Spektrogrammen, welche zu Training-, Validierung- und Testausschnitten verarbeiten werden.)

Bei Programmstart lädt es eine vorbestimmte Anzahl an MP3-Dateien aus dem Datensatz, erzeugt zu Trainings-, Validierungs- und Testausschnitten Log-Mel-Spektrogramme und trainiert ein Modell zur Untersuchung der Songs.
Anschließend wird das Modell anhand der Testausschnitte ausgewertet.

Validierungsdaten werden erzeugt, im aktuellen Programmablauf aber noch nicht genutzt.<br>
Fingerprinting und der Vergleich beider Verfahren sind noch nicht implementiert.<br>
Bei jedem Programmstart wird ein neues Modell trainiert. Das Speichern und Laden eines trainierten Modells ist im aktuellen Ablauf noch nicht implementiert.

## Voraussetzungen

- .NET 10 SDK
- MP3-Dateien für den Datensatz (Ordner: [Dataset](../Dataset/))
- NuGet-Pakete NAudio 3.3.0 und NWaves 0.9.6

## Ablauf der Erkennung

1. MP3-Dateien laden, in Mono umwandeln und auf 16 kHz bringen.
2. Jeden Song in Trainings-, Validierungs- und Testabschnitte aufteilen.
3. Innerhalb dieser Abschnitte Ausschnitte von fünf Sekunden bilden.
4. Für jeden Ausschnitt ein Log-Mel-Spektrogramm erzeugen und standardisieren.
5. Das CNN mit den Trainingsausschnitten trainieren.
6. Die vorhergesagten Songklassen der Testausschnitte mit den tatsächlichen Klassen vergleichen.

## Projektstruktur

Die Pfade beziehen sich auf das Songerkennung_CNN_vs_Fingerprinting Verzeichnis des Repositorys.

| Pfad | Inhalt |
| --- | --- |
| `/Program.cs` | Einstiegspunkt, Datensatzerzeugung, Training und Testauswertung |
| `/CNN/Audio/` | Laden und Aufbereitung der Audioausschnitte |
| `/CNN/Layers/` | Die einzelnen Layer des neuronalen Netzes als eigene Datentypen |
| `/CNN/Loss/` | Verlustfunktion |
| `/CNN/Training/` | Trainingsablauf, Optimierer und Einstellungen |
| `/docs/` | Technische Dokumentation |

Weitere Informationen zur Architektur stehen in [ARCHITEKTUR.md](ARCHITEKTUR.md)

## Geplante Erweiterungen

- Das Laden und Vorbereiten der Audioausschnitte selbst implementieren.
- Audio-Fingerprinting implementieren.
- Beide Verfahren mit denselben Testausschnitten auswerten.
- Erzeugung von Ausschnitten mit Rauschen implementieren.
- Einfluss von Ausschnittslänge und Störgeräuschen untersuchen.
- Snapshots eines Modells speichern und laden.
