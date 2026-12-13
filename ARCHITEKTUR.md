# Architektur

Der aktuelle Programmablauf besteht aus Audioaufbereitung, CNN-Training und anschließender Testauswertung.

## Komponenten und Zuständigkeiten

### Program.cs
`Program.cs` ist das Hauptmodul und verbindet die einzelnen Komponenten: Es wählt die Audiodateien aus, lässt daraus einen Datensatz erzeugen, erstellt das CNN und startet das Training. Danach wertet es das trainierte Modell mit den Testdaten aus.

### Audio

| Komponente | Aufgabe |
| --- | --- |
| `AudioDataset` | Enthält Trainings-, Validierungs- und Testdaten sowie Songnamen und Quelldateien. |
| `AudioLoader` | Liest Audiodateien mit NAudio, wandelt sie in Mono um und passt die Abtastrate an. |
| `DatasetGenerator` | Teilt Songs zeitlich auf, bildet Ausschnitte und ordnet ihnen Song-IDs zu. |
| `DatasetOptions` | ... |
| `SpectrogramGenerator` | Berechnet mit NWaves Log-Mel-Spektrogramme und liefert sie als Tensoren. |
| `SpectrogramOptions` | ... |

### Layer
| Komponente | Beschreibung |
| --- | --- |
| `ILayer` | Definiert die gemeinsame Schnittstelle aller Layer. |
| `Conv2D` | Der Convolutional Layer berechnet die Ausgangskanäle über eine diskrete Faltung (englisch *convolution*). Dabei wird schrittweise eine vergleichsweise kleine Faltungsmatrix (Filterkernel) über die Eingabe bewegt. Die Anzahl der Ausgangskanäle ergibt sich aus dem Produkt der Anzahl der Eingangskanäle und der Anzahl der Filterkernels. |
| `FullyConnected` | Im Fully Connected Layer (auch *Dense Layer*) ist jedes Neuron mit allen Neuronen des vorherigen Layers verbunden. Jedes Neuron hat ein Bias und ein Gewicht pro Eingabeneuron. |
| `MaxPooling2D` | Der Max Pooling Layer funktioniert ähnlich wie der Convolutional Layer. Hierbei wird ein Fenster über jeden Eingangskanal geschoben und jeweils der größte Wert innerhalb des Fensters übernommen. Das reduziert die Größe der Merkmalskarten, behält aber die wichtigsten Merkmale. |
| `GlobalAveragePooling` | Im Global Average Pooling Layer wird für jeden Eingangskanal der Durchschnittswert aller Werte des Kanals berechnet. Dadurch wird jede Merkmalskarte auf einen einzelnen Wert reduziert, sodass pro Kanal ein Ausgabewert entsteht. |
| `ReLU` | Der ReLU Layer nutzt die ReLU Funktion, welche jeden negativen Eingangswert auf 0 setzt. Positive Werte bleiben unverändert. Dadurch erhält das Netz die Nichtlinearität, die es zum Lernen komplexer Muster benötigt. |

### Loss
| Komponente | Beschreibung |
| --- | --- |
| `CrossEntropy` | Berechnet den Verlust zwischen der vorhergesagten Klassenverteilung und der tatsächlichen Songklasse. Je geringer die vorhergesagte Wahrscheinlichkeit der richtigen Klasse ist, desto größer ist der Verlust. |

### Training
| Komponente | Beschreibung |
| --- | --- |
| `Trainer` | Trainiert das CNN-Modell anhand des Training-Datensatzes über mehrere Epochen. Mischt die Trainingsdaten, teilt sie in Batches auf und führt Vorwärtsrechnung, Verlustberechnung, Rückwärtsrechnung und Gewichtsaktualisierung durch. Gibt dabei Verlust, Genauigkeit und Dauer aus. |
| `TrainingSample` | Ein Record mit einen Eingabetensor mit der erwarteten Song-ID und der Startzeit im Song. |
| `TrainingOptions` | Ein Record mit den einstellbaren Optionen für das Training. |
| `Adam` | Aktualisiert die Gewichte und Biases anhand der berechneten Gradienten. Nutzt gleitende Mittelwerte der Gradienten und ihrer Quadrate, um die Schrittweite für jeden Parameter individuell anzupassen. Für mehr Informationen siehe: [Adam: a method for stochastic optimization](https://arxiv.org/pdf/1412.6980) |

### CNN
Führt die Netzschichten nacheinander aus und steuert die Rückwärtsrechnung.

### Tensor
Speichert mehrdimensionale Daten intern in einem eindimensionalen Array, verwaltet die Form der Daten und ermöglicht den Zugriff über mehrdimensionale Indizes, vereinfacht die Schnittstellenverbindung zwischen den Layern.
<br>
<br>

## Aufbau des CNN

Das Modell ist in [CNN.cs](../CNN/CNN.cs) als feste Folge von Schichten definiert:

```mermaid
flowchart TB
    Input["Log-Mel-Spektrogramm"]

    subgraph Block1["Faltungsblock 1"]
        direction LR
        Conv1["Conv2D: 1 → 8, 3×3"] --> ReLU1["ReLU"] --> Pool1["MaxPooling2D"]
    end

    subgraph Block2["Faltungsblock 2"]
        direction LR
        Conv2["Conv2D: 8 → 16, 3×3"] --> ReLU2["ReLU"] --> Pool2["MaxPooling2D"]
    end

    subgraph Block3["Faltungsblock 3"]
        direction LR
        Conv3["Conv2D: 16 → 64, 3×3"] --> ReLU3["ReLU"] --> Pool3["MaxPooling2D"]
    end

    subgraph Klassifikation["Klassifikation"]
        direction LR
        GAP["GlobalAveragePooling"] --> FC1["FullyConnected: 64 → 128"]
        FC1 --> ReLU4["ReLU"] --> FC2["FullyConnected: 128 → Songanzahl"]
    end

    Input --> Block1 --> Block2 --> Block3 --> Klassifikation
```

Die Faltungsschichten berechnen Merkmale aus dem Spektrogramm. Max-Pooling verkleinert die räumlichen Dimensionen. Global Average Pooling fasst jede der 64 Merkmalskarten zu einem Wert zusammen. Die vollständig verbundenen Schichten erzeugen daraus die Klassenausgabe.

Alle Layer implementieren `ILayer`:

```csharp
Tensor Forward(Tensor input);
Tensor Backward(Tensor outputGradient);
void ZeroGradients();
void UpdateWeights(float learningRate, int batchSize);
```

## Trainingsablauf

Der `Trainer` erhält das Modell, die Trainingseinstellungen und die Songnamen. Pro Epoche mischt er die Trainingsbeispiele neu und verarbeitet sie in Batches.

Für jeden Batch führt er folgende Schritte aus:

1. Gesammelte Gradienten mit `ZeroGradients` zurücksetzen.
2. Für jedes Beispiel die Modellausgabe mit `Forward` berechnen.
3. Verlust und Ausgabegradient mit `CrossEntropy` berechnen.
4. Den Gradienten mit `Backward` durch die Schichten zurückgeben und Parametergradienten sammeln.
5. Nach dem gesamten Batch die Gewichte aktualisieren. Die lernbaren Schichten verwenden dafür `Adam`.

Die Standardwerte in `TrainingOptions` sind Batchgröße 7 und Lernrate 0,001. Die Epochenzahl wird in `Program.cs` festgelegt.

Die angezeigte Trainingsgenauigkeit entsteht während der Gewichtsänderungen innerhalb einer Epoche. Sie ist daher keine separate Auswertung des endgültigen Modells auf allen Trainingsdaten.

## Testauswertung

Nach dem Training ruft `Program.cs` für jeden Testausschnitt `model.Predict` auf und vergleicht die Vorhersage mit `sample.SongId`. Daraus berechnet es die Gesamttrefferrate und zählt die Treffer pro Song.

Training und Test enthalten unterschiedliche Zeitabschnitte derselben Songs. Bewertet wird damit die Klassifikation bereits bekannter Songs. Das Modell besitzt derzeit keine eigene Klasse oder Entscheidungsregel für unbekannte Songs.
