using Songerkennung_CNN_vs_Fingerprinting.CNN.Loss;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Training
{
    public class Trainer
    {
        private readonly CNN _cnn;
        private readonly TrainingOptions _options;
        private readonly string[] _labels;

        public Trainer(CNN cnn, TrainingOptions options, string[] labels)
        {
            if (labels.Length != cnn.NumberOfClasses)
                throw new ArgumentException("Label count does not match model.");

            _cnn = cnn;
            _options = options;
            _labels = labels;
        }

        public void Train(TrainingSample[] samples, int epochs)
        {
            int totalBatches = (int)Math.Ceiling((double)samples.Length / _options.BatchSize); // Anzahl / Größe aufgerundet auf die nächst höhere Ganzzahl

            var totalWatch = Stopwatch.StartNew();

            Console.WriteLine($"Training | Samples: {samples.Length} | Epochs: {epochs} | " + $"Batches: {_options.BatchSize} | Learningrate: {_options.LearningRate:G}");

            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                var epochWatch = Stopwatch.StartNew();
                var shuffledSamples = samples.Shuffle().ToArray(); // Jede Epoche die Ausschnitte neu Mischen

                int epochCorrects = 0;
                double epochLoss = 0;

                Console.WriteLine($"\n--- Epoch {epoch}/{epochs} ---");

                for (int start = 0; start < samples.Length; start += _options.BatchSize) // Schleife für ganze Batches
                {
                    int batchSize = Math.Min(_options.BatchSize, samples.Length - start); // Der Rest von Samples bei Samplelänge geteilt durch Batchgröße wird hiermit als letzte, kleinere, eigene Batch gewertet
                    int batchNumber = start / _options.BatchSize + 1; // Ganzzahlige Division

                    int batchCorrects = 0;
                    double batchLoss = 0;

                    _cnn.ZeroGradients();

                    for (int i = start; i < start + batchSize; i++) // Schleife für die einzelnen Samples
                    {
                        var sample = shuffledSamples[i];
                        var logits = _cnn.Forward(sample.Input); // Nach aktuellen Gewichten und Biases, der erwartete Song

                        batchLoss += CrossEntropy.Calculate(logits, sample.SongId); // Mithilfe von CrossEntropy den Loss berechnen

                        if (CNN.ArgMax(logits.Data) == sample.SongId)
                            batchCorrects++;

                        _cnn.Backward(CrossEntropy.Backward(logits, sample.SongId)); // Gradienten berechnen
                    }

                    _cnn.UpdateWeights(_options.LearningRate, batchSize); // Gradienten anwenden

                    epochCorrects += batchCorrects;
                    epochLoss += batchLoss;

                    Console.WriteLine(
                        $"  Batch {batchNumber,3}/{totalBatches} | " +
                        $"Samples: {start + batchSize,5}/{samples.Length} | " +
                        $"Loss: {batchLoss / batchSize,8:F4} | " +
                        $"Acc: {(double)batchCorrects / batchSize,7:P1}");
                }

                epochWatch.Stop();

                Console.WriteLine(
                    $"Epoch {epoch} completed | " +
                    $"Train-Loss: {epochLoss / samples.Length:F4} | " +
                    $"Train-Acc: {(double)epochCorrects / samples.Length:P1} | " +
                    $"Duration: {epochWatch.Elapsed.TotalSeconds:F1} s | " +
                    $"Total: {totalWatch.Elapsed.TotalMinutes:F1} min");
            }

            totalWatch.Stop();

            Console.WriteLine($"\nTraining finished after {totalWatch.Elapsed.TotalMinutes:F1} min.");
        }
    }
}
