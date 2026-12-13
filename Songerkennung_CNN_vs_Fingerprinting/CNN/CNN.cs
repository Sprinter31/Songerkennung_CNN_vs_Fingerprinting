using Songerkennung_CNN_vs_Fingerprinting.CNN.Layers;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN
{
    public class CNN
    {
        private readonly ILayer[] _layers; // Array von Layern
        public int NumberOfClasses { get; } // Anzahl der zu erkennenden Songs

        public CNN(int numberOfClasses)
        {
            NumberOfClasses = numberOfClasses;

            _layers =
            [
                new Conv2D(1, 8, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new Conv2D(8, 16, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new Conv2D(16, 64, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new GlobalAveragePooling(),
                new FullyConnected(64, 128),
                new ReLU(),
                new FullyConnected(128, numberOfClasses)
            ];
        }

        // Bekommt eine Eingabe die durch jeden Layer verarbeitet wird
        public Tensor Forward(Tensor input)
        {
            foreach (var layer in _layers)
                input = layer.Forward(input);

            return input;
        }

        // Berechnet den Gradienten für jeden Layer
        public Tensor Backward(Tensor outputGradient)
        {
            for (int i = _layers.Length - 1; i >= 0; i--)
                outputGradient = _layers[i].Backward(outputGradient);

            return outputGradient;
        }

        // Setzt alle Gradienten der Layer auf 0
        public void ZeroGradients()
        {
            foreach (var layer in _layers)
                layer.ZeroGradients();
        }

        // Passt für jeden Layer die Gewichte nach dem Gradienten an
        public void UpdateWeights(float learningRate, int batchSize)
        {
            foreach (var layer in _layers)
                layer.UpdateWeights(learningRate, batchSize);
        }

        // Gibt die errechnete SongID von der Eingabe zurück
        public int Predict(Tensor input) => ArgMax(Forward(input).Data);

        // Gibt den Index des höchsten Wertes des Eingabe-Arrays zurück ( schneller als values.IndexOf(values.Max()) )
        public static int ArgMax(float[] values)
        {
            int result = 0;

            for (int i = 1; i < values.Length; i++)
                if (values[i] > values[result])
                    result = i;

            return result;
        }
    }
}
