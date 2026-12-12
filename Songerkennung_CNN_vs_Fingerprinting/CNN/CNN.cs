using Songerkennung_CNN_vs_Fingerprinting.CNN.Layers;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN
{
    public class CNN
    {
        private readonly ILayer[] _layers;
        public int NumberOfClasses { get; }

        public CNN(int numberOfClasses)
        {
            NumberOfClasses = numberOfClasses;

            _layers =
            [
                new Conv2D(1, 16, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new Conv2D(16, 32, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new Conv2D(32, 128, 3, 3),
                new ReLU(),
                new MaxPooling2D(),

                new GlobalAveragePooling(),
                new FullyConnected(128, 256),
                new ReLU(),
                new FullyConnected(256, numberOfClasses)
            ];
        }

        public Tensor Forward(Tensor input)
        {
            foreach (var layer in _layers)
                input = layer.Forward(input);

            return input;
        }

        public Tensor Backward(Tensor outputGradient)
        {
            for (int i = _layers.Length - 1; i >= 0; i--)
                outputGradient = _layers[i].Backward(outputGradient);

            return outputGradient;
        }

        public void ZeroGradients()
        {
            foreach (var layer in _layers)
                layer.ZeroGradients();
        }

        public void UpdateWeights(float learningRate, int batchSize)
        {
            foreach (var layer in _layers)
                layer.UpdateWeights(learningRate, batchSize);
        }

        public int Predict(Tensor input) => ArgMax(Forward(input).Data);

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
