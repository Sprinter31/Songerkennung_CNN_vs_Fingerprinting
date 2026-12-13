namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    // Reduziere jede Merkmalskarte auf einen Durschnittswert
    public class GlobalAveragePooling : ILayer
    {
        private int[]? _lastInputShape;

        public Tensor Forward(Tensor input)
        {
            if (input.Rank != 3)
                throw new ArgumentException("Expected 3D input.");

            _lastInputShape = (int[])input.Shape.Clone();

            int area = input.Shape[1] * input.Shape[2];
            var output = new Tensor(input.Shape[0]);

            for (int channel = 0; channel < input.Shape[0]; channel++)
            {
                float sum = 0;
                int start = channel * area;

                for (int i = 0; i < area; i++)
                    sum += input.Data[start + i];

                // Berechnet den Durschnitt für den aktuellen Kanal
                output.Data[channel] = sum / area;
            }

            return output;
        }

        public Tensor Backward(Tensor outputGradient)
        {
            var shape = _lastInputShape ?? throw new InvalidOperationException("Forward must precede Backward.");

            var result = new Tensor(shape);
            int area = shape[1] * shape[2];

            for (int channel = 0; channel < shape[0]; channel++)
                Array.Fill(result.Data, outputGradient.Data[channel] / area, channel * area, area);

            return result;
        }

        public void ZeroGradients()
        {
        }

        public void UpdateWeights(float learningRate, int batchSize)
        {
        }
    }
}
