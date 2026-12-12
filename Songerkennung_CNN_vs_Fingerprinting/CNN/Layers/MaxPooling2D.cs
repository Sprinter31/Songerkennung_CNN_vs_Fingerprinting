namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public class MaxPooling2D(int poolingHeight = 2, int poolingWidth = 2, int poolingStride = 2) : ILayer
    {
        private int[]? _lastInputShape;
        private int[]? _maxPositions;

        public Tensor Forward(Tensor input)
        {
            if (input.Rank != 3 || poolingHeight <= 0 || poolingWidth <= 0 || poolingStride <= 0 || input.Shape[1] < poolingHeight || input.Shape[2] < poolingWidth)
                throw new ArgumentException("Invalid pooling shape or configuration.");

            _lastInputShape = (int[])input.Shape.Clone();

            int inputHeight = input.Shape[1];
            int inputWidth = input.Shape[2];

            int outputHeight = (inputHeight - poolingHeight) / poolingStride + 1;
            int outputWidth = (inputWidth - poolingWidth) / poolingStride + 1;

            var output = new Tensor(input.Shape[0], outputHeight, outputWidth);

            _maxPositions = new int[output.Length];

            for (int channel = 0; channel < input.Shape[0]; channel++)
            {
                for (int r = 0; r < outputHeight; r++)
                {
                    for (int c = 0; c < outputWidth; c++)
                    {
                        float max = float.NegativeInfinity;
                        int best = (channel * inputHeight + r * poolingStride) * inputWidth + c * poolingStride;

                        for (int pr = 0; pr < poolingHeight; pr++) 
                        {
                            for (int pc = 0; pc < poolingWidth; pc++) 
                            {
                                float inputValue = input[channel, r * poolingStride + pr, c * poolingStride + pc];
                                if (inputValue > max)
                                    max = inputValue;
                            }
                        }

                        int outputIndex = (channel * outputHeight + r) * outputWidth + c;
                        output[channel] = max;
                        _maxPositions[outputIndex] = best;
                    }
                }
            }

            return output;
        }

        public Tensor Backward(Tensor outputGradient)
        {
            if (_lastInputShape is null || _maxPositions is null)
                throw new InvalidOperationException("Forward must precede Backward.");

            if (outputGradient.Length != _maxPositions.Length)
                throw new ArgumentException("Invalid pooling gradient.");

            var result = new Tensor(_lastInputShape);

            for (int i = 0; i < outputGradient.Length; i++)
                result.Data[_maxPositions[i]] += outputGradient.Data[i];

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
