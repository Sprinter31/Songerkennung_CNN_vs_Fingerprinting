namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public class ReLU : ILayer
    {
        private Tensor? _lastInput;

        public Tensor Forward(Tensor input)
        {
            _lastInput = input;

            var output = new Tensor(input.Shape);

            for (int i = 0; i < input.Length; i++)
                output.Data[i] = Math.Max(0, input.Data[i]);

            return output;
        }

        public Tensor Backward(Tensor outputGradient)
        {
            var input = _lastInput ?? throw new InvalidOperationException("Forward must precede Backward.");

            var result = new Tensor(input.Shape);

            for (int i = 0; i < input.Length; i++)
                result.Data[i] = input.Data[i] > 0 ? outputGradient.Data[i] : 0;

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
