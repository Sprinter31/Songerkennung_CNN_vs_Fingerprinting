namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public class FullyConnected : ILayer
    {
        private readonly int _inputSize, _outputSize;
        private readonly float[,] _weights; // [OutputChannel, InputChannel]
        private readonly float[,] _weightGradients; // [OutputChannel, InputChannel]
        private readonly float[] _biases;
        private readonly float[] _biasGradients;
        private Tensor? _lastInput;

        public FullyConnected(int inputSize, int outputSize)
        {
            if (inputSize <= 0 || outputSize <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputSize));

            (_inputSize, _outputSize) = (inputSize, outputSize);

            _weights = new float[outputSize, inputSize];
            _weightGradients = new float[outputSize, inputSize];
            _biases = new float[outputSize];
            _biasGradients = new float[outputSize];

            InitializeWeightsRandomly();
        }

        public Tensor Forward(Tensor input)
        {
            if (input.Rank != 1 || input.Length != _inputSize)
                throw new ArgumentException("Invalid dense input shape.");

            _lastInput = input;
            var output = new Tensor(_outputSize);

            for (int iOutputNeuron = 0; iOutputNeuron < _outputSize; iOutputNeuron++)
            {
                float sum = _biases[iOutputNeuron];

                for (int iInputNeuron = 0; iInputNeuron < _inputSize; iInputNeuron++)
                    sum += input.Data[iInputNeuron] * _weights[iOutputNeuron, iInputNeuron];

                output.Data[iOutputNeuron] = sum;
            }

            return output;
        }

        // Gibt den berechneten Gradienten zurück bzw. alle Ableitungen von L nach den jeweiligen Gewichten mithilfe der Kettenregel
        public Tensor Backward(Tensor outputGradient)
        {
            var input = _lastInput ?? throw new InvalidOperationException("Forward must precede Backward.");

            var inputGradient = new Tensor(_inputSize);

            for (int iOutputNeuron = 0; iOutputNeuron < _outputSize; iOutputNeuron++)
            {
                float delta = outputGradient.Data[iOutputNeuron];
                _biasGradients[iOutputNeuron] += delta;

                for (int iInputNeuron = 0; iInputNeuron < _inputSize; iInputNeuron++)
                {
                    _weights[iOutputNeuron, iInputNeuron] += delta * input.Data[iInputNeuron];
                    inputGradient.Data[iInputNeuron] += delta * _weights[iOutputNeuron, iInputNeuron];
                }
            }

            return inputGradient;
        }

        public void ZeroGradients()
        {
            Array.Clear(_biasGradients);
            Array.Clear(_weightGradients);
        }

        public void UpdateWeights(float learningRate, int batchSize)
        {
            for (int o = 0; o < _weights.GetLength(0); o++)
                for (int i = 0; i < _weights.GetLength(1); i++)
                    _weights[o, i] -= learningRate / batchSize * _weightGradients[o, i];

            for (int o = 0; o < _biases.Length; o++)
                _biases[o] -= learningRate / batchSize * _biasGradients[o];
        }

        private void InitializeWeightsRandomly()
        {
            for (int o = 0; o < _weights.GetLength(0); o++)
                for (int i = 0; i < _weights.GetLength(1); i++)
                    _weights[o, i] = (float)(MathEx.RandomNormal() * Math.Sqrt(2.0 / _inputSize));
        }
    }
}
