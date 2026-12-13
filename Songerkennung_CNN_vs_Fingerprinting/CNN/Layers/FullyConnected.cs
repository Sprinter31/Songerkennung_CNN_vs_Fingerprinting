using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public class FullyConnected : ILayer
    {
        private readonly int _inputSize, _outputSize;

        private readonly float[,] _weights; // [OutputChannel, InputChannel]
        private readonly float[,] _weightGradients; // [OutputChannel, InputChannel]
        private readonly float[] _biases;
        private readonly float[] _biasGradients;

        private readonly Adam _adam;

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

            _adam = new Adam((_weights, _weightGradients), (_biases, _biasGradients));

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

            // Für jedes Ausgabeneuron berechne die Aktivierung über alle Eingabeneuronen mit dazugehörigen Gewichten
            for (int iOutputNeuron = 0; iOutputNeuron < _outputSize; iOutputNeuron++) 
            {
                float delta = outputGradient.Data[iOutputNeuron]; // Delta ist das Stück der Ableitungskette was bereits im Netz berechnet wurde
                _biasGradients[iOutputNeuron] += delta; // Die Ableitung von L nach b ist delta

                for (int iInputNeuron = 0; iInputNeuron < _inputSize; iInputNeuron++)
                {
                    // Die Ableitung von L nach W ergibt sich aus dem Produkt aller bereits berechneten Ableitungen (delta) multipliziert mit dem zugehörigen Input-Wert
                    _weightGradients[iOutputNeuron, iInputNeuron] += delta * input.Data[iInputNeuron];

                    // Ergänze delta für den nächsten (rückwärtsgehend) Layer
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
            _adam.Step(learningRate, batchSize);
        }

        private void InitializeWeightsRandomly()
        {
            for (int o = 0; o < _weights.GetLength(0); o++)
                for (int i = 0; i < _weights.GetLength(1); i++)
                    _weights[o, i] = (float)(MathEx.RandomNormal() * Math.Sqrt(2.0 / _inputSize));
        }
    }
}
