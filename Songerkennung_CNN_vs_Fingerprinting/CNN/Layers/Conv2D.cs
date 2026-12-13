using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public class Conv2D : ILayer
    {
        private readonly int _inputChannels, _outputChannels, _kernelHeight, _kernelWidth, _kernelStride;

        private readonly float[,,,] _weights; // [OutputChannel, InputChannel, KernelRow, KernelColumn]
        private readonly float[,,,] _weightGradients; // [OutputChannel, InputChannel, KernelRow, KernelColumn]
        private readonly float[] _biases;
        private readonly float[] _biasGradients;

        private readonly Adam _adam;

        private Tensor? _lastInput;

        public Conv2D(int inputChannels, int outputChannels, int kernelHeight, int kernelWidth, int kernelStride = 1)
        {
            if (inputChannels <= 0 || outputChannels <= 0 || kernelHeight <= 0 || kernelWidth <= 0 || kernelStride <= 0)
                throw new ArgumentOutOfRangeException(nameof(inputChannels));

            (_inputChannels, _outputChannels, _kernelHeight, _kernelWidth, _kernelStride) = (inputChannels, outputChannels, kernelHeight, kernelWidth, kernelStride);

            _weights = new float[outputChannels, inputChannels, kernelHeight, kernelWidth];
            _biases = new float[outputChannels];
            _weightGradients = new float[outputChannels, inputChannels, kernelHeight, kernelWidth];
            _biasGradients = new float[outputChannels];

            _adam = new Adam((_weights, _weightGradients), (_biases, _biasGradients));

            InitializeWeightsRandomly();
        }

        public Tensor Forward(Tensor input)
        {
            if (input.Rank != 3)
                throw new ArgumentException("Invalid convolution input shape.", nameof(input));

            _lastInput = input;

            int inputHeight = input.Shape[1];
            int inputWidth = input.Shape[2];

            int outputHeight = (inputHeight - _kernelHeight) / _kernelStride + 1;
            int outputWidth = (inputWidth - _kernelWidth) / _kernelStride + 1;

            var output = new Tensor(_outputChannels, outputHeight, outputWidth);

            // Für jeden Ausgabekanal die Faltung aller Eingabekanäle berechnen
            for (int iOutputChannel = 0; iOutputChannel < _outputChannels; iOutputChannel++)
            {
                int oChannelOffset = iOutputChannel * outputHeight * outputWidth;

                for (int r = 0; r < outputHeight; r++) // Zeile des Ausgabekanals (r = row)
                {
                    int oRowOffset = oChannelOffset + r * outputWidth;

                    for (int c = 0; c < outputWidth; c++) // Spalte des Ausgabekanals (c = column)
                    {
                        float sum = _biases[iOutputChannel]; // Als Anfangswert die konstante: Bias nehmen

                        for (int iInputChannel = 0; iInputChannel < _inputChannels; iInputChannel++)
                        {
                            int iChannelOffset = iInputChannel * inputHeight * inputWidth;

                            for (int kr = 0; kr < _kernelHeight; kr++) // Zeile des Kernels (kr = kernel row)
                            {
                                int iRowOffset = iChannelOffset + (r * _kernelStride + kr) * inputWidth;

                                for (int kc = 0; kc < _kernelWidth; kc++) // Spalte des Kernels (kr = kernel column)
                                    sum += input.Data[iRowOffset + (c * _kernelStride + kc)] * _weights[iOutputChannel, iInputChannel, kr, kc];
                            }
                        }

                        output.Data[oRowOffset + c] = sum;
                    }
                }
            }

            return output;
        }

        // Gibt den berechneten Gradienten zurück bzw. alle Ableitungen von L nach den jeweiligen Gewichten mithilfe der Kettenregel
        public Tensor Backward(Tensor outputGradient)
        {
            var input = _lastInput ?? throw new InvalidOperationException("Forward must precede Backward."); // Falls die letzte Eingabe NULL ist, wirf eine Ausnahme

            int inputHeight = input.Shape[1];
            int inputWidth = input.Shape[2];

            int outputHeight = (inputHeight - _kernelHeight) / _kernelStride + 1;
            int outputWidth = (inputWidth - _kernelWidth) / _kernelStride + 1;

            var inputGradient = new Tensor(input.Shape);

            for (int iOutputChannel = 0; iOutputChannel < _outputChannels; iOutputChannel++)
            {
                int oChannelOffset = iOutputChannel * outputHeight * outputWidth; // Wieviele Werte übersprungen werden um zum aktuellen Kanal zu kommen

                for (int r = 0; r < outputHeight; r++) // Zeile des Ausgabekanals (r = row)
                {
                    int oRowOffset = oChannelOffset + r * outputWidth; // Wieviele Werte übersprungen werden um zur aktuellen Zeile zu kommen 

                    for (int c = 0; c < outputWidth; c++) // Spalte des Ausgabekanals (c = column)
                    {
                        float delta = outputGradient.Data[oRowOffset + c]; // Delta ist das Stück der Ableitungskette was bereits im Netz berechnet wurde
                        _biasGradients[iOutputChannel] += delta; // Die Ableitung von L nach b ist delta

                        if (delta == 0) // Falls delta 0 ist, springe zum Schleifenkopf
                            continue;

                        for (int iInputChannel = 0; iInputChannel < _inputChannels; iInputChannel++)
                        {
                            // Anfang des Kernel-Fensters im Eingabekanal
                            int inputBase = iInputChannel * inputHeight * inputWidth + r * _kernelStride * inputWidth + c * _kernelStride;

                            for (int kr = 0; kr < _kernelHeight; kr++) // Zeile des Kernels (kr = kernel row)
                            {
                                int iRowOffset = inputBase + kr * inputWidth;

                                for (int kc = 0; kc < _kernelWidth; kc++) // Spalte des Kernels (kr = kernel column)
                                {
                                    int inputIndex = iRowOffset + kc;

                                    // Die Ableitung von L nach W ergibt sich aus dem Produkt aller bereits berechneten Ableitungen (delta) multipliziert mit dem zugehörigen Input-Wert
                                    _weightGradients[iOutputChannel, iInputChannel, kr, kc] += delta * input.Data[inputIndex];

                                    // Ergänze delta für den nächsten (rückwärtsgehend) Layer
                                    inputGradient.Data[inputIndex] += delta * _weights[iOutputChannel, iInputChannel, kr, kc];
                                }
                            }
                        }
                    }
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
                    for (int kr = 0; kr < _weights.GetLength(2); kr++)
                        for (int kc = 0; kc < _weights.GetLength(3); kc++)
                            _weights[o, i, kr, kc] = (float)(MathEx.RandomNormal() * Math.Sqrt(2.0 / (_inputChannels * _kernelHeight * _kernelWidth))); // He-Initialisierung wegen ReLU
        }
    }
}
