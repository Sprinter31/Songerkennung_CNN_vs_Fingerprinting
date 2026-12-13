namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public interface ILayer // Interface zum implementieren der Layer mit vier Standardmethoden
    {
        Tensor Forward(Tensor input);
        Tensor Backward(Tensor outputGradient);
        void ZeroGradients();
        void UpdateWeights(float learningRate, int batchSize);
    }
}
