namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Layers
{
    public interface ILayer
    {
        Tensor Forward(Tensor input);
        Tensor Backward(Tensor outputGradient);
        void ZeroGradients();
        void UpdateWeights(float learningRate, int batchSize);
    }
}
