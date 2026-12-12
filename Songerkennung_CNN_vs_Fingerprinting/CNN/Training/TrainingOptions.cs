namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Training
{
    public record TrainingOptions(int batchSize = 16, float lr = 0.001f)
    {
        public int BatchSize { get; init; } = batchSize;
        public float LearningRate { get; init; } = lr;
    }
}
