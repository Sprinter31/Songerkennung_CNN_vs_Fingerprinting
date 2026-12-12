namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Training
{
    public record TrainingSample(Tensor Input, int SongId, double StartSeconds = 0);
}
