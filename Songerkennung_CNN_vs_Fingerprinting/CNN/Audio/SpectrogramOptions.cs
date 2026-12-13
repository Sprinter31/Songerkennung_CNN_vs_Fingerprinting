namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

public sealed record SpectrogramOptions
{
    public int SampleRate { get; init; } = 16000;
    public int FftSize { get; init; } = 1024;
    public int HopSize { get; init; } = 256;
    public int MelBands { get; init; } = 64;
    public bool Standardize { get; init; } = true;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(SampleRate);
        if (FftSize < 2 || (FftSize & (FftSize - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(FftSize), "FFT size must be a power of two >= 2.");
        if (HopSize < 1 || HopSize > FftSize)
            throw new ArgumentOutOfRangeException(nameof(HopSize));
        if (MelBands < 1 || MelBands > FftSize / 2)
            throw new ArgumentOutOfRangeException(nameof(MelBands));
    }
}
