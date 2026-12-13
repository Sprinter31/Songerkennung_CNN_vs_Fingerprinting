namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

public sealed record DatasetOptions
{
    public double ClipSeconds { get; init; } = 3;
    public double TrainingFraction { get; init; } = 0.80;
    public double ValidationFraction { get; init; } = 0;
    public double TestFraction => 1 - TrainingFraction - ValidationFraction;

    internal int GetClipSamples(SpectrogramOptions spectrogram)
    {
        if (!double.IsFinite(ClipSeconds) || ClipSeconds <= 0 || ClipSeconds * spectrogram.SampleRate > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(ClipSeconds));
        if (!double.IsFinite(TrainingFraction) || TrainingFraction <= 0 || TrainingFraction >= 1)
            throw new ArgumentOutOfRangeException(nameof(TrainingFraction));
        if (!double.IsFinite(ValidationFraction) /*|| ValidationFraction <= 0*/ || TestFraction <= 0)
            throw new ArgumentOutOfRangeException(nameof(ValidationFraction));
        int count = (int)Math.Round(ClipSeconds * spectrogram.SampleRate);
        if (count < spectrogram.FftSize)
            throw new ArgumentOutOfRangeException(nameof(ClipSeconds), "A clip must contain at least one FFT window.");
        return count;
    }
}
