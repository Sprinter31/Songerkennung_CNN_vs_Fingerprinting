using NWaves.FeatureExtractors;
using NWaves.FeatureExtractors.Options;
using NWaves.Filters.Fda;
using NWaves.Windows;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

/// <summary>Adapts NWaves log-Mel features to the CNN's [channel, band, time] layout.</summary>
public sealed class SpectrogramGenerator
{
    // NWaves reuses internal buffers: use one generator per worker if parallelizing.
    private readonly FilterbankExtractor _extractor;

    public SpectrogramOptions Options { get; }
    public SpectrogramGenerator(SpectrogramOptions? options = null)
    {
        Options = options ?? new SpectrogramOptions();
        Options.Validate();
        int sampleRate = Options.SampleRate, fftSize = Options.FftSize, hopSize = Options.HopSize, melBands = Options.MelBands;
        var bands = FilterBanks.MelBands(melBands, sampleRate, overlap: true);
        _extractor = new FilterbankExtractor(new FilterbankOptions
        {
            SamplingRate = sampleRate,
            FrameSize = fftSize,
            HopSize = hopSize,
            FftSize = fftSize,
            Window = WindowType.Hann,
            PreEmphasis = 0,
            // Explicit triangular filters: the extractor's default is rectangular.
            FilterBank = FilterBanks.Triangular(fftSize, sampleRate, bands),
            SpectrumType = SpectrumType.PowerNormalized,
            NonLinearity = NonLinearityType.LogE,
            LogFloor = 1e-10f
        });
    }

    public Tensor Generate(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Any(value => !float.IsFinite(value))) throw new ArgumentException("Audio samples must be finite.", nameof(audio));
        if (audio.Length < _extractor.FrameSize)
            throw new ArgumentException("Audio segment is too short.", nameof(audio));

        // NWaves handles framing, Hann window, FFT, Mel filtering and logarithm.
        var frames = _extractor.ComputeFrom(audio);
        var output = new Tensor(1, _extractor.FeatureCount, frames.Count);
        for (int time = 0; time < frames.Count; time++)
            for (int band = 0; band < _extractor.FeatureCount; band++)
                output[0, band, time] = frames[time][band];

        if (Options.Standardize) StandardizeClip(output.Data);
        return output;
    }

    private static void StandardizeClip(float[] values)
    {
        // CNN-specific: normalize the whole clip, not each Mel band separately.
        double mean = values.Average(value => (double)value);
        double variance = values.Average(value => (value - mean) * (value - mean));
        double standardDeviation = Math.Max(Math.Sqrt(variance), 1e-8);
        for (int i = 0; i < values.Length; i++)
            values[i] = (float)((values[i] - mean) / standardDeviation);
    }
}

