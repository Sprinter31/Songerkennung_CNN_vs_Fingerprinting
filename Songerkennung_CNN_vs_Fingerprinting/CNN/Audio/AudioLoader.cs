using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

public static class AudioLoader
{
    /// <summary>Liest eine Datei als Mono-Samples mit der angegebenen Abtastrate.</summary>
    public static float[] Load(string path, int sampleRate = 16000)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        using var reader = new AudioFileReader(path);
        ISampleProvider provider = reader;
        if (provider.WaveFormat.Channels == 2)
            provider = new StereoToMonoSampleProvider(provider) { LeftVolume = 0.5f, RightVolume = 0.5f };
        else if (provider.WaveFormat.Channels != 1)
            throw new NotSupportedException("Only mono and stereo audio files are supported.");
        if (provider.WaveFormat.SampleRate != sampleRate)
            provider = new WdlResamplingSampleProvider(provider, sampleRate);

        var samples = new List<float>();
        var buffer = new float[4096];
        int read;
        while ((read = provider.Read(buffer)) > 0)
            samples.AddRange(buffer.AsSpan(0, read));
        if (samples.Count == 0)
            throw new InvalidDataException($"Audio file contains no samples: {path}");
        return samples.ToArray();
    }
}
