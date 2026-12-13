using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

/// <summary>Teilt jeden Song zeitlich auf, bevor vollständige, nicht überlappende Ausschnitte entstehen.</summary>
public sealed class DatasetGenerator
{
    private readonly SpectrogramGenerator _spectrogram;
    private readonly int _clipSamples;
    public DatasetOptions Options { get; }

    public DatasetGenerator(SpectrogramOptions? spectrogramOptions = null, DatasetOptions? datasetOptions = null)
    {
        _spectrogram = new SpectrogramGenerator(spectrogramOptions);
        Options = datasetOptions ?? new DatasetOptions();
        _clipSamples = Options.GetClipSamples(_spectrogram.Options);
    }

    /// <summary>SongId entspricht der Reihenfolge der Dateien. Lädt jeweils einen Song.</summary>
    public AudioDataset Generate(IEnumerable<string> songFiles)
    {
        ArgumentNullException.ThrowIfNull(songFiles);
        var files = songFiles.Select(Path.GetFullPath).ToArray();
        if (files.Length == 0)
            throw new ArgumentException("At least one song is required.", nameof(songFiles));
        if (files.Distinct(StringComparer.OrdinalIgnoreCase).Count() != files.Length)
            throw new ArgumentException("Duplicate song files are not allowed.", nameof(songFiles));
        var training = new List<TrainingSample>();
        var validation = new List<TrainingSample>();
        var test = new List<TrainingSample>();
        for (int songId = 0; songId < files.Length; songId++)
        {
            var audio = AudioLoader.Load(files[songId], _spectrogram.Options.SampleRate);
            var split = GenerateSong(audio, songId);
            training.AddRange(split.Training);
            validation.AddRange(split.Validation);
            test.AddRange(split.Test);
        }
        return new AudioDataset(files.Select(file => Path.GetFileNameWithoutExtension(file)).ToArray(),
            files, training.ToArray(), validation.ToArray(), test.ToArray());
    }

    /// <summary>Erwartet Mono-Samples mit der konfigurierten Abtastrate. StartSeconds bezieht sich auf den Song.</summary>
    public (TrainingSample[] Training, TrainingSample[] Validation, TrainingSample[] Test) GenerateSong(float[] audio, int songId)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentOutOfRangeException.ThrowIfNegative(songId);
        int trainingEnd = (int)(audio.Length * Options.TrainingFraction);
        int validationEnd = (int)(audio.Length * (Options.TrainingFraction + Options.ValidationFraction));
        if (trainingEnd < _clipSamples || /*validationEnd - trainingEnd < _clipSamples ||*/ audio.Length - validationEnd < _clipSamples)
            throw new ArgumentException($"Song {songId} is too short for at least one full clip in each split.", nameof(audio));
        return (CreateSamples(audio, songId, 0, trainingEnd),
            CreateSamples(audio, songId, trainingEnd, validationEnd),
            CreateSamples(audio, songId, validationEnd, audio.Length));
    }

    private TrainingSample[] CreateSamples(float[] audio, int songId, int start, int end)
    {
        var samples = new List<TrainingSample>();
        var clip = new float[_clipSamples];
        for (int offset = start; offset <= end - _clipSamples; offset += _clipSamples)
        {
            Array.Copy(audio, offset, clip, 0, _clipSamples);
            samples.Add(new TrainingSample(_spectrogram.Generate(clip), songId,
                (double)offset / _spectrogram.Options.SampleRate));
        }
        return samples.ToArray();
    }
}
