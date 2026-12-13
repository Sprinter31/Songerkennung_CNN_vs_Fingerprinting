using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

/// <summary>Labels und Quelldateien sind über SongId indiziert.</summary>
public sealed record AudioDataset(
    string[] Labels,
    string[] SourceFiles,
    TrainingSample[] Training,
    TrainingSample[] Validation,
    TrainingSample[] Test);
