using System.Diagnostics;
using Songerkennung_CNN_vs_Fingerprinting.CNN.Loss;

namespace Songerkennung_CNN_vs_Fingerprinting.CNN.Training
{
    public class Trainer
    {
        private readonly CNN _cnn;
        private readonly TrainingOptions _options;
        private readonly string[] _labels;

        public Trainer(CNN cnn, TrainingOptions options, string[] labels)
        {
            if (labels.Length != cnn.NumberOfClasses)
                throw new ArgumentException("Label count does not match model.");

            _cnn = cnn;
            _options = options;
            _labels = labels;
        }

        public void Train(TrainingSample[] samples, int epochs)
        {
            var trainWatch = Stopwatch.StartNew();

            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                var epochWatch = Stopwatch.StartNew();

                for (int b = 0; b < samples.Length / _options.BatchSize; b++)
                {
                    _cnn.ZeroGradients();

                    for (int curSample = b * _options.BatchSize; curSample < b * _options.BatchSize + _options.BatchSize; curSample++)
                    {
                        var sample = samples[curSample];

                        var logits = _cnn.Forward(sample.Input);

                        _cnn.Backward(CrossEntropy.Backward(logits, sample.SongId));
                    }
                }

                epochWatch.Stop();

                Console.WriteLine($"Epoch: {epoch}, Epoch time: {epochWatch.Elapsed.TotalSeconds:F3}, Total time: {trainWatch.Elapsed.TotalSeconds:F3}");
            }

            trainWatch.Stop();

            Console.WriteLine("Training finished");
        }
    }
}
