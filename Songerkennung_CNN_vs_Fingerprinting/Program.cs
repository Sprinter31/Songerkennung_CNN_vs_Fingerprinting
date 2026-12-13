using Songerkennung_CNN_vs_Fingerprinting.CNN;
using Songerkennung_CNN_vs_Fingerprinting.CNN.Training;
using Songerkennung_CNN_vs_Fingerprinting.CNN.Audio;

const int songCount = 10;
const int epochCount = 15;

string datasetDirectory = Path.Combine(AppContext.BaseDirectory, "Dataset");
string[] songFiles = Directory.GetFiles(datasetDirectory, "*.mp3").OrderBy(file => file, StringComparer.OrdinalIgnoreCase).Take(songCount).ToArray();
var dataset = new DatasetGenerator().Generate(songFiles);
string[] labels = dataset.Labels;

var trainingOptions = new TrainingOptions();

var model = new CNN(labels.Length);
var trainer = new Trainer(model, trainingOptions, labels);

Console.WriteLine($"Samples: Training={dataset.Training.Length}, Validation={dataset.Validation.Length}, Test={dataset.Test.Length}");
trainer.Train(dataset.Training, epochCount);

(int Corrects, int Count)[] tests = new (int, int)[songCount];
foreach(var sample in dataset.Test)
{
    if (model.Predict(sample.Input) == sample.SongId)
        tests[sample.SongId].Corrects++;
    tests[sample.SongId].Count++;
}

Console.WriteLine();

double accuracy = (double)tests.Sum(t => t.Corrects) / dataset.Test.Length;
Console.WriteLine($"Test-Accuracy: {accuracy:P1} ({tests.Sum(t => t.Corrects)}/{dataset.Test.Length} correct)");

for (int i = 0; i < songCount; i++)
    Console.WriteLine($"{labels[i],-40} | {(double)tests[i].Corrects / tests[i].Count,7:P1}");